"""MiniMax-H3 on Apple Silicon as a Campfire worker.

Every job runs the native ``h3`` binary built in the parent checkout
(``../h3`` from this project) against the local Hugging Face snapshot
(``../MiniMax-H3``), always with ``--ssd-streaming`` so the BF16 DiT streams
from disk two blocks at a time instead of staying resident. The binary is
one process per job: weights are mapped per run, and the OS file cache is
what keeps a second run warm.

Override the locations with ``H3_BIN`` and ``H3_MODEL_DIR``.
"""
from __future__ import annotations

import logging
import os
import random
import re
import shutil
import subprocess
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from nura_campfire import (
    CampfireJob,
    CampfireWorker,
    FileUrl,
    OutputKind,
    VideoOutput,
    campfire_function,
    campfire_worker,
)
from nura_campfire.catalog import CatalogJob, Display, ModelMeta, image_asset

log = logging.getLogger("h3_campfire")

PROJECT_DIR = Path(__file__).resolve().parents[2]
H3_BIN = Path(os.environ.get("H3_BIN") or PROJECT_DIR.parent / "h3")
H3_MODEL_DIR = Path(os.environ.get("H3_MODEL_DIR") or PROJECT_DIR.parent / "MiniMax-H3")

# Catalog id. Not the cloud worker's "nura/minimax-h3": that binding takes a
# different job schema, and one model id has one canonical input schema.
MODEL_ID = "minimax/minimax-h3"

# Limits from h3.c's h3_valid_params, so a bad job fails on validation
# rather than after the model has started loading.
FPS = 24
CANVAS_MULTIPLE = 32
MAX_PIXELS = 768 * 1344
MAX_ALIGNED_FRAMES = 362
MAX_STEPS = 200            # h3 accepts 1000; past ~50 nothing improves
MAX_REFERENCES = 12
REF_LIMITS = {"images": 9, "videos": 3, "audio": 3}

# Diagnostic switches that restore a slower or closer-to-reference kernel.
# --use-int8-row-fc2 is left out: it cannot be combined with SSD streaming.
DebugFlag = Literal[
    "use-reference-rope",
    "use-slower-bf16-mlp",
    "use-slower-bf16-qkv",
    "use-slower-bf16-attention-output",
    "use-slower-row-major-attention-output",
    "use-slower-unfused-int8-inputs",
    "use-slower-unfused-qkv-rope",
    "use-slower-scalar-qkv-rms",
    "use-slower-uncached-int8-scales",
    "use-slower-dynamic-fc1-k",
    "use-slower-grouped-quantizer",
]


def align_frames(n: int) -> int:
    """h3_align_frame_count: up to the next 17k+5 the video VAE decodes."""
    n = max(5, n)
    r = (n - 5) % 17
    return n if r == 0 else n + 17 - r


Media = Union[FileUrl, str]


class Reference(BaseModel):
    """One ordered Ref2VA reference. Images are ``<Picture 1>``, ``<Picture 2>``
    ... to the model in the order given; filenames mean nothing to it."""

    kind: Literal["image", "video", "silent_video", "video_audio", "audio"] = Field(
        description="image; video (with its embedded audio); silent_video (audio "
                    "dropped); video_audio (a video plus a separate soundtrack in "
                    "audio_url); audio (a standalone clip).")
    url: Media = Field(description="The image, video or audio file.")
    audio_url: Optional[Media] = Field(
        default=None, description="Soundtrack for kind=video_audio; not allowed otherwise.")

    @model_validator(mode="after")
    def _audio_url(self):
        if (self.kind == "video_audio") != (self.audio_url is not None):
            raise ValueError("audio_url is required for kind=video_audio and only for it")
        return self


class H3Request(CampfireJob):
    prompt: str = Field(
        min_length=1, max_length=8000,
        description="Raw H3 prompt, soundtrack included: describe speakers and "
                    "quote their lines, ambience, music.",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}},
    )
    width: int = Field(default=864, ge=32, le=1344, description="Output width, multiple of 32.")
    height: int = Field(default=480, ge=32, le=1344, description="Output height, multiple of 32.")
    render_width: Optional[int] = Field(
        default=None, ge=32, le=1344,
        description="Lower internal model width (same aspect, multiple of 32); "
                    "the result is upscaled to width x height.")
    render_height: Optional[int] = Field(default=None, ge=32, le=1344)
    frames: Optional[int] = Field(
        default=None, ge=6, le=MAX_ALIGNED_FRAMES,
        description=f"Frames at {FPS} fps, aligned up to the next 17k+5 (22, 39, 56 ...). "
                    "Default 56. Exclusive with seconds.",
        json_schema_extra={"x-fps": FPS},
    )
    seconds: Optional[float] = Field(
        default=None, gt=0, le=MAX_ALIGNED_FRAMES / FPS,
        description="Duration instead of frames; rounded to frames at 24 fps.")
    steps: int = Field(default=20, ge=2, le=MAX_STEPS,
                       description="Denoising passes. 4-7 is a fast preview schedule.")
    reuse: int = Field(default=1, ge=1, le=3,
                       description="Denoiser reuse: 1 exact, 2 fast, 3 aggressive.")
    layers: int = Field(default=50, ge=35, le=50,
                        description="DiT blocks run: 50 exact, 45 fast, 40 aggressive.")
    core_reuse: int = Field(default=1, ge=1, le=6,
                            description="Core refresh: 1 exact, 4 fast, 6 aggressive. "
                                        "Cannot be combined with reuse > 1.")
    token_reduction: bool = Field(default=False,
                                  description="Pair video tokens in the middle DiT blocks.")
    seed: Optional[int] = Field(
        default=None, ge=0, le=2 ** 63 - 1,
        description="Omit for a random seed; the one used is in the X-H3-Seed header.",
        json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}},
    )
    first_frame: Optional[Media] = Field(
        default=None, description="First-frame conditioning image.",
        json_schema_extra={**image_asset("first_frame")})
    last_frame: Optional[Media] = Field(
        default=None, description="Last-frame conditioning image.",
        json_schema_extra={**image_asset("last_frame")})
    references: list[Reference] = Field(
        default_factory=list, max_length=MAX_REFERENCES,
        description="Ordered Ref2VA references (at most 9 images, 3 videos, 3 audio "
                    "inputs). Cannot be combined with first_frame/last_frame.")
    ref_image_size: Literal["match", "max"] = Field(
        default="match", description="How reference images are sized.")
    debug_flags: list[DebugFlag] = Field(
        default_factory=list, description="h3 kernel switches, for comparisons only.")

    @field_validator("width", "height", "render_width", "render_height")
    @classmethod
    def _multiple_of_32(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v % CANVAS_MULTIPLE:
            raise ValueError(f"{v} is not a multiple of {CANVAS_MULTIPLE}")
        return v

    @model_validator(mode="after")
    def _check(self):
        if self.width * self.height > MAX_PIXELS:
            raise ValueError(f"{self.width}x{self.height} exceeds the {MAX_PIXELS}-pixel (768x1344) limit")
        if (self.render_width is None) != (self.render_height is None):
            raise ValueError("render_width and render_height go together")
        if self.render_width is not None:
            assert self.render_height is not None
            if (self.render_width > self.width or self.render_height > self.height
                    or self.render_width * self.height != self.render_height * self.width):
                raise ValueError("the render canvas must have the output's aspect and be no larger")
        if self.frames is not None and self.seconds is not None:
            raise ValueError("frames and seconds are mutually exclusive")
        if self.seconds is not None:
            n = round(self.seconds * FPS)
            if n < 6 or align_frames(n) > MAX_ALIGNED_FRAMES:
                raise ValueError(f"{self.seconds}s is {n} frames, outside 6..{MAX_ALIGNED_FRAMES}")
        if self.core_reuse > 1 and self.reuse > 1:
            raise ValueError("core_reuse and reuse cannot both exceed 1")
        if self.references and (self.first_frame is not None or self.last_frame is not None):
            raise ValueError("references cannot be combined with first_frame/last_frame")
        if self.references:
            images = sum(r.kind == "image" for r in self.references)
            videos = sum(r.kind in ("video", "silent_video", "video_audio") for r in self.references)
            audio = sum(r.kind in ("video", "video_audio", "audio") for r in self.references)
            if images > REF_LIMITS["images"] or videos > REF_LIMITS["videos"] or audio > REF_LIMITS["audio"]:
                raise ValueError("Ref2VA limits are 9 images, 3 videos and 3 audio inputs")
            if images + videos == 0:
                raise ValueError("reference audio needs an image or video reference")
        return self


class H3CatalogRequest(H3Request, CatalogJob):
    """Same fields; lists the worker in Campfire's ``GET /models``."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="video",
        display=Display(
            name="MiniMax H3 (Metal)",
            description="MiniMax H3 on Apple Silicon via native h3: text-to-video, "
                        "first/last-frame and ordered image/video/audio references, "
                        "with stereo audio generated in the same pass",
        ),
        capabilities={
            "requires_prompt": True,
            "supports_first_frame": True,
            "supports_last_frame": True,
            "supports_reference_images": True,
            "supports_reference_videos": True,
            "supports_reference_audio": True,
            "supports_audio_output": True,
        },
    )


# Progress bands by h3 phase name (h3.c / h3_dit.c). Unknown phases keep the
# current fraction and only update the message.
_BANDS = {
    "tokenizer": (0.02, 0.04),
    "Qwen vision": (0.04, 0.08),
    "video VAE encoder": (0.04, 0.08),
    "audio VAE encoder": (0.04, 0.08),
    "text encoder": (0.08, 0.16),
    "refine text": (0.16, 0.17),
    "load transformer core": (0.17, 0.22),
    "precompute AdaLN": (0.22, 0.25),
    "denoise enqueue": (0.25, 0.88),
    "denoise": (0.88, 0.88),
    "preview VAE load": (0.88, 0.88),
    "audio VAE": (0.88, 0.92),
    "video VAE load": (0.92, 0.97),
}
_PROGRESS_RE = re.compile(r"^(?P<phase>\S.*?)\s+(?P<done>\d+)/(?P<total>\d+)\s*$")


def parse_progress(chunk: str) -> Optional[tuple[str, int, int]]:
    """One ``\\r%-25s %4d/%-4d`` update from h3's stderr, or None."""
    m = _PROGRESS_RE.match(chunk)
    if not m or chunk.startswith("h3:"):
        return None
    return m["phase"], int(m["done"]), int(m["total"])


def progress_fraction(phase: str, done: int, total: int) -> Optional[float]:
    band = _BANDS.get(phase)
    if band is None:
        return None
    lo, hi = band
    return lo + (hi - lo) * (min(done, total) / total if total > 0 else 1.0)


class H3Failed(RuntimeError):
    pass


@campfire_worker(
    name="minimax-h3-metal",
    # Minutes per clip: go through the job queue with progress callbacks.
    synchronous=False,
    max_batch_size=1,
    max_concurrent_jobs_per_replica=1,   # one GPU, one h3 at a time
    execution_timeout_sec=4 * 3600,
)
class H3Worker(CampfireWorker[H3Request, OutputKind.VIDEO]):
    def warm_up(self, device: str) -> None:
        # Metal, not torch: the device campfire picks is irrelevant.
        if not os.access(H3_BIN, os.X_OK):
            raise RuntimeError(f"h3 binary not found or not executable: {H3_BIN} (set H3_BIN)")
        if not H3_MODEL_DIR.is_dir():
            raise RuntimeError(f"MiniMax-H3 snapshot not found: {H3_MODEL_DIR} (set H3_MODEL_DIR)")
        for tool in ("ffmpeg", "ffprobe"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"{tool} is not on PATH; h3 needs it for media I/O")
        info = subprocess.run([str(H3_BIN), "--info", "-d", str(H3_MODEL_DIR)],
                              capture_output=True, text=True, timeout=300)
        if info.returncode != 0:
            raise RuntimeError(f"h3 --info failed: {(info.stderr or info.stdout).strip()[-2000:]}")
        log.info("h3 ready: %s, model %s\n%s", H3_BIN, H3_MODEL_DIR, info.stdout.strip())

    # -- argv -------------------------------------------------------------

    @staticmethod
    def build_argv(job: H3Request, seed: int, output: Path,
                   inputs: dict[str, Path]) -> list[str]:
        """The h3 command line for ``job``. ``inputs`` maps the staged input
        names (``first``, ``last``, ``ref0``, ``ref0_audio`` ...) to files."""
        argv = [
            str(H3_BIN), "-d", str(H3_MODEL_DIR),
            "-p", job.prompt,
            "-o", str(output),
            "--ssd-streaming",
            "--width", str(job.width), "--height", str(job.height),
            "--steps", str(job.steps),
            "--reuse", str(job.reuse),
            "--layers", str(job.layers),
            "--core-reuse", str(job.core_reuse),
            "--seed", str(seed),
        ]
        if job.render_width is not None:
            argv += ["--render-width", str(job.render_width),
                     "--render-height", str(job.render_height)]
        if job.seconds is not None:
            argv += ["--seconds", repr(job.seconds)]
        elif job.frames is not None:
            argv += ["--frames", str(job.frames)]
        if job.token_reduction:
            argv.append("--token-reduction")
        if "first" in inputs:
            argv += ["--first-frame", str(inputs["first"])]
        if "last" in inputs:
            argv += ["--last-frame", str(inputs["last"])]
        for i, ref in enumerate(job.references):
            path = str(inputs[f"ref{i}"])
            if ref.kind == "image":
                argv += ["--ref-image", path]
            elif ref.kind == "video":
                argv += ["--ref-video", path]
            elif ref.kind == "silent_video":
                argv += ["--ref-silent-video", path]
            elif ref.kind == "video_audio":
                argv += ["--ref-video-audio", path, str(inputs[f"ref{i}_audio"])]
            else:
                argv += ["--ref-audio", path]
        if job.references:
            argv += ["--ref-image-size", job.ref_image_size]
        argv += [f"--{flag}" for flag in dict.fromkeys(job.debug_flags)]
        return argv

    @staticmethod
    def _input_files(job: H3Request) -> dict[str, Media]:
        # ffmpeg probes content, so names only need to be distinct.
        files: dict[str, Media] = {}
        if job.first_frame is not None:
            files["first"] = job.first_frame
        if job.last_frame is not None:
            files["last"] = job.last_frame
        for i, ref in enumerate(job.references):
            files[f"ref{i}"] = ref.url
            if ref.audio_url is not None:
                files[f"ref{i}_audio"] = ref.audio_url
        return files

    # -- run --------------------------------------------------------------

    def execute(self, job: H3Request) -> VideoOutput:
        seed = job.seed if job.seed is not None else random.randrange(2 ** 32)
        files = self._input_files(job)
        self._progress.report(0.0, "staging inputs" if files else "starting h3")
        with ExitStack() as stack:
            staged = stack.enter_context(self._storage.download_to_files(files)) if files else {}
            output = Path(stack.enter_context(self._storage.scratch_dir())) / "h3.mp4"
            self._run(self.build_argv(job, seed, output, {k: Path(v) for k, v in staged.items()}))
            if not output.exists() or output.stat().st_size == 0:
                raise H3Failed("h3 exited cleanly but wrote no video")
            data = output.read_bytes()
        self._progress.report(1.0, "done")
        return VideoOutput(data, headers={"X-H3-Seed": str(seed)})

    @campfire_function(model=MODEL_ID)
    def generate_minimax_h3(self, job: H3CatalogRequest) -> VideoOutput:
        """A clip with its own soundtrack, from a prompt and optional keyframes or references."""
        return self.execute(job)

    def _run(self, argv: list[str]) -> None:
        shown = list(argv)
        shown[shown.index("-p") + 1] = "<prompt>"
        log.info("running %s", " ".join(shown))
        started = time.monotonic()
        proc = subprocess.Popen(
            argv,
            cwd=str(H3_BIN.parent),
            stdin=subprocess.DEVNULL,
            stdout=None,                 # h3 --info output goes to the worker log
            stderr=subprocess.PIPE,
            start_new_session=True,      # a cancel signals h3 and its ffmpeg children together
        )
        self._job.register_child(proc)
        tail: deque[str] = deque(maxlen=40)
        fraction = 0.0
        last_message = ""
        buf = b""
        assert proc.stderr is not None
        while True:
            data = proc.stderr.read1(4096)  # type: ignore[attr-defined]
            if not data:
                break
            buf += data
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for raw in parts:
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                update = parse_progress(line)
                if update is None:
                    tail.append(line)
                    log.info("%s", line)
                    continue
                phase, done, total = update
                f = progress_fraction(phase, done, total)
                if f is not None:
                    fraction = max(fraction, f)
                message = f"{phase} {done}/{total}"
                if message != last_message:
                    last_message = message
                    self._progress.report(fraction, message)
                    if done == total:
                        log.info("%s", message)
        if buf.strip():
            tail.append(buf.decode("utf-8", "replace").strip())
        code = proc.wait()
        elapsed = time.monotonic() - started
        if self._job.cancelled():
            raise H3Failed("cancelled")
        if code != 0:
            errors = [l for l in tail if l.startswith("h3:")] or list(tail)
            raise H3Failed(f"h3 exited with {code} after {elapsed:.0f}s: " + " | ".join(errors[-5:]))
        log.info("h3 finished in %.1fs", elapsed)

