"""MiniMax-H3 Campfire worker for 32 GB GPUs (RTX 5090 class), on ComfyUI's engine.

Thin Campfire wrapper around :mod:`minimaxh3.inference` (which has no Campfire
dependency and can be run on its own). A prompt, optionally with first / last
keyframes, to a clip and the stereo soundtrack generated with it in the same
denoising loop.

One worker class, three **launch profiles** picked per deployment
(``MINIMAX_H3_PROFILE``). On ComfyUI's engine, for 32 GB cards:
``int8-convrot`` (default, 21 GB DiT resident) or ``bf16`` (40 GB DiT,
streamed by ComfyUI's loader). On diffusers, for 141 GB-class cards:
``diffusers-bf16`` (the original weights, offloaded between components).
Select one with the worker's ``env:`` in ``campfire.yaml``. See the README for the memory model
and the ``MINIMAX_H3_*`` knobs.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional, Union

from pydantic import Field, field_validator, model_validator

from nura_campfire import (
    CampfireWorker,
    FileUrl,
    OutputKind,
    VideoOutput,
    campfire_function,
    campfire_worker,
)
from nura_campfire.catalog import CatalogJob, Display, ModelMeta, image_asset

from minimaxh3.inference import (
    DEFAULT_PROFILE,
    DEFAULT_STEPS,
    FPS,
    MAX_FRAMES,
    MAX_PIXELS,
    MIN_FRAMES,
    TURBO_STEPS,
    GenerationRequest,
    create_engine,
    snap_frames,
)

logger = logging.getLogger(__name__)

MODEL_ID = "minimax/minimax-h3"


class H3Job(CatalogJob):
    """Request body: a prompt, optional first / last keyframes, and the clip shape."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="video",
        display=Display(
            name="MiniMax H3",
            description="MiniMax H3: text-to-video and keyframe-to-video "
                        "with native stereo audio generated in the same pass",
        ),
        capabilities={
            "requires_prompt": True,
            "supports_first_frame": True,
            "supports_last_frame": True,
            "supports_audio_output": True,
        },
    )

    prompt: str = Field(
        min_length=1,
        max_length=4000,
        description="What to generate, including the soundtrack. Dialogue, singing, "
                    "ambience and score are all promptable.",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}},
    )
    first_frame: Optional[Union[FileUrl, str]] = Field(
        default=None,
        description="Keyframe the clip starts from. It is stretched onto the canvas, "
                    "which by default follows its aspect ratio.",
        json_schema_extra={**image_asset("first_frame")},
    )
    last_frame: Optional[Union[FileUrl, str]] = Field(
        default=None,
        description="Keyframe the clip ends on (aspect-preserving cover crop). Valid on "
                    "its own, to generate up to a frame.",
        json_schema_extra={**image_asset("last_frame")},
    )
    num_frames: int = Field(
        default=MIN_FRAMES,
        ge=120,
        le=MAX_FRAMES,
        description=f"Frames at {FPS} fps, snapped up to the next 17n+5. "
                    f"{MIN_FRAMES} is 5.17 s, {MAX_FRAMES} is 14.375 s.",
        json_schema_extra={"x-fps": FPS},
    )
    width: Optional[int] = Field(
        default=None,
        ge=256,
        le=1344,
        description="Multiple of 32. Omit to take the model's own canvas for the "
                    "keyframe's aspect ratio, or 16:9 (1344x768) without one.",
    )
    height: Optional[int] = Field(default=None, ge=256, le=1344, description="Multiple of 32")
    num_inference_steps: Optional[int] = Field(
        default=None,
        ge=2,
        le=61,
        description="Sigma grid points, the terminal 0 included, so one fewer model "
                    f"evaluation. Default {DEFAULT_STEPS + 1} (the official 20-step schedule), "
                    f"{TURBO_STEPS + 1} with turbo. Speech and fine detail keep improving "
                    "past 20; 9 is a preview.",
    )
    turbo: bool = Field(
        default=False,
        description="Apply the 8-step distilled LoRA: ~2.5x faster at slightly lower audio and "
                    "motion quality. Steps default to 8 unless num_inference_steps is set. "
                    "Not available on the diffusers-bf16 profile.",
        json_schema_extra={"x-ui": {"advanced": True}},
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=2 ** 32 - 1,
        json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}},
    )

    @field_validator("num_frames")
    @classmethod
    def _on_grid(cls, v: int) -> int:
        return snap_frames(v)

    @field_validator("width", "height")
    @classmethod
    def _mult_32(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v % 32 != 0:
            raise ValueError(f"{v} is not a multiple of 32")
        return v

    @model_validator(mode="after")
    def _check_canvas(self) -> "H3Job":
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height go together; omit both for the model's canvas")
        if self.width and self.width * self.height > MAX_PIXELS:
            raise ValueError(
                f"{self.width}x{self.height} is {self.width * self.height} pixels, "
                f"over the {MAX_PIXELS} the model generates")
        return self

    def model_evaluations(self) -> Optional[int]:
        """``num_inference_steps`` counts sigma grid points; the engine counts evaluations."""
        return None if self.num_inference_steps is None else self.num_inference_steps - 1


@campfire_worker(
    name="minimax-h3",
    # 20 steps at 1344x768 x 124 frames is a few minutes on a 5090; 345 frames
    # and the streamed bf16 profile take several more. Run jobs through the
    # queue, never batch (VRAM), and leave timeout headroom.
    synchronous=False,
    max_batch_size=1,
    execution_timeout_sec=1800,
    variant_template=f"${{MINIMAX_H3_PROFILE:-{DEFAULT_PROFILE}}}",
)
class MiniMaxH3Worker(CampfireWorker[H3Job, OutputKind.VIDEO]):
    """The ComfyUI profiles are sized for a 32 GB card: the int8-convrot DiT
    (21 GB) is resident with the activations of a 1344x768 x 124-frame clip;
    the bf16 DiT (40 GB) is streamed by ComfyUI's loader. The NVFP4-AWQ
    conditioner (15.7 GB) is evicted before the DiT runs. Validated on an RTX
    5090. The diffusers-bf16 profile needs an H200-class card (~135 GB peak
    VRAM) and ~120 GB of host RAM.

    First boot pulls the weights into HF_HOME: 21 GB DiT + 15.7 GB conditioner
    + 3.4 GB VAEs + 2 GB LoRA (int8-convrot), the 40 GB bf16 DiT + 5.2 GB fp16
    VAE instead (bf16), or ~135 GB of original weights (diffusers-bf16). Keep
    the HF cache on a volume.
    """

    _engine: Optional[Any] = None   # MiniMaxH3Engine or MiniMaxH3DiffusersEngine

    def warm_up(self, device: str) -> None:
        self._engine = create_engine(device=device, progress=self._progress.report)
        self._engine.load()
        logger.info("MiniMax-H3 engine ready")

        # Optional warm-up generation: fills the GPU with the DiT and absorbs
        # kernel/autotune warm-up before the first job. Off by default: it
        # costs a couple of minutes of the boot window.
        if os.environ.get("MINIMAX_H3_WARMUP_GEN", "0") == "1":
            self._engine.generate(GenerationRequest(
                prompt="warm up: a calm sea at dawn, soft waves", width=512, height=288,
                num_frames=MIN_FRAMES, steps=2, seed=1))
            logger.info("MiniMax-H3 warm-up generation done")

    def execute(self, job: H3Job) -> VideoOutput:
        return VideoOutput(self._generate(job))

    @campfire_function(model=MODEL_ID)
    def generate_minimax_h3(self, job: H3Job) -> VideoOutput:
        """A clip with its own soundtrack, from a prompt and optional keyframes."""
        return VideoOutput(self._generate(job))

    def _generate(self, job: H3Job) -> bytes:
        if self._engine is None:
            raise RuntimeError("warm_up() has not run")

        self._progress.report(0.02, "preparing inputs")
        files: dict[str, Any] = {}
        if job.first_frame is not None:
            files["first_frame.png"] = job.first_frame
        if job.last_frame is not None:
            files["last_frame.png"] = job.last_frame

        with self._storage.download_to_files(files) as paths:
            req = GenerationRequest(
                prompt=job.prompt,
                width=job.width,
                height=job.height,
                num_frames=job.num_frames,
                steps=job.model_evaluations(),
                seed=job.seed,
                first_frame=str(paths["first_frame.png"]) if "first_frame.png" in paths else None,
                last_frame=str(paths["last_frame.png"]) if "last_frame.png" in paths else None,
                turbo=job.turbo,
            )
            result = self._engine.generate(req)

        logger.info("minimax-h3: %dx%d %df @ %dfps, %d steps in %.1fs (%.1f MB)",
                    result.width, result.height, result.num_frames, FPS, result.steps,
                    result.seconds, len(result.mp4) / 1e6)
        return result.mp4


if __name__ == "__main__":
    import base64
    import pathlib
    import sys
    import tempfile

    logging.basicConfig(level=logging.INFO)
    here = pathlib.Path(__file__).parents[2]
    test_json = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "test_t2v.json"
    job = H3Job.model_validate_json(test_json.read_text())
    # `python -m minimaxh3.worker test_i2v.json path/to/image.png` inlines a
    # local image as the first keyframe.
    if len(sys.argv) > 2:
        img = pathlib.Path(sys.argv[2]).read_bytes()
        job.first_frame = FileUrl(url="data:image/png;base64," + base64.b64encode(img).decode(),
                                  key=pathlib.Path(sys.argv[2]).name)
    w = MiniMaxH3Worker()
    w.warm_up("cuda")
    try:
        result = w.execute(job)
        out = pathlib.Path(tempfile.mktemp(prefix="minimax_h3_", suffix=".mp4"))
        out.write_bytes(result.data)
        print(f"saved to {out}")
    finally:
        w._engine.close()
