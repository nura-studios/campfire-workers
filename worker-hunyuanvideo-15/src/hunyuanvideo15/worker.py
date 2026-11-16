"""HunyuanVideo 1.5 Campfire worker: text-to-video and image-to-video.

Thin Campfire wrapper around :mod:`hunyuanvideo15.inference` (which has no
Campfire dependency and can be run on its own). One worker class; each
deployment picks the DiT quantisation (``HYV15_QUANT``: ``F16``, ``Q8_0``,
``Q6_K``, ``Q4_K_M``) and the resolution tier (``HYV15_RESOLUTION``:
``480p`` / ``720p``) and the profile (``HYV15_PROFILE``: ``standard``,
``cfg_distilled``, ``fast``) with the worker's ``env:`` in ``campfire.yaml``.
See the README for the memory model and the other ``HYV15_*`` knobs.
"""
from __future__ import annotations

import logging
from typing import Optional, Union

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

from hunyuanvideo15.inference import (
    CANVAS,
    CANVAS_MULTIPLE,
    DEFAULT_FRAMES,
    DEFAULT_PROFILE,
    DEFAULT_QUANT,
    DEFAULT_RESOLUTION,
    FPS,
    MAX_FRAMES,
    MIN_FRAMES,
    GenerationRequest,
    HunyuanVideo15Engine,
    snap_frames,
)

logger = logging.getLogger(__name__)

MODEL_ID = "tencent/hunyuanvideo-1.5"
# Request-time bound; the deployment's tier (480p / 720p) is enforced by the engine.
MAX_PIXELS = CANVAS["720p"][0] * CANVAS["720p"][1]


class HunyuanVideo15Job(CatalogJob):
    """Request body: a prompt, an optional first frame, and the clip shape."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="video",
        display=Display(
            name="HunyuanVideo 1.5",
            description="Tencent HunyuanVideo 1.5 (8.3B): text-to-video and image-to-video, "
                        "480p or 720p, 5 s at 24 fps",
        ),
        capabilities={
            "requires_prompt": True,
            "supports_first_frame": True,
        },
    )

    prompt: str = Field(
        min_length=1,
        max_length=4000,
        description="What to generate. Long, specific descriptions of subject, motion, camera and "
                    "lighting work best; quoted text is rendered as on-screen text.",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}},
    )
    negative_prompt: str = Field(
        default="",
        max_length=2000,
        description="What to steer away from. Ignored by cfg-distilled deployments at guidance 1.",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 2, "advanced": True}},
    )
    first_frame: Optional[Union[FileUrl, str]] = Field(
        default=None,
        description="Image the clip starts from: makes this an image-to-video job. By default the "
                    "canvas follows its aspect ratio.",
        json_schema_extra={**image_asset("first_frame")},
    )
    num_frames: int = Field(
        default=DEFAULT_FRAMES,
        ge=MIN_FRAMES,
        le=MAX_FRAMES,
        description=f"Frames at {FPS} fps, snapped up to the next 4k+1. {MAX_FRAMES} is 5 s.",
        json_schema_extra={"x-fps": FPS},
    )
    width: Optional[int] = Field(
        default=None,
        ge=256,
        le=1920,
        description=f"Multiple of {CANVAS_MULTIPLE}, at most the deployment tier's pixels (848x480 or "
                    "1280x720 worth). Omit both for the tier's canvas: 16:9, or the first frame's aspect.",
    )
    height: Optional[int] = Field(default=None, ge=256, le=1920, description=f"Multiple of {CANVAS_MULTIPLE}")
    num_inference_steps: Optional[int] = Field(
        default=None,
        ge=4,
        le=100,
        description="Denoising steps. Omit for the deployment's own: 20 on the base and cfg-distilled models "
                    "(the HunyuanVideo team uses 50 for best quality), 4 for fast t2v, 8 for fast i2v.",
    )
    guidance_scale: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=15.0,
        description="Classifier-free guidance. Omit for the model's own: 6, or 1 on cfg- and step-distilled "
                    "models. 1 skips the negative pass (twice as fast).",
        json_schema_extra={"x-ui": {"advanced": True}},
    )
    flow_shift: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=20.0,
        description="Sampling-schedule shift. Omit for the model's own (5 at 480p; 9 for 720p t2v, 7 for 720p "
                    "i2v; 9 for fast t2v, 7 for fast i2v).",
        json_schema_extra={"x-ui": {"advanced": True}},
    )
    upscale: bool = Field(
        default=False,
        description="Add the super-resolution stage: 480p deployments render 720p (1280x720 for the default "
                    "canvas), 720p deployments 1080p (1904x1072). Needs a deployment with HYV15_SR=1.",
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
    def _mult_16(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v % CANVAS_MULTIPLE != 0:
            raise ValueError(f"{v} is not a multiple of {CANVAS_MULTIPLE}")
        return v

    @model_validator(mode="after")
    def _check_canvas(self) -> "HunyuanVideo15Job":
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height go together; omit both for the model's canvas")
        if self.width and self.width * self.height > MAX_PIXELS:
            raise ValueError(f"{self.width}x{self.height} is over 1280x720 worth of pixels")
        return self


@campfire_worker(
    name="hunyuanvideo-15",
    # 720p x 121 frames at 20 steps with CFG is many minutes on a 5090: run
    # through the queue, never batch (VRAM), and leave timeout headroom for 50 steps.
    synchronous=False,
    max_batch_size=1,
    execution_timeout_sec=3600,
    variant_template=(f"${{HYV15_RESOLUTION:-{DEFAULT_RESOLUTION}}}-${{HYV15_QUANT:-{DEFAULT_QUANT}}}"
                      f"-${{HYV15_PROFILE:-{DEFAULT_PROFILE}}}"),
)
class HunyuanVideo15Worker(CampfireWorker[HunyuanVideo15Job, OutputKind.VIDEO]):
    """Sized for a 24-32 GB card: the DiT (5.1 GB Q4_K_M .. 16.7 GB F16) and
    the fp8 Qwen2.5-VL-7B conditioner (9.4 GB) are swapped by ComfyUI's model
    manager as needed. First boot pulls one or two DiTs (t2v, i2v) in the
    deployment's quant plus ~13 GB of shared weights into HF_HOME; keep the
    HF cache on a volume.
    """

    _engine: Optional[HunyuanVideo15Engine] = None

    def warm_up(self, device: str) -> None:
        self._engine = HunyuanVideo15Engine(device=device, progress=self._progress.report)
        self._engine.load()
        logger.info("HunyuanVideo 1.5 engine ready")

    def execute(self, job: HunyuanVideo15Job) -> VideoOutput:
        return VideoOutput(self._generate(job))

    @campfire_function(model=MODEL_ID)
    def generate_hunyuanvideo_15(self, job: HunyuanVideo15Job) -> VideoOutput:
        """A clip from a prompt, optionally starting from an image."""
        return VideoOutput(self._generate(job))

    def _generate(self, job: HunyuanVideo15Job) -> bytes:
        if self._engine is None:
            raise RuntimeError("warm_up() has not run")

        self._progress.report(0.02, "preparing inputs")
        files = {"first_frame.png": job.first_frame} if job.first_frame is not None else {}
        with self._storage.download_to_files(files) as paths:
            req = GenerationRequest(
                prompt=job.prompt,
                negative_prompt=job.negative_prompt,
                image=str(paths["first_frame.png"]) if "first_frame.png" in paths else None,
                width=job.width,
                height=job.height,
                num_frames=job.num_frames,
                steps=job.num_inference_steps,
                guidance_scale=job.guidance_scale,
                flow_shift=job.flow_shift,
                seed=job.seed,
                upscale=job.upscale,
            )
            result = self._engine.generate(req)

        logger.info("hunyuanvideo-15: %s %dx%d%s %df @ %dfps, %d steps, cfg %g in %.1fs (%.1f MB)", result.task,
                    result.width, result.height, " (super-resolved)" if result.upscaled else "", result.num_frames,
                    FPS, result.steps, result.guidance_scale, result.seconds, len(result.mp4) / 1e6)
        return result.mp4


if __name__ == "__main__":
    import base64
    import pathlib
    import sys
    import tempfile

    logging.basicConfig(level=logging.INFO)
    here = pathlib.Path(__file__).parents[2]
    test_json = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "test_t2v.json"
    job = HunyuanVideo15Job.model_validate_json(test_json.read_text())
    # `python -m hunyuanvideo15.worker test_i2v.json path/to/image.png` inlines
    # a local image as the first frame.
    if len(sys.argv) > 2:
        img = pathlib.Path(sys.argv[2]).read_bytes()
        job.first_frame = FileUrl(url="data:image/png;base64," + base64.b64encode(img).decode(),
                                  key=pathlib.Path(sys.argv[2]).name)
    w = HunyuanVideo15Worker()
    w.warm_up("cuda")
    try:
        result = w.execute(job)
        out = pathlib.Path(tempfile.mktemp(prefix="hyv15_", suffix=".mp4"))
        out.write_bytes(result.data)
        print(f"saved to {out}")
    finally:
        w._engine.close()
