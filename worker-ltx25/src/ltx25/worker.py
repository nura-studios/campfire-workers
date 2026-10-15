"""LTX 2.5 Campfire worker: text-to-video and image-to-video on a 32 GB Blackwell GPU.

Thin Campfire wrapper around :mod:`ltx25.inference` (which has no Campfire
dependency and can be run on its own). The engine holds one resident
``DistilledPipeline`` built on the distilled DiT in the launch profile the
environment selects (``LTX25_PROFILE``: ``nvfp4`` resident FP4, ``bf16`` or
``fp8`` block-streamed). One worker class serves every profile: pick one per
deployment with the worker's ``env:`` in ``campfire.yaml``. See the README for
the memory model and the ``LTX25_*`` knobs.
"""
from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from nura_campfire import (
    CampfireWorker,
    FileUrl,
    OutputKind,
    VideoOutput,
    campfire_function,
    campfire_worker,
)
from nura_campfire.catalog import CatalogJob, Display, ModelMeta, image_asset

from ltx25.inference import GenerationRequest, ImageInput, LTX25Engine

logger = logging.getLogger(__name__)

MODEL_ID = "lightricks/ltx25"
MAX_WIDTH = 1920
MAX_HEIGHT = 1088
MAX_FRAMES = 241
# Upper clamp for the duration head when num_frames=0 (worker default: 10 s).
AUTO_DURATION_MAX_S = 10.0


class ImageCondition(BaseModel):
    """Conditions generation on an image at a target frame (frame 0 = i2v)."""

    image: Union[FileUrl, str]
    frame: int = Field(default=0, ge=0, lt=MAX_FRAMES)
    strength: float = Field(default=1.0, ge=0.0, le=1.0)


class Ltx25Job(CatalogJob):
    """Request body: a prompt, optional image conditioning, and the clip shape."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="video",
        display=Display(
            name="LTX 2.5",
            description="LTX 2.5 (distilled): text-to-video and "
                        "image-to-video with synchronized audio",
        ),
        capabilities={
            "requires_prompt": True,
            "supports_reference_image": True,
        },
    )

    prompt: str = Field(
        max_length=4000,
        description="Text prompt (LTX 2.5 also renders synchronized audio from it)",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}},
    )

    image: Optional[Union[FileUrl, str]] = Field(
        default=None,
        description="First-frame image: makes this an image-to-video job",
        json_schema_extra={**image_asset("reference")},
    )
    image_strength: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="How strongly the first frame is held (1.0 = reproduce it)",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.01, "advanced": True}},
    )
    images: List[ImageCondition] = Field(
        default_factory=list,
        description="Extra image conditioning at arbitrary frames (keyframes); `image` is frame 0",
        json_schema_extra={"x-ui": {"advanced": True}},
    )

    width: int = Field(default=1280, ge=256, le=MAX_WIDTH, description="Output width (multiple of 64)")
    height: int = Field(default=704, ge=256, le=MAX_HEIGHT, description="Output height (multiple of 64)")
    num_frames: int = Field(
        default=121, ge=0, le=MAX_FRAMES,
        description="Frame count, snapped to 8k+1. 0 = let the model pick a duration from the prompt",
    )
    frame_rate: float = Field(default=24.0, ge=8.0, le=50.0)
    seed: int = Field(
        default=0, ge=0, le=2**32 - 1,
        json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}},
    )
    enhance_prompt: bool = Field(
        default=False,
        description="Rewrite the prompt with a generative Gemma before encoding "
                    "(only when the worker is deployed with LTX25_PROMPT_ENHANCER_ROOT)",
        json_schema_extra={"x-ui": {"advanced": True}},
    )

    @field_validator("width", "height")
    @classmethod
    def _mult_64(cls, v: int) -> int:
        if v % 64 != 0:
            raise ValueError(f"{v} is not a multiple of 64 (two-stage pipeline requirement)")
        return v

    @field_validator("num_frames")
    @classmethod
    def _snap_frames(cls, v: int) -> int:
        if v == 0:
            return 0
        return LTX25Engine.snap_frames(v)

    @model_validator(mode="after")
    def _within_budget(self) -> "Ltx25Job":
        # Reject at validation time what the 32 GB budget cannot render
        # (e.g. 1920x1088 x 241), instead of failing mid-job with an OOM.
        frames = self.num_frames or int(AUTO_DURATION_MAX_S * self.frame_rate) + 1
        LTX25Engine.validate_budget(self.width, self.height, frames)
        return self


@campfire_worker(
    name="ltx25",
    # A 121-frame 1280x704 two-stage run takes a couple of minutes, 1920x1088
    # or 241 frames several: run jobs through the queue with callbacks, never
    # batch (VRAM), and leave timeout headroom.
    synchronous=False,
    max_batch_size=1,
    execution_timeout_sec=1800,
)
class Ltx25Worker(CampfireWorker[Ltx25Job, OutputKind.VIDEO]):
    """The default nvfp4 profile needs FP4 tensor cores (Blackwell) and the
    kernel wheel in wheels/ is compiled for sm_120a (consumer Blackwell, RTX
    50xx) only. The memory budget (26 GB Gemma resident alone; 19 GB DiT or
    two streamed blocks + activations) is sized for a 32 GB card. The bf16 /
    fp8 streaming profiles have no Blackwell dependency.

    Cold boot pulls ~5 GB of wheels + ~49 GB of weights (NVFP4 DiT 18.7 GB,
    Gemma 4 26.3 GB, VAEs/upscaler/duration head ~4 GB) into HF_HOME; the
    bf16 / fp8 profiles pull the 42 GB bf16 DiT instead. Keep the HF cache on
    a volume.
    """

    _engine: Optional[LTX25Engine] = None

    def warm_up(self, device: str) -> None:
        self._engine = LTX25Engine(device=device, progress=self._progress.report)
        self._engine.load()
        logger.info("LTX 2.5 engine ready")

        # Optional warm-up generation (absorbs kernel/autotune warm-up before
        # the first job). Off by default: it costs a few minutes of the boot
        # window and the first real job pays it instead, visibly.
        if os.environ.get("LTX25_WARMUP_GEN", "0") == "1":
            self._engine.generate(GenerationRequest(
                prompt="warm up: ocean waves at sunset", width=512, height=320,
                num_frames=9, frame_rate=24.0, seed=1))
            logger.info("LTX 2.5 warm-up generation done")

    def execute(self, job: Ltx25Job) -> VideoOutput:
        return VideoOutput(self._generate(job))

    @campfire_function(model=MODEL_ID)
    def generate_ltx25(self, job: Ltx25Job) -> VideoOutput:
        """Generate a video with LTX 2.5 (text-to-video / image-to-video)."""
        return VideoOutput(self._generate(job))

    def _generate(self, job: Ltx25Job) -> bytes:
        if self._engine is None:
            raise RuntimeError("warm_up() has not run")

        self._progress.report(0.02, "preparing inputs")
        files: dict[str, Any] = {}
        conditions: list[tuple[str, int, float]] = []
        if job.image is not None:
            files["image_0.png"] = job.image
            conditions.append(("image_0.png", 0, job.image_strength))
        for i, cond in enumerate(job.images, start=1):
            files[f"image_{i}.png"] = cond.image
            conditions.append((f"image_{i}.png", cond.frame, cond.strength))

        with self._storage.download_to_files(files) as paths:
            req = GenerationRequest(
                prompt=job.prompt,
                width=job.width,
                height=job.height,
                num_frames=None if job.num_frames == 0 else job.num_frames,
                auto_duration_max_s=AUTO_DURATION_MAX_S,
                frame_rate=job.frame_rate,
                seed=job.seed,
                images=[ImageInput(str(paths[name]), frame, strength)
                        for name, frame, strength in conditions],
                enhance_prompt=job.enhance_prompt,
            )
            result = self._engine.generate(req)

        logger.info("ltx25: %dx%d %df @ %.0ffps in %.1fs (%.1f MB)",
                    result.width, result.height, result.num_frames, result.frame_rate,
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
    job = Ltx25Job.model_validate_json(test_json.read_text())
    # `python -m ltx25.worker test_i2v.json path/to/image.png` inlines a local
    # image as the i2v first frame.
    if len(sys.argv) > 2:
        img = pathlib.Path(sys.argv[2]).read_bytes()
        job.image = FileUrl(url="data:image/png;base64," + base64.b64encode(img).decode(),
                            key=pathlib.Path(sys.argv[2]).name)
    w = Ltx25Worker()
    w.warm_up("cuda")
    result = w.execute(job)
    out = pathlib.Path(tempfile.mktemp(prefix="ltx25_", suffix=".mp4"))
    out.write_bytes(result.data)
    print(f"saved to {out}")
