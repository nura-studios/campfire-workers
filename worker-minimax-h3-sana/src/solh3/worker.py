"""MiniMax-H3 Campfire worker on NVIDIA Sana's Sol-H3 one-stage runtime (RTX 5090 class).

Thin Campfire wrapper around :mod:`solh3.engine` (which has no Campfire
dependency and can be run on its own). A prompt, optionally with first / last
keyframes or with reference images, to a 5-second clip and the stereo
soundtrack generated with it,
in 8 HyperFlow steps on an FP8 DiT with Sol-Attn sparse attention. See the
README for the memory model, first-boot preparation and the ``SOLH3_*`` knobs.
"""
from __future__ import annotations

import logging
from typing import Any, List, Literal, Optional, Union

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

from solh3.engine import (
    CANVAS_MULTIPLE,
    DEFAULT_RESOLUTION,
    FPS,
    MAX_REFERENCES,
    NUM_FRAMES,
    GenerationRequest,
    SolH3Engine,
)

logger = logging.getLogger(__name__)

MODEL_ID = "minimax/minimax-h3-sol"


class SolH3Job(CatalogJob):
    """Request body: a prompt, optional first / last keyframes or reference images, and the canvas."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="video",
        display=Display(
            name="MiniMax H3 (Sol-H3)",
            description="MiniMax H3 accelerated by NVIDIA Sol-H3: 8-step HyperFlow distillation, FP8, "
                        "sparse attention. 5-second text-, keyframe- and reference-to-video with native "
                        "stereo audio",
        ),
        capabilities={
            "requires_prompt": True,
            "supports_first_frame": True,
            "supports_last_frame": True,
            "supports_audio_output": True,
            "min_reference_images": 0,
            "max_reference_images": MAX_REFERENCES,
            # Reference images run MiniMax-H3's separate Ref2VA DiT, which takes no keyframes.
            "supports_keyframes_with_references": False,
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
        description="Keyframe the clip ends on (cover-cropped when there is also a first frame, "
                    "stretched when it is the only one).",
        json_schema_extra={**image_asset("last_frame")},
    )
    reference_images: List[Union[FileUrl, str]] = Field(
        default_factory=list,
        max_length=MAX_REFERENCES,
        description="Subjects, objects or scenes to put in the clip, referred to in the prompt as "
                    "<Picture 1>, <Picture 2>, ... in this order. Not combined with first/last frame. "
                    "Runs a separate DiT: switching between reference and other requests reloads it "
                    "(about a minute).",
        json_schema_extra={**image_asset("reference"), "x-ui": {"widget": "list", "type": "image"}},
    )
    resolution: Literal["768p", "480p"] = Field(
        default=DEFAULT_RESOLUTION,
        description="Short edge of the canvas. 16:9 is 1344x768 (about 1 min on an RTX 5090) "
                    "or 864x480 (about 25 s).",
    )
    width: Optional[int] = Field(
        default=None,
        ge=256,
        le=1344,
        description=f"Multiple of {CANVAS_MULTIPLE}; overrides resolution. Omit to take the "
                    "resolution at the keyframe's aspect ratio, or 16:9 without one.",
        json_schema_extra={"x-ui": {"advanced": True}},
    )
    height: Optional[int] = Field(default=None, ge=256, le=1344, description=f"Multiple of {CANVAS_MULTIPLE}",
                                  json_schema_extra={"x-ui": {"advanced": True}})
    seed: int = Field(
        default=42,
        ge=0,
        le=2 ** 32 - 1,
        json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}},
    )

    @field_validator("width", "height")
    @classmethod
    def _mult_32(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v % CANVAS_MULTIPLE != 0:
            raise ValueError(f"{v} is not a multiple of {CANVAS_MULTIPLE}")
        return v

    @model_validator(mode="after")
    def _check_canvas(self) -> "SolH3Job":
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height go together; omit both for the resolution preset")
        if self.reference_images and (self.first_frame is not None or self.last_frame is not None):
            raise ValueError("reference_images and first/last frame are separate modes; pass one or the other")
        if self.width and self.width * self.height > 768 * 1344:
            raise ValueError(f"{self.width}x{self.height} is over the 1344x768 pixel area the model generates")
        return self


@campfire_worker(
    name="minimax-h3-sana",
    # About a minute per 768p clip on a 5090; the first request at a new canvas
    # adds the block compile. Queue jobs, never batch (VRAM).
    synchronous=False,
    max_batch_size=1,
    execution_timeout_sec=900,
)
class SolH3Worker(CampfireWorker[SolH3Job, OutputKind.VIDEO]):
    """Sized for one 32 GB SM120 card (RTX 5090). The FP8 DiT (~21 GB) streams to
    the card block by block from pinned host RAM; the NVFP4 Qwen (15.7 GB) is
    parked in host RAM between requests; the VAEs visit the card for encode and
    decode. First boot downloads ~150 GB and builds the FP8 checkpoints (see README).
    """

    _engine: Optional[SolH3Engine] = None

    def warm_up(self, device: str) -> None:
        self._engine = SolH3Engine(device=device, progress=self._progress.report)
        self._engine.load()
        logger.info("Sol-H3 engine ready")

    def execute(self, job: SolH3Job) -> VideoOutput:
        return VideoOutput(self._generate(job))

    @campfire_function(model=MODEL_ID)
    def generate_minimax_h3_sol(self, job: SolH3Job) -> VideoOutput:
        """A 5-second clip with its own soundtrack, from a prompt and optional keyframes or reference images."""
        return VideoOutput(self._generate(job))

    def _generate(self, job: SolH3Job) -> bytes:
        if self._engine is None:
            raise RuntimeError("warm_up() has not run")
        self._engine.progress = self._progress.report

        self._progress.report(0.02, "preparing inputs")
        files: dict[str, Any] = {}
        if job.first_frame is not None:
            files["first_frame.png"] = job.first_frame
        if job.last_frame is not None:
            files["last_frame.png"] = job.last_frame
        references = [f"reference_{i}.png" for i in range(len(job.reference_images))]
        files.update(zip(references, job.reference_images))

        with self._storage.download_to_files(files) as paths:
            req = GenerationRequest(
                prompt=job.prompt,
                seed=job.seed,
                resolution=job.resolution,
                width=job.width,
                height=job.height,
                first_frame=str(paths["first_frame.png"]) if "first_frame.png" in paths else None,
                last_frame=str(paths["last_frame.png"]) if "last_frame.png" in paths else None,
                reference_images=[str(paths[name]) for name in references],
            )
            result = self._engine.generate(req)

        logger.info("minimax-h3-sol: %dx%d %df @ %dfps in %.1fs (%.1f MB) %s", result.width, result.height,
                    NUM_FRAMES, FPS, result.seconds, len(result.mp4) / 1e6, result.phases)
        return result.mp4


if __name__ == "__main__":
    import base64
    import pathlib
    import sys
    import tempfile

    logging.basicConfig(level=logging.INFO)
    here = pathlib.Path(__file__).parents[2]
    test_json = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "test_t2v.json"
    job = SolH3Job.model_validate_json(test_json.read_text())
    # `python -m solh3.worker test_i2v.json path/to/image.png` inlines a local
    # image as the first keyframe.
    if len(sys.argv) > 2:
        img = pathlib.Path(sys.argv[2]).read_bytes()
        job.first_frame = FileUrl(url="data:image/png;base64," + base64.b64encode(img).decode(),
                                  key=pathlib.Path(sys.argv[2]).name)
    w = SolH3Worker()
    w.warm_up("cuda")
    try:
        result = w.execute(job)
        out = pathlib.Path(tempfile.mktemp(prefix="minimax_h3_sol_", suffix=".mp4"))
        out.write_bytes(result.data)
        print(f"saved to {out}")
    finally:
        w._engine.close()
