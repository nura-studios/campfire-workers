"""Qwen-Image-2.1 Campfire worker.

One diffusers pipeline (``QwenImage21Pipeline``) serves both modes:

- text-to-image when the request carries no ``references``;
- image editing when it does: every reference becomes a condition image the
  Qwen3-VL encoder and the VAE both see, in the order given (up to 10).

Weights: ``Qwen/Qwen-Image-2.1`` (7B single-stream DiT + Qwen3-VL 8B text
encoder), bf16 on the GPU. Environment knobs read once in ``warm_up``:

- ``QWEN_IMAGE_MODEL``  model id or local path (default ``Qwen/Qwen-Image-2.1``)
- ``QWEN_CPU_OFFLOAD=1`` ``enable_model_cpu_offload`` instead of ``.to(device)``;
  slower per image but fits a 24-32 GB card
- ``QWEN_SKIP_WARMUP_RUN=1`` skip the small generation that absorbs kernel
  compilation before the worker reports ready
"""
from __future__ import annotations

import logging
import os
import random
from typing import Any, Dict, List, Literal, Optional, Union

from PIL import Image
from pydantic import Field, model_validator

from nura_campfire import (
    CampfireWorker,
    FileUrl,
    ImageOutput,
    OutputKind,
    campfire_function,
    campfire_worker,
)
from nura_campfire.catalog import CatalogJob, Display, ModelMeta, image_asset

logger = logging.getLogger(__name__)

MODEL_ID = "qwen/qwen-image-2.1"
DEFAULT_WEIGHTS = "Qwen/Qwen-Image-2.1"
MAX_REFERENCES = 10
# Latents are 16x downsampled and patched 2x2, so sides must be multiples of 32.
SIDE_MULTIPLE = 32

# Qwen's recommended wording for native RGBA output; wrapped around the
# caller's prompt when ``transparent`` is set.
TRANSPARENT_PREFIX = (
    "This is an RGBA image with transparency and a transparent background. "
)

OutputFormat = Literal["png", "webp", "jpeg"]
_PIL_FORMAT = {"png": "PNG", "webp": "WEBP", "jpeg": "JPEG"}


class QwenImage21Job(CatalogJob):
    """Request body: a prompt, optional reference images, and sampling knobs."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="image",
        display=Display(
            name="Qwen Image 2.1",
            description="Text-to-image and multi-reference editing with native 2K and transparency.",
        ),
        capabilities={
            "requires_prompt": True,
            "min_reference_images": 0,
            "max_reference_images": MAX_REFERENCES,
            "transparency": True,
        },
    )

    prompt: str = Field(
        min_length=1,
        max_length=4000,
        description="What to generate, or the edit to apply to the references.",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}},
    )
    negative_prompt: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Only used when cfg_scale > 1; Qwen-Image-2.1 is meant to run without guidance.",
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 2, "advanced": True}},
    )
    references: List[Union[FileUrl, str]] = Field(
        default_factory=list,
        max_length=MAX_REFERENCES,
        description="Condition images, in reading order. Empty for text-to-image.",
        json_schema_extra={**image_asset("reference"), "x-ui": {"widget": "list", "type": "image"}},
    )
    width: Optional[int] = Field(
        default=None,
        ge=256,
        le=4096,
        multiple_of=SIDE_MULTIPLE,
        description="Output width. Omit both width and height to size from `resolution` (and the first reference's aspect).",
        json_schema_extra={"x-ui": {"widget": "number", "step": SIDE_MULTIPLE}},
    )
    height: Optional[int] = Field(
        default=None,
        ge=256,
        le=4096,
        multiple_of=SIDE_MULTIPLE,
        description="Output height; see width.",
        json_schema_extra={"x-ui": {"widget": "number", "step": SIDE_MULTIPLE}},
    )
    resolution: int = Field(
        default=1024,
        ge=512,
        le=2048,
        description="Target side length when width/height are omitted; the model is native at 2048.",
        json_schema_extra={"x-ui": {"widget": "select", "options": [1024, 1536, 2048]}},
    )
    steps: int = Field(
        default=40,
        ge=1,
        le=100,
        description="Denoising steps; 40 is Qwen's recommendation.",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 1, "advanced": True}},
    )
    cfg_scale: float = Field(
        default=1.0,
        ge=1.0,
        le=10.0,
        description="True classifier-free guidance scale. 1.0 = off (recommended); >1 doubles the work per step.",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.1, "advanced": True}},
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description="Random seed; omit for a random one.",
        json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}},
    )
    transparent: bool = Field(
        default=False,
        description="Ask for an RGBA result with a transparent background (PNG or WebP output).",
        json_schema_extra={"x-ui": {"widget": "checkbox"}},
    )
    output_format: OutputFormat = Field(
        default="png",
        description="Encoding of the returned image.",
        json_schema_extra={"x-ui": {"widget": "select"}},
    )

    @model_validator(mode="after")
    def _check_shape(self) -> "QwenImage21Job":
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be given together, or both omitted")
        if self.transparent and self.output_format == "jpeg":
            raise ValueError("jpeg cannot carry transparency; use png or webp")
        return self


@campfire_worker(
    name="qwen-image-21",
    # One 2K image at 40 steps is tens of seconds: let the control plane run
    # jobs through its queue with callbacks, and never batch (VRAM).
    synchronous=False,
    max_batch_size=1,
    execution_timeout_sec=900,
)
class QwenImage21Worker(CampfireWorker[QwenImage21Job, OutputKind.IMAGE]):
    _pipe: Any = None
    _device: str = "cpu"

    # ----------------------------------------------------------------- load

    def warm_up(self, device: str) -> None:
        import torch
        from diffusers import QwenImage21Pipeline

        self._device = device
        weights = os.environ.get("QWEN_IMAGE_MODEL", DEFAULT_WEIGHTS)
        logger.info("loading %s (bf16) for %s", weights, device)
        pipe = QwenImage21Pipeline.from_pretrained(weights, torch_dtype=torch.bfloat16)

        if os.environ.get("QWEN_CPU_OFFLOAD", "0") == "1":
            # Keeps only the active sub-model on the GPU: fits 24-32 GB cards.
            pipe.enable_model_cpu_offload(device=device)
            logger.info("model CPU offload enabled")
        else:
            pipe.to(device)
        self._pipe = pipe

        if os.environ.get("QWEN_SKIP_WARMUP_RUN", "0") != "1":
            # Absorb CUDA kernel compilation before reporting ready.
            self._generate(QwenImage21Job(prompt="warm up", width=512, height=512, steps=2, seed=1))
            logger.info("warm-up generation done")

    # -------------------------------------------------------------- execute

    def execute(self, job: QwenImage21Job) -> ImageOutput:
        return ImageOutput(self._generate(job), format=_PIL_FORMAT[job.output_format])

    @campfire_function(model=MODEL_ID)
    def generate_qwen_image(self, job: QwenImage21Job) -> ImageOutput:
        """Generate an image from text, or edit the reference images, with Qwen-Image-2.1."""
        return ImageOutput(self._generate(job), format=_PIL_FORMAT[job.output_format])

    # ---------------------------------------------------------------- model

    def _generate(self, job: QwenImage21Job) -> Image.Image:
        import torch

        if self._pipe is None:
            raise RuntimeError("warm_up() has not run")

        params = self._pipeline_params(job)
        logger.info(
            "generate: %d reference(s), %s, %d steps, cfg %.1f, seed %s",
            len(job.references), self._shape_desc(params), job.steps, job.cfg_scale, params["seed"],
        )
        seed = params.pop("seed")
        params["generator"] = torch.Generator(device=self._device).manual_seed(seed)

        total = job.steps

        def on_step(pipe, step: int, timestep, kwargs):
            self._progress.report((step + 1) / total, f"step {step + 1}/{total}")
            if self._job.cancelled():
                pipe._interrupt = True
            return kwargs

        with torch.inference_mode():
            output = self._pipe(**params, callback_on_step_end=on_step)
        image: Image.Image = output.images[0]
        if job.transparent and image.mode != "RGBA":
            image = image.convert("RGBA")
        elif not job.transparent and image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGB")
        return image

    def _pipeline_params(self, job: QwenImage21Job) -> Dict[str, Any]:
        prompt = job.prompt
        if job.transparent:
            prompt = TRANSPARENT_PREFIX + prompt

        params: Dict[str, Any] = {
            "prompt": prompt,
            "num_inference_steps": job.steps,
            "true_cfg_scale": job.cfg_scale,
            "num_images_per_prompt": 1,
            "output_type": "pil",
            "seed": job.seed if job.seed is not None else random.randint(0, 2**32 - 1),
        }
        if job.cfg_scale > 1.0:
            params["negative_prompt"] = job.negative_prompt or ""

        if job.references:
            params["image"] = [
                self._as_condition(img) for img in self._storage.download_images(job.references)
            ]

        if job.width is not None and job.height is not None:
            params["width"], params["height"] = job.width, job.height
        else:
            # The pipeline derives width/height from output_resolution and, when
            # editing, the first condition image's aspect ratio.
            params["output_resolution"] = job.resolution
        return params

    @staticmethod
    def _as_condition(image: Image.Image) -> Image.Image:
        """Condition images keep an alpha channel (transparent-layer edits);
        anything else is RGB."""
        if image.mode == "RGBA" or "transparency" in image.info:
            return image.convert("RGBA")
        return image.convert("RGB")

    @staticmethod
    def _shape_desc(params: Dict[str, Any]) -> str:
        if "width" in params:
            return f"{params['width']}x{params['height']}"
        return f"resolution {params['output_resolution']}"


if __name__ == "__main__":
    import pathlib
    import tempfile

    test_json = pathlib.Path(__file__).parents[2] / "test.json"
    job = QwenImage21Job.model_validate_json(test_json.read_text())
    worker = QwenImage21Worker()
    worker.warm_up("cuda")
    result = worker.execute(job).to_return_value()
    out = pathlib.Path(tempfile.mkdtemp()) / f"qwen-image-21.{job.output_format}"
    out.write_bytes(result.data)
    print(f"saved to {out}")
