"""Ideogram 4 (nf4) Campfire worker.

One diffusers pipeline (``Ideogram4Pipeline``) does text-to-image. The model
was trained only on structured JSON captions, so a request either carries one
(``magic_prompt=False``) or has its plain prompt expanded into one first
(``magic_prompt=True``, the default) by the pipeline's own Qwen3-VL text
encoder with a small LM head grafted on, schema-constrained by ``outlines``.

Weights: ``ideogram-ai/ideogram-4-nf4-diffusers`` (gated; needs ``HF_TOKEN``),
a 9.3B single-stream DiT in two copies (conditional and unconditional branch)
plus the Qwen3-VL 8B encoder, all bitsandbytes nf4: about 16 GB, plus the
1.2 GB caption head. Environment knobs read once in ``warm_up``:

- ``IDEOGRAM_MODEL``  model id or local path (default ``ideogram-ai/ideogram-4-nf4-diffusers``)
- ``IDEOGRAM_WARMUP_RUN=1`` run a small generation that absorbs kernel
  compilation before the worker reports ready (off by default: it would cost
  every start)
"""
from __future__ import annotations

import json
import logging
import os
import random
from typing import Any, Dict, Literal, Optional, Tuple

from PIL import Image
from pydantic import Field, model_validator

from nura_campfire import (
    CampfireWorker,
    ImageOutput,
    OutputKind,
    campfire_function,
    campfire_worker,
)
from nura_campfire.catalog import CatalogJob, Display, ModelMeta

logger = logging.getLogger(__name__)

MODEL_ID = "ideogram-ai/ideogram-4"
DEFAULT_WEIGHTS = "ideogram-ai/ideogram-4-nf4-diffusers"
CAPTION_HEAD = "diffusers/qwen3-vl-8b-instruct-lm-head"
# VAE downsamples 8x and latents are patched 2x2.
SIDE_MULTIPLE = 16
MAX_ASPECT = 6.0

# Ideogram's sampler presets: (steps, main steps at guidance 7 before the
# polish steps at guidance 3, schedule mu, schedule std).
Preset = Literal["quality_48", "default_20", "turbo_12"]
_PRESETS: Dict[str, Tuple[int, int, float, float]] = {
    "quality_48": (48, 45, 0.0, 1.5),
    "default_20": (20, 18, 0.0, 1.75),
    "turbo_12": (12, 11, 0.5, 1.75),
}

OutputFormat = Literal["png", "webp", "jpeg"]
_PIL_FORMAT = {"png": "PNG", "webp": "WEBP", "jpeg": "JPEG"}


class Ideogram4Job(CatalogJob):
    """Request body: a prompt (plain, or a JSON caption), size, and sampler preset."""

    __model__ = MODEL_ID
    __model_meta__ = ModelMeta(
        type="image",
        display=Display(
            name="Ideogram 4",
            description="Design-focused text-to-image with strong typography, layout and color-palette control.",
        ),
        capabilities={
            "requires_prompt": True,
            "min_reference_images": 0,
            "max_reference_images": 0,
            "transparency": False,
        },
    )

    prompt: str = Field(
        min_length=1,
        max_length=20000,
        description=(
            "What to generate. With magic_prompt, plain text; without it, an Ideogram 4 "
            "structured JSON caption (a JSON object)."
        ),
        json_schema_extra={"x-ui": {"widget": "textarea", "rows": 6}},
    )
    magic_prompt: bool = Field(
        default=True,
        description=(
            "Expand the prompt into a structured JSON caption before generating. "
            "Turn off to pass your own JSON caption as the prompt."
        ),
        json_schema_extra={"x-ui": {"widget": "checkbox"}},
    )
    width: int = Field(
        default=1024,
        ge=256,
        le=2048,
        multiple_of=SIDE_MULTIPLE,
        description="Output width.",
        json_schema_extra={"x-ui": {"widget": "number", "step": SIDE_MULTIPLE}},
    )
    height: int = Field(
        default=1024,
        ge=256,
        le=2048,
        multiple_of=SIDE_MULTIPLE,
        description="Output height. Aspect ratio up to 6:1 either way.",
        json_schema_extra={"x-ui": {"widget": "number", "step": SIDE_MULTIPLE}},
    )
    preset: Preset = Field(
        default="quality_48",
        description="Ideogram's sampler preset: 48, 20 or 12 steps.",
        json_schema_extra={"x-ui": {"widget": "select", "advanced": True}},
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description="Random seed; omit for a random one.",
        json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}},
    )
    output_format: OutputFormat = Field(
        default="png",
        description="Encoding of the returned image.",
        json_schema_extra={"x-ui": {"widget": "select"}},
    )

    @model_validator(mode="after")
    def _check(self) -> "Ideogram4Job":
        if max(self.width, self.height) / min(self.width, self.height) > MAX_ASPECT:
            raise ValueError(f"aspect ratio must be at most {MAX_ASPECT:g}:1")
        if not self.magic_prompt:
            try:
                caption = json.loads(self.prompt)
            except json.JSONDecodeError as e:
                raise ValueError(f"with magic_prompt off, prompt must be a JSON caption: {e}") from None
            if not isinstance(caption, dict):
                raise ValueError("with magic_prompt off, prompt must be a JSON object")
        return self


# Canonical key order of a caption (Ideogram's CaptionVerifier); captions are
# trained in this order.
_STYLE_ORDER_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
_STYLE_ORDER_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
_COMPOSITION_ORDER = ("background", "elements")
_ELEMENT_ORDER_TEXT = ("type", "bbox", "text", "desc", "color_palette")
_ELEMENT_ORDER_OBJ = ("type", "bbox", "desc", "color_palette")


def _ordered(d: Dict[str, Any], order) -> Dict[str, Any]:
    return {k: d[k] for k in (*[k for k in order if k in d], *[k for k in d if k not in order])}


def canonical_caption(caption: Dict[str, Any]) -> str:
    """``caption`` with its nested keys in canonical order, as minified JSON."""
    style = caption.get("style_description")
    if isinstance(style, dict):
        caption["style_description"] = _ordered(
            style, _STYLE_ORDER_ART if "art_style" in style else _STYLE_ORDER_PHOTO
        )
    comp = caption.get("compositional_deconstruction")
    if isinstance(comp, dict):
        comp = _ordered(comp, _COMPOSITION_ORDER)
        if isinstance(comp.get("elements"), list):
            comp["elements"] = [
                _ordered(e, _ELEMENT_ORDER_TEXT if e.get("type") == "text" else _ELEMENT_ORDER_OBJ)
                if isinstance(e, dict) else e
                for e in comp["elements"]
            ]
        caption["compositional_deconstruction"] = comp
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


@campfire_worker(
    name="ideogram-4",
    # Two transformer passes per step: about 1.5 min at 1024x1536 / 20 steps,
    # nearly 10 at 2048x2048 / 48 on an RTX 5090. Let the control plane run jobs
    # through its queue with callbacks, and never batch.
    synchronous=False,
    max_batch_size=1,
    execution_timeout_sec=1800,
)
class Ideogram4Worker(CampfireWorker[Ideogram4Job, OutputKind.IMAGE]):
    _pipe: Any = None
    _device: str = "cpu"

    # ----------------------------------------------------------------- load

    def warm_up(self, device: str) -> None:
        import torch
        from diffusers import Ideogram4Pipeline, Ideogram4PromptEnhancerHead

        # nf4 (bitsandbytes) is CUDA-only, and a CPU fallback would be unusably
        # slow: refuse to start rather than serve from the CPU.
        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(f"Ideogram 4 nf4 needs a CUDA GPU (device {device!r}, CUDA available: "
                               f"{torch.cuda.is_available()})")
        self._device = device
        weights = os.environ.get("IDEOGRAM_MODEL", DEFAULT_WEIGHTS)
        logger.info("loading %s (nf4) for %s", weights, device)
        # The LM head that makes the text encoder generative, for magic prompt.
        head = Ideogram4PromptEnhancerHead.from_pretrained(CAPTION_HEAD, dtype=torch.bfloat16)
        # bitsandbytes-quantized components are placed on the GPU as they load;
        # .to() moves the rest (VAE, caption head).
        self._pipe = Ideogram4Pipeline.from_pretrained(
            weights, prompt_enhancer_head=head, dtype=torch.bfloat16
        ).to(device)

        if os.environ.get("IDEOGRAM_WARMUP_RUN", "0") == "1":
            # Absorb CUDA kernel compilation before reporting ready.
            self._generate(Ideogram4Job(
                prompt='{"high_level_description":"warm up"}', magic_prompt=False,
                width=512, height=512, preset="turbo_12", seed=1,
            ))
            logger.info("warm-up generation done")

    # -------------------------------------------------------------- execute

    def execute(self, job: Ideogram4Job) -> ImageOutput:
        return ImageOutput(self._generate(job), format=_PIL_FORMAT[job.output_format])

    @campfire_function(model=MODEL_ID)
    def generate_ideogram_image(self, job: Ideogram4Job) -> ImageOutput:
        """Generate an image from a prompt or a structured JSON caption with Ideogram 4."""
        return ImageOutput(self._generate(job), format=_PIL_FORMAT[job.output_format])

    # ---------------------------------------------------------------- model

    def _generate(self, job: Ideogram4Job) -> Image.Image:
        import torch

        if self._pipe is None:
            raise RuntimeError("warm_up() has not run")

        seed = job.seed if job.seed is not None else random.randint(0, 2**32 - 1)
        generator = torch.Generator(device=self._device).manual_seed(seed)
        caption = self._caption(job, generator)
        self._raise_if_cancelled()

        steps, main, mu, std = _PRESETS[job.preset]
        logger.info("generate: %dx%d, %s, seed %d", job.width, job.height, job.preset, seed)

        def on_step(pipe, step: int, timestep, kwargs):
            self._progress.report((step + 1) / steps, f"step {step + 1}/{steps}")
            if self._job.cancelled():
                pipe._interrupt = True
            return kwargs

        with torch.inference_mode():
            output = self._pipe(
                prompt=caption,
                height=job.height,
                width=job.width,
                num_inference_steps=steps,
                guidance_schedule=(7.0,) * main + (3.0,) * (steps - main),
                mu=mu,
                std=std,
                generator=generator,
                output_type="pil",
                callback_on_step_end=on_step,
            )
        # An interrupted pipeline still decodes its half-denoised latents:
        # fail the job rather than return that.
        self._raise_if_cancelled()
        return output.images[0].convert("RGB")

    def _raise_if_cancelled(self) -> None:
        if self._job.cancelled():
            raise RuntimeError("job cancelled")

    def _caption(self, job: Ideogram4Job, generator) -> str:
        """The structured JSON caption to condition on."""
        if not job.magic_prompt:
            return canonical_caption(json.loads(job.prompt))
        self._progress.report(0.0, "magic prompt")
        caption = self._pipe.upsample_prompt(
            job.prompt, height=job.height, width=job.width, generator=generator, device=self._device
        )[0]
        logger.info("caption: %s", caption)
        return caption


if __name__ == "__main__":
    import pathlib
    import tempfile

    test_json = pathlib.Path(__file__).parents[2] / "test.json"
    job = Ideogram4Job.model_validate_json(test_json.read_text())
    worker = Ideogram4Worker()
    worker.warm_up("cuda")
    result = worker.execute(job).to_return_value()
    out = pathlib.Path(tempfile.mkdtemp()) / f"ideogram-4.{job.output_format}"
    out.write_bytes(result.data)
    print(f"saved to {out}")
