"""One request model per kind of model MLX-Serve serves, and how to pick one.

MLX-Serve has two media endpoints this worker fronts, ``/v1/images/generations``
and ``/v1/video/generations``, but the options behind them differ per model:
FLUX.2 klein has quality presets, edits and LoRAs; Mage-Flow Turbo runs a fixed
4 steps and takes none of those; only Qwen-Image does transparency. A field a
model cannot honor is a 400. So each kind of model is a *profile*: a spec of
what it takes, from which its request model is built with exactly those fields,
under its own catalog id. The specs follow the option tables of MLX-Serve's own
web UI.

``MLX_SERVE_MODEL`` names the MLX-Serve model (its id in ``GET /v1/models``).
The profile is read off that id (each spec's ``match``); ``MLX_SERVE_PROFILE``
names it outright for an id the patterns do not recognise.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Mapping, Optional, Union

from pydantic import BaseModel, Field, create_model, model_validator

from nura_campfire import FileUrl
from nura_campfire.catalog import (
    CatalogJob,
    Display,
    ModelMeta,
    audio_asset,
    image_asset,
    video_asset,
)

Media = Union[FileUrl, str]

FPS = 24
QUALITIES = ("fast", "good", "quality", "super")
Quality = Literal["fast", "good", "quality", "super"]
MAX_LORAS = 8


def _advanced(**ui) -> dict[str, Any]:
    return {"x-ui": {**ui, "advanced": True}}


def _prompt(description: str):
    return Field(min_length=1, max_length=8000, description=description,
                 json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}})


def _seed():
    return Field(default=None, ge=0, le=2 ** 32 - 1,
                 description="Omit for a random seed; the one used is in the X-MLX-Serve-Seed header.",
                 json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}})


def _side(default: int, lo: int, hi: int, step: int, what: str):
    return Field(default=default, ge=lo, le=hi, multiple_of=step,
                 description=f"Output {what}, a multiple of {step}.",
                 json_schema_extra={"x-ui": {"widget": "number", "step": step}})


def _quality(steps: tuple[int, ...], default: str, extra: str = ""):
    ladder = ", ".join(f"{q} {n}" for q, n in zip(QUALITIES, steps))
    return Field(default=default, description=f"Speed/quality preset, as denoising steps: {ladder}.{extra}",
                 json_schema_extra={"x-ui": {"widget": "select"}})


def _image_list(limit: int, description: str):
    return Field(default_factory=list, max_length=limit, description=description,
                 json_schema_extra={**image_asset("reference"), "x-ui": {"widget": "list", "type": "image"}})


# ---------------------------------------------------------------- LoRAs


def lora_files(env: Mapping[str, str] = os.environ) -> dict[str, Path]:
    """``{name: file}`` for the ``.safetensors`` adapters in ``MLX_SERVE_LORA_DIR``.

    Jobs name an adapter, never a path: MLX-Serve reads LoRAs from its own disk,
    and a job arriving from Showcraft must not be able to point it at any file.
    """
    root = (env.get("MLX_SERVE_LORA_DIR") or "").strip()
    if not root or not Path(root).is_dir():
        return {}
    return {p.stem: p.resolve() for p in sorted(Path(root).glob("*.safetensors"))}


def _lora_model(names: list[str]) -> type[BaseModel]:
    return create_model(
        "Lora",
        name=(Literal[tuple(names)], Field(description="An adapter in the worker's LoRA folder.")),  # type: ignore[valid-type]
        scale=(float, Field(default=1.0, ge=-4, le=4,
                            description="Strength; below 0 reverses a slider-style adapter.")),
    )


# ---------------------------------------------------------------- images


@dataclass(frozen=True)
class ImageSpec:
    key: str
    name: str
    description: str
    match: str                                  # regex on the MLX-Serve model id
    architecture: tuple[str, ...]               # prefixes of the model's `architecture`; () = unchecked
    steps: tuple[int, int, int, int]            # fast / good / quality / super
    default_quality: str = "good"
    fixed_steps: bool = False                   # distilled to one step count: no quality, no steps
    edit: bool = False                          # instruction edits, with extra references
    variation: bool = False                     # re-noise one source image
    max_references: int = 0
    guidance: Optional[float] = None            # the model's default scale; None = takes no guidance
    negative_default: str = ""
    transparent: bool = False
    ref_resolution: bool = False
    cond_weights: int = 0                       # tapped text-encoder layers; 0 = no conditioning knobs
    loras: bool = False
    alignment: int = 16
    max_side: int = 2048

    kind: ClassVar[str] = "image"
    endpoint: ClassVar[str] = "/v1/images/generations"


class ImageJob(CatalogJob):
    """What every image request shares; ``build_image_job`` adds a spec's fields."""

    SPEC: ClassVar[ImageSpec]
    LORAS: ClassVar[dict[str, Path]] = {}

    def _mode(self) -> str:
        spec = self.SPEC
        if spec.edit and spec.variation:
            return getattr(self, "mode")
        return "edit" if spec.edit else "variation"

    @model_validator(mode="after")
    def _check(self):
        spec = self.SPEC
        references = getattr(self, "references", [])
        if references and self._mode() == "variation" and len(references) > 1:
            raise ValueError("a variation takes exactly one reference image")
        weights = getattr(self, "cond_weights", None)
        if weights is not None and len(weights) != spec.cond_weights:
            raise ValueError(f"cond_weights needs exactly {spec.cond_weights} numbers, one per tapped encoder layer")
        loras = getattr(self, "loras", [])
        if len({l.name for l in loras}) != len(loras):
            raise ValueError("each LoRA can be named once")
        return self

    def num_steps(self) -> int:
        spec = self.SPEC
        explicit = getattr(self, "steps", None)
        if explicit is not None:
            return explicit
        return spec.steps[QUALITIES.index(getattr(self, "quality", spec.default_quality))]

    def to_body(self, seed: int) -> dict[str, Any]:
        """The MLX-Serve request, minus ``model`` and the reference images."""
        spec = self.SPEC
        body: dict[str, Any] = {
            "prompt": getattr(self, "prompt"), "seed": seed, "steps": self.num_steps(),
            "size": f"{getattr(self, 'width')}x{getattr(self, 'height')}",
        }
        if getattr(self, "references", None):
            if self._mode() == "edit":
                body["mode"] = "edit"
            else:
                body["strength"] = getattr(self, "strength")
        if spec.guidance is not None:
            if getattr(self, "guidance_scale") != spec.guidance:
                body["guidance_scale"] = getattr(self, "guidance_scale")
            negative = (getattr(self, "negative_prompt") or "").strip()
            if negative:
                body["negative_prompt"] = negative
        if spec.cond_weights:
            if getattr(self, "cond_gain") != 1:
                body["cond_gain"] = getattr(self, "cond_gain")
            if getattr(self, "cond_weights") is not None:
                body["cond_weights"] = getattr(self, "cond_weights")
        if getattr(self, "transparent", False):
            body["transparent"] = True
        if getattr(self, "ref_resolution", None) is not None:
            body["ref_resolution"] = getattr(self, "ref_resolution")
        loras = getattr(self, "loras", [])
        if loras:
            body["lora_paths"] = [str(self.LORAS[l.name]) for l in loras]
            body["lora_scales"] = [l.scale for l in loras]
        return body


def build_image_job(spec: ImageSpec, loras: Optional[dict[str, Path]] = None) -> type[ImageJob]:
    """The request model for ``spec``: only the fields that model takes."""
    loras = loras if spec.loras and loras else {}
    f: dict[str, Any] = {
        "prompt": (str, _prompt(
            "What to generate, or the edit to apply to the references." if spec.max_references else
            "What to generate.")),
        "width": (int, _side(1024, 256, spec.max_side, spec.alignment, "width")),
        "height": (int, _side(1024, 256, spec.max_side, spec.alignment, "height")),
    }
    if not spec.fixed_steps:
        f["quality"] = (Quality, _quality(spec.steps, spec.default_quality))
        f["steps"] = (Optional[int], Field(
            default=None, ge=1, le=50, description="Exact denoising steps, instead of the quality preset.",
            json_schema_extra=_advanced(widget="slider", step=1)))
    if spec.max_references:
        what = ("The image to edit or vary, then up to "
                f"{spec.max_references - 1} more to draw from (\"put the hat from image 2 on image 1\")."
                if spec.max_references > 1 else
                f"One image to {'edit or vary' if spec.edit and spec.variation else 'edit' if spec.edit else 'vary'}.")
        f["references"] = (list[Media], _image_list(spec.max_references, what + " Empty for text-to-image."))
    if spec.edit and spec.variation:
        f["mode"] = (Literal["edit", "variation"], Field(
            default="edit",
            description="With references: edit follows the prompt as an instruction (\"make the sword "
                        "glow\"); variation re-noises the one reference by `strength`."))
    if spec.variation:
        f["strength"] = (float, Field(default=0.6, ge=0.1, le=1,
                                      description="Variation: how far to move from the reference."))
    if spec.guidance is not None:
        f["guidance_scale"] = (float, Field(
            default=spec.guidance, ge=1, le=20, description="Classifier-free guidance scale.",
            json_schema_extra=_advanced(widget="slider", step=0.5)))
        f["negative_prompt"] = (str, Field(
            default=spec.negative_default, max_length=2000, description="What to steer away from.",
            json_schema_extra=_advanced(widget="textarea", rows=2)))
    if spec.transparent:
        f["transparent"] = (bool, Field(default=False, description="An RGBA PNG with a transparent background.",
                                        json_schema_extra={"x-ui": {"widget": "checkbox"}}))
    if spec.ref_resolution:
        f["ref_resolution"] = (Optional[int], Field(
            default=None, ge=256, le=1024,
            description="Side the references are read at; lower it when many references run out of memory.",
            json_schema_extra=_advanced()))
    if spec.cond_weights:
        f["cond_gain"] = (float, Field(default=1.0, ge=0, le=4,
                                       description="Global gain on the prompt conditioning.",
                                       json_schema_extra=_advanced(widget="slider", step=0.05)))
        f["cond_weights"] = (Optional[list[float]], Field(
            default=None, description=f"Per-layer conditioning weights: exactly {spec.cond_weights} numbers, "
                                      "one per tapped text-encoder layer.",
            json_schema_extra=_advanced()))
    if loras:
        f["loras"] = (list[_lora_model(list(loras))], Field(  # type: ignore[misc]
            default_factory=list, max_length=MAX_LORAS,
            description="LoRA adapters for a custom style; several can stack."))
    f["seed"] = (Optional[int], _seed())

    job = create_model(f"{spec.key.title().replace('-', '').replace('.', '')}Job", __base__=ImageJob, **f)
    job.SPEC = spec
    job.LORAS = loras
    job.__model__ = f"mlx-serve/{spec.key}"
    job.__model_meta__ = ModelMeta(
        type="image",
        display=Display(name=f"{spec.name} (MLX-Serve)", description=spec.description),
        capabilities={
            "requires_prompt": True,
            "min_reference_images": 0,
            "max_reference_images": spec.max_references,
            **({"transparency": True} if spec.transparent else {}),
        },
    )
    return job


_MOSS_NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"

IMAGE_SPECS: tuple[ImageSpec, ...] = (
    # The undistilled klein base packs: full step counts and real guidance.
    ImageSpec("flux2-base", "FLUX.2 klein base",
              "Undistilled FLUX.2 klein on Apple Silicon: text-to-image, instruction edits and "
              "variations, with guidance and LoRAs.",
              match=r"flux[._-]?2.*klein.*base", architecture=(),
              steps=(20, 30, 40, 50), edit=True, variation=True, max_references=4,
              guidance=1.0, cond_weights=3, loras=True, alignment=32, max_side=1536),
    ImageSpec("flux2", "FLUX.2 klein",
              "Distilled FLUX.2 klein on Apple Silicon: fast text-to-image, instruction edits and "
              "variations, with LoRAs.",
              match=r"flux[._-]?2|klein", architecture=("flux2",),
              steps=(4, 8, 12, 20), edit=True, variation=True, max_references=4,
              cond_weights=3, loras=True, alignment=32, max_side=1536),
    ImageSpec("krea-2", "Krea 2 Turbo", "Krea 2 Turbo on Apple Silicon: fast text-to-image and variations.",
              match=r"krea", architecture=("krea",),
              steps=(6, 8, 12, 16), variation=True, max_references=1, cond_weights=12),
    ImageSpec("mage-flow-edit", "Mage-Flow Edit",
              "Mage-Flow Edit on Apple Silicon: 4-step text-to-image and instruction edits.",
              match=r"mage[._-]?flow[._-]?edit", architecture=("mage_flow", "mageflow"),
              steps=(4, 4, 4, 4), fixed_steps=True, edit=True, max_references=4),
    ImageSpec("mage-flow", "Mage-Flow Turbo", "Mage-Flow Turbo on Apple Silicon: 4-step text-to-image.",
              match=r"mage[._-]?flow", architecture=("mage_flow", "mageflow"),
              steps=(4, 4, 4, 4), fixed_steps=True),
    ImageSpec("qwen-image", "Qwen-Image",
              "Qwen-Image on Apple Silicon: text-to-image, multi-reference editing, variations and "
              "transparent output.",
              match=r"qwen[._-]?image", architecture=("qwen_image",),
              steps=(20, 30, 40, 50), default_quality="quality", edit=True, variation=True,
              max_references=10, guidance=1.0, transparent=True, ref_resolution=True),
    ImageSpec("moss-image", "MOSS-Image",
              "MOSS-Image on Apple Silicon: text-to-image from prose or a one-line layout JSON of "
              "boxed objects and text.",
              match=r"moss[._-]?image", architecture=("moss_image",),
              steps=(20, 30, 40, 50), default_quality="super", guidance=3.0, negative_default=_MOSS_NEGATIVE),
)


# ---------------------------------------------------------------- videos


@dataclass(frozen=True)
class VideoSpec:
    key: str
    name: str
    description: str
    match: str
    architecture: tuple[str, ...]
    width: int
    height: int
    max_side: int
    frame_step: int                             # frame counts are frame_step * k + min_frames
    min_frames: int
    max_frames: int
    default_frames: int
    steps: tuple[int, int, int, int]            # fast / good / quality / super
    fixed_steps: int = 0                        # a distilled student's own step count; 0 = not fixed
    ltx: bool = False                           # pipelines, guidance scales, audio-to-video
    decoder: bool = False                       # LTX: the diffusion VAE decoder is available
    last_frame: bool = False
    references: bool = False                    # H3 REF2VA: image and audio references
    turbo: bool = False                         # H3: the 4-step Turbo LoRA
    chain: bool = False                         # H3: chained windows
    fast: bool = False                          # H3: the fast recipe, on unless `best`

    kind: ClassVar[str] = "video"
    endpoint: ClassVar[str] = "/v1/video/generations"


# LTX quality presets: pipeline, cfg_scale and stg_scale alongside the steps.
_LTX_PIPELINES = ("one_stage", "one_stage", "two_stage", "two_stage_hq")
_LTX_CFG = (1.0, 1.0, 3.0, 3.0)
_LTX_STG = (0.0, 0.0, 1.0, 0.0)
H3_REFERENCES = {"images": 9, "videos": 3, "audio": 3, "total": 12}


class ReferenceVideo(BaseModel):
    """A reference clip. The worker samples it at 24 fps, up to the length being generated."""

    url: Media = Field(description="The video file.", json_schema_extra={**video_asset("reference")})
    silent: bool = Field(default=False, description="Drop the clip's soundtrack instead of sending it as a reference.")


class VideoJob(CatalogJob):
    """What every video request shares; ``build_video_job`` adds a spec's fields."""

    SPEC: ClassVar[VideoSpec]

    def num_frames(self) -> int:
        """The requested length, rounded up to a frame count the model decodes."""
        spec = self.SPEC
        frames = getattr(self, "frames")
        if getattr(self, "seconds") is not None:
            frames = round(getattr(self, "seconds") * FPS)
        frames = max(spec.min_frames, frames if frames is not None else spec.default_frames)
        over = (frames - spec.min_frames) % spec.frame_step
        return frames if over == 0 else frames + spec.frame_step - over

    def _preset(self) -> int:
        return QUALITIES.index(getattr(self, "quality", "good"))

    def pipeline(self) -> str:
        explicit = getattr(self, "pipeline_mode", None)
        chosen = explicit or _LTX_PIPELINES[self._preset()]
        # Audio-to-video only runs two-stage.
        return "two_stage" if getattr(self, "audio", None) is not None and chosen == "one_stage" else chosen

    @model_validator(mode="after")
    def _check(self):
        spec = self.SPEC
        if getattr(self, "frames") is not None and getattr(self, "seconds") is not None:
            raise ValueError("frames and seconds are mutually exclusive")
        if self.num_frames() > spec.max_frames:
            raise ValueError(f"{self.num_frames()} frames is over this model's {spec.max_frames}")
        if spec.ltx and self.pipeline() != "one_stage" and (getattr(self, "width") % 64 or getattr(self, "height") % 64):
            raise ValueError("two-stage pipelines (and audio-to-video) need width and height in multiples of 64")
        steps = getattr(self, "steps", None)
        if getattr(self, "turbo", False) and steps is not None and steps > 8:
            raise ValueError("turbo runs 4 to 8 steps")
        if spec.references:
            images, audio = getattr(self, "reference_images"), getattr(self, "reference_audio")
            videos = getattr(self, "reference_videos")
            if audio and not (images or videos):
                raise ValueError("reference audio needs a reference image or video")
            if len(images) + len(videos) + len(audio) > H3_REFERENCES["total"]:
                raise ValueError(f"at most {H3_REFERENCES['total']} references in all")
            if (images or videos or audio) and getattr(self, "first_frame") is not None:
                raise ValueError("references cannot be combined with first_frame")
        return self

    def to_body(self, seed: int) -> dict[str, Any]:
        """The MLX-Serve request, minus ``model`` and the media inputs."""
        spec = self.SPEC
        preset = self._preset()
        body: dict[str, Any] = {
            "prompt": getattr(self, "prompt"), "width": getattr(self, "width"),
            "height": getattr(self, "height"), "num_frames": self.num_frames(), "seed": seed,
        }
        steps = getattr(self, "steps", None)
        if spec.fixed_steps:
            body["steps"] = spec.fixed_steps
        elif steps is not None:
            body["steps"] = steps
        elif not getattr(self, "turbo", False):   # turbo's default is the adapter's own 4
            body["steps"] = spec.steps[preset]
        if spec.ltx:
            pipeline = body["pipeline"] = self.pipeline()
            has_audio = getattr(self, "audio") is not None
            if not (has_audio and (getattr(self, "pipeline_mode") or _LTX_PIPELINES[preset]) == "one_stage"):
                cfg, stg = getattr(self, "cfg_scale"), getattr(self, "stg_scale")
                body["cfg_scale"] = cfg if cfg is not None else _LTX_CFG[preset]
                body["stg_scale"] = stg if stg is not None else _LTX_STG[preset]
                if has_audio:
                    body["cfg_audio_scale"] = getattr(self, "audio_guidance")
            if pipeline != "one_stage" and getattr(self, "refine_steps") is not None:
                body["stage2_steps"] = getattr(self, "refine_steps")
        if getattr(self, "decoder", "conv") == "diffusion":
            body["decoder"] = "diffusion"
        if getattr(self, "best", False):
            body["fast"] = False
        if getattr(self, "turbo", False):
            body["turbo"] = True
        if getattr(self, "chain_windows", 1) > 1:
            body["chain_windows"] = getattr(self, "chain_windows")
        if spec.references and getattr(self, "ref_image_size") != "match":
            body["ref_image_size"] = getattr(self, "ref_image_size")
        return body


def build_video_job(spec: VideoSpec) -> type[VideoJob]:
    """The request model for ``spec``: only the fields that model takes."""
    align = 32
    ladder = f"{spec.frame_step}k+{spec.min_frames}"
    f: dict[str, Any] = {
        "prompt": (str, _prompt(
            "The clip: subject, motion, camera, and what is heard." if spec.ltx else
            "Raw H3 prompt, soundtrack included: describe speakers and quote their lines, ambience, music.")),
        "width": (int, _side(spec.width, 256, spec.max_side, align, "width")),
        "height": (int, _side(spec.height, 256, spec.max_side, align, "height")),
        "frames": (Optional[int], Field(
            default=None, ge=spec.min_frames, le=spec.max_frames,
            description=f"Frames at {FPS} fps, rounded up to the next {ladder}. Default {spec.default_frames}.",
            json_schema_extra={"x-fps": FPS})),
        "seconds": (Optional[float], Field(default=None, gt=0,
                                           description=f"Duration instead of frames, at {FPS} fps.")),
    }
    if not spec.fixed_steps:
        f["quality"] = (Quality, _quality(
            spec.steps, "good",
            " Quality and super also switch to the two-stage pipelines." if spec.ltx else ""))
        f["steps"] = (Optional[int], Field(
            default=None, ge=4, le=50,
            description="Exact denoising steps, instead of the quality preset."
                        + (" Under 16 the picture is rough without turbo." if spec.turbo else ""),
            json_schema_extra=_advanced(widget="slider", step=1)))
    f["first_frame"] = (Optional[Media], Field(default=None, description="First-frame conditioning image.",
                                               json_schema_extra={**image_asset("first_frame")}))
    if spec.last_frame:
        f["last_frame"] = (Optional[Media], Field(default=None, description="Last-frame conditioning image.",
                                                  json_schema_extra={**image_asset("last_frame")}))
    if spec.ltx:
        f["pipeline_mode"] = (Optional[Literal["one_stage", "two_stage", "two_stage_hq"]], Field(
            default=None, description="The pipeline, instead of the quality preset's. The two-stage ones "
                                      "render at half resolution and refine; they need sides in multiples of 64.",
            json_schema_extra=_advanced()))
        f["cfg_scale"] = (Optional[float], Field(default=None, ge=1, le=10,
                                                 description="Prompt guidance, instead of the quality preset's.",
                                                 json_schema_extra=_advanced()))
        f["stg_scale"] = (Optional[float], Field(default=None, ge=0, le=4,
                                                 description="Spatio-temporal guidance, instead of the preset's.",
                                                 json_schema_extra=_advanced()))
        f["refine_steps"] = (Optional[int], Field(default=None, ge=1, le=6,
                                                  description="Second-stage steps of a two-stage pipeline.",
                                                  json_schema_extra=_advanced()))
        f["audio"] = (Optional[Media], Field(
            default=None, description="A soundtrack to drive the video (audio-to-video).",
            json_schema_extra={**audio_asset("driving_audio")}))
        f["audio_guidance"] = (float, Field(default=7.0, ge=1, le=12,
                                            description="How closely the video follows `audio`.",
                                            json_schema_extra=_advanced()))
    if spec.decoder:
        f["decoder"] = (Literal["conv", "diffusion"], Field(
            default="conv", description="VAE decoder: diffusion is sharper and slower.",
            json_schema_extra=_advanced()))
    if spec.turbo:
        f["turbo"] = (bool, Field(default=False,
                                  description="4-step sampling with the pack's Turbo LoRA (turbo_lora.safetensors)."))
    if spec.fast:
        f["best"] = (bool, Field(default=False, description="Turn the fast recipe off: slower, exact.",
                                 json_schema_extra=_advanced(widget="checkbox")))
    if spec.chain:
        f["chain_windows"] = (int, Field(
            default=1, ge=1, le=6,
            description="Generate this many windows back to back, each continuing from the last frame "
                        "of the one before.",
            json_schema_extra=_advanced()))
    if spec.references:
        f["reference_images"] = (list[Media], _image_list(
            H3_REFERENCES["images"],
            "Ordered reference images, <Picture 1>, <Picture 2> ... in the prompt. Not with first_frame."))
        f["reference_videos"] = (list[ReferenceVideo], Field(
            default_factory=list, max_length=H3_REFERENCES["videos"],
            description="Reference clips, with their soundtracks unless marked silent. Each is "
                        f"sampled at {FPS} fps, up to the length being generated. Not with first_frame."))
        f["reference_audio"] = (list[Media], Field(
            default_factory=list, max_length=H3_REFERENCES["audio"],
            description="Reference audio clips (a voice, a sound). Needs a reference image or video.",
            json_schema_extra={**audio_asset("reference"), "x-ui": {"widget": "list", "type": "audio"}}))
        f["ref_image_size"] = (Literal["match", "max"], Field(
            default="match", description="How reference images are sized.", json_schema_extra=_advanced()))
    f["seed"] = (Optional[int], _seed())

    job = create_model(f"{spec.key.title().replace('-', '').replace('.', '')}Job", __base__=VideoJob, **f)
    job.SPEC = spec
    job.__model__ = f"mlx-serve/{spec.key}"
    job.__model_meta__ = ModelMeta(
        type="video",
        display=Display(name=f"{spec.name} (MLX-Serve)", description=spec.description),
        capabilities={
            "requires_prompt": True,
            "supports_first_frame": True,
            "supports_last_frame": spec.last_frame,
            "supports_reference_images": spec.references,
            "supports_reference_videos": spec.references,
            "supports_reference_audio": spec.references or spec.ltx,
            "supports_audio_output": True,
        },
    )
    return job


_LTX = dict(architecture=("AudioVideo",), width=768, height=512, max_side=1920, frame_step=8, min_frames=9,
            max_frames=193, default_frames=97, steps=(8, 8, 30, 15), ltx=True, last_frame=True)
_H3 = dict(architecture=("minimax_h3",), width=960, height=544, max_side=1536, frame_step=17, min_frames=5,
           max_frames=362, default_frames=124, steps=(16, 30, 30, 50))

VIDEO_SPECS: tuple[VideoSpec, ...] = (
    VideoSpec("ltx-2.5", "LTX-2.5",
              "LTX-2.5 on Apple Silicon: text-, image- and audio-to-video with a generated "
              "soundtrack, and an optional diffusion decoder.",
              match=r"ltx[._-]?2\.5", decoder=True, **_LTX),
    VideoSpec("ltx", "LTX-Video",
              "LTX-Video on Apple Silicon: text-, image- and audio-to-video with a generated soundtrack.",
              match=r"ltx", **_LTX),
    VideoSpec("fasth3-omni", "FastH3 Omni",
              "FastH3 Omni on Apple Silicon: 8-step MiniMax H3 with image and audio references, and "
              "stereo audio generated in the same pass.",
              match=r"fasth3", fixed_steps=8, references=True, **_H3),
    VideoSpec("minimax-h3-ref2va", "MiniMax H3 REF2VA",
              "MiniMax H3 on Apple Silicon, reference pack: ordered image and audio references, with "
              "stereo audio generated in the same pass.",
              match=r"h3.*ref2va", references=True, fast=True, **_H3),
    VideoSpec("minimax-h3", "MiniMax H3",
              "MiniMax H3 on Apple Silicon: text-to-video and first/last frame, with stereo audio "
              "generated in the same pass.",
              match=r"minimax[._-]?h3|\bh3\b", last_frame=True, turbo=True, chain=True, fast=True, **_H3),
)


# ---------------------------------------------------------------- registry

Spec = Union[ImageSpec, VideoSpec]
# Order matters: the narrower pattern of a family comes before the wider one.
SPECS: dict[str, Spec] = {s.key: s for s in (*IMAGE_SPECS, *VIDEO_SPECS)}


@dataclass(frozen=True)
class Profile:
    """A spec and the request model built from it."""

    spec: Spec
    job: type[CatalogJob]

    @property
    def key(self) -> str:
        return self.spec.key

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def endpoint(self) -> str:
        return self.spec.endpoint

    @property
    def catalog_id(self) -> str:
        return self.job.__model__


class ProfileError(RuntimeError):
    pass


def profile_key(model_id: str) -> Optional[str]:
    """The profile an MLX-Serve model id belongs to, or None."""
    name = model_id.split("@")[0]
    for spec in SPECS.values():
        if re.search(spec.match, name, re.IGNORECASE):
            return spec.key
    return None


def build_profile(key: str, loras: Optional[dict[str, Path]] = None) -> Profile:
    spec = SPECS[key]
    job = build_image_job(spec, loras) if isinstance(spec, ImageSpec) else build_video_job(spec)
    return Profile(spec, job)


def from_env(env: Mapping[str, str] = os.environ) -> tuple[Profile, str]:
    """``(profile, MLX-Serve model id)`` from ``MLX_SERVE_MODEL`` / ``MLX_SERVE_PROFILE``."""
    known = ", ".join(SPECS)
    model_id = (env.get("MLX_SERVE_MODEL") or "").strip()
    if not model_id:
        raise ProfileError(
            "MLX_SERVE_MODEL is not set: name the MLX-Serve model this worker serves, by its id in "
            "GET /v1/models (for example krea/Krea-2-Turbo)")
    key = (env.get("MLX_SERVE_PROFILE") or "").strip() or profile_key(model_id)
    if key is None:
        raise ProfileError(f"cannot tell what kind of model {model_id!r} is; set MLX_SERVE_PROFILE to one of: {known}")
    if key not in SPECS:
        raise ProfileError(f"MLX_SERVE_PROFILE={key!r} is not one of: {known}")
    return build_profile(key, lora_files(env)), model_id
