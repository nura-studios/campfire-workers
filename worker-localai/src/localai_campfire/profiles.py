"""One request model per kind of model LocalAI serves, and how to pick one.

LocalAI has one image endpoint and one video endpoint, and both take the same
fields whatever the model. What a model does with them differs: a distilled
FLUX ignores a negative prompt, only the edit models read reference images,
a Wan image-to-video model needs a first frame, MiniMax-H3 only makes frame
counts of 17k+5. So each family of models is a *profile*: a spec of what it
takes, from which its request model is built with exactly those fields, under
its own catalog id. Two generic profiles, ``image`` and ``video``, serve any
model no family matches.

``LOCALAI_MODEL`` names the LocalAI model (its id in ``GET /v1/models``, which
for a gallery model is the gallery name). The profile is read off that id
(each spec's ``match``); ``LOCALAI_PROFILE`` names it outright for an id the
patterns do not recognise.

Steps and guidance default to the model's own configuration in LocalAI (its
YAML), so a job sends them only when it sets them.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Optional, Union

from pydantic import Field, create_model, model_validator

from nura_campfire import FileUrl
from nura_campfire.catalog import CatalogJob, Display, ModelMeta, image_asset

Media = Union[FileUrl, str]

MAX_SEED = 2 ** 31 - 1          # LocalAI's video seed is an int32


def _advanced(**ui) -> dict[str, Any]:
    return {"x-ui": {**ui, "advanced": True}}


def _prompt(description: str):
    return Field(min_length=1, max_length=8000, description=description,
                 json_schema_extra={"x-ui": {"widget": "textarea", "rows": 4}})


def _negative():
    return Field(default="", max_length=2000, description="What to steer away from.",
                 json_schema_extra=_advanced(widget="textarea", rows=2))


def _seed():
    return Field(default=None, ge=0, le=MAX_SEED,
                 description="Omit for a random seed; the one used is in the X-LocalAI-Seed header.",
                 json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}})


def _side(default: Optional[int], lo: int, hi: int, step: int, what: str):
    return Field(default=default, ge=lo, le=hi, multiple_of=step,
                 description=f"Output {what}, a multiple of {step}."
                             + ("" if default is not None else " Omit for the model's own default."),
                 json_schema_extra={"x-ui": {"widget": "number", "step": step}})


def _steps(default: Optional[int]):
    return Field(default=default, ge=1, le=100,
                 description="Denoising steps." + ("" if default is not None else
                                                   " Omit for the model's own setting in LocalAI."),
                 json_schema_extra=_advanced(widget="slider", step=1))


def _class_name(key: str) -> str:
    return f"{key.title().replace('-', '').replace('.', '')}Job"


# ---------------------------------------------------------------- images


@dataclass(frozen=True)
class ImageSpec:
    key: str
    name: str
    description: str
    match: str = ""                             # regex on the LocalAI model id; "" = only by LOCALAI_PROFILE
    steps: Optional[int] = None                 # None = the model's own config in LocalAI
    negative: bool = False                      # runs real guidance, so a negative prompt has an effect
    max_references: int = 0                     # images an edit model draws from
    size: int = 1024
    max_side: int = 2048

    kind: ClassVar[str] = "image"
    endpoint: ClassVar[str] = "/v1/images/generations"


class ImageJob(CatalogJob):
    """What every image request shares; ``build_image_job`` adds a spec's fields."""

    SPEC: ClassVar[ImageSpec]

    def to_body(self, seed: int) -> dict[str, Any]:
        """The LocalAI request, minus ``model`` and the reference images."""
        body: dict[str, Any] = {
            "prompt": getattr(self, "prompt"), "seed": seed,
            "size": f"{getattr(self, 'width')}x{getattr(self, 'height')}",
        }
        if getattr(self, "steps") is not None:
            body["step"] = getattr(self, "steps")
        negative = (getattr(self, "negative_prompt", "") or "").strip()
        if negative:
            body["negative_prompt"] = negative
        return body


def build_image_job(spec: ImageSpec) -> type[ImageJob]:
    """The request model for ``spec``: only the fields that model takes."""
    f: dict[str, Any] = {
        "prompt": (str, _prompt(
            "What to generate, or the edit to apply to the references." if spec.max_references else
            "What to generate.")),
        "width": (int, _side(spec.size, 256, spec.max_side, 16, "width")),
        "height": (int, _side(spec.size, 256, spec.max_side, 16, "height")),
        "steps": (Optional[int], _steps(spec.steps)),
    }
    if spec.negative:
        f["negative_prompt"] = (str, _negative())
    if spec.max_references:
        f["references"] = (list[Media], Field(
            default_factory=list, max_length=spec.max_references,
            description=f"Up to {spec.max_references} images to edit or draw from. Empty for text-to-image.",
            json_schema_extra={**image_asset("reference"), "x-ui": {"widget": "list", "type": "image"}}))
    f["seed"] = (Optional[int], _seed())

    job = create_model(_class_name(spec.key), __base__=ImageJob, **f)
    job.SPEC = spec
    job.__model__ = f"localai/{spec.key}"
    job.__model_meta__ = ModelMeta(
        type="image",
        display=Display(name=f"{spec.name} (LocalAI)", description=spec.description),
        capabilities={
            "requires_prompt": True,
            "min_reference_images": 0,
            "max_reference_images": spec.max_references,
        },
    )
    return job


IMAGE_SPECS: tuple[ImageSpec, ...] = (
    ImageSpec("flux-kontext", "FLUX.1 Kontext",
              "FLUX.1 Kontext in LocalAI: instruction edits of reference images, and text-to-image.",
              match=r"kontext", max_references=4),
    ImageSpec("flux2", "FLUX.2",
              "FLUX.2 (klein or dev) in LocalAI: text-to-image and multi-reference editing.",
              match=r"flux[._-]?2", max_references=4),
    ImageSpec("flux", "FLUX",
              "A FLUX model in LocalAI (FLUX.1 dev, schnell, Krea; FLUX.3 klein): text-to-image.",
              match=r"flux"),
    ImageSpec("qwen-image-edit", "Qwen-Image-Edit",
              "Qwen-Image-Edit in LocalAI: instruction edits of up to three reference images.",
              match=r"qwen[._-]?image[._-]?edit", negative=True, max_references=3),
    ImageSpec("qwen-image", "Qwen-Image", "Qwen-Image in LocalAI: text-to-image, strong at rendering text.",
              match=r"qwen[._-]?image", negative=True),
    # The gallery's ggml entry inherits 25 steps from its template; the model is distilled for 9.
    ImageSpec("z-image-turbo", "Z-Image Turbo", "Z-Image Turbo in LocalAI: fast text-to-image.",
              match=r"z[._-]?image[._-]?turbo", steps=9),
    ImageSpec("z-image", "Z-Image", "Z-Image in LocalAI: text-to-image.",
              match=r"z[._-]?image", negative=True),
    ImageSpec("sd3", "Stable Diffusion 3", "Stable Diffusion 3 / 3.5 in LocalAI: text-to-image.",
              match=r"sd[._-]?3|stable[._-]?diffusion[._-]?3", negative=True),
    ImageSpec("image", "Image model",
              "Any image model LocalAI serves: prompt, negative prompt, size, steps and seed.",
              negative=True),
)


# ---------------------------------------------------------------- videos


@dataclass(frozen=True)
class VideoSpec:
    key: str
    name: str
    description: str
    match: str = ""
    width: Optional[int] = None                 # None = the backend's default canvas
    height: Optional[int] = None
    max_side: int = 1920
    fps: Optional[int] = None                   # None = the backend's; then lengths are frames only
    fixed_fps: bool = False                     # the engine ignores a requested rate
    frame_step: int = 1                         # frame counts are frame_step * k + min_frames
    min_frames: int = 1
    max_frames: int = 512
    default_frames: Optional[int] = None        # None = the backend's default
    first_frame: bool = False
    first_frame_required: bool = False
    last_frame: bool = False
    max_references: int = 0                     # MiniMax-H3 REF2VA: reference images
    guidance: bool = True                       # takes a cfg_scale and a negative prompt
    audio: bool = False                         # the clip comes with a soundtrack

    kind: ClassVar[str] = "video"
    endpoint: ClassVar[str] = "/video"


class VideoJob(CatalogJob):
    """What every video request shares; ``build_video_job`` adds a spec's fields."""

    SPEC: ClassVar[VideoSpec]

    def num_frames(self) -> Optional[int]:
        """The requested length, rounded up to a frame count the model decodes."""
        spec = self.SPEC
        frames = getattr(self, "frames")
        seconds = getattr(self, "seconds", None)
        if seconds is not None:
            frames = round(seconds * (getattr(self, "fps", None) or spec.fps))
        if frames is None:
            frames = spec.default_frames
        if frames is None:
            return None
        frames = max(spec.min_frames, frames)
        over = (frames - spec.min_frames) % spec.frame_step
        return frames if over == 0 else frames + spec.frame_step - over

    @model_validator(mode="after")
    def _check(self):
        spec = self.SPEC
        if getattr(self, "frames") is not None and getattr(self, "seconds", None) is not None:
            raise ValueError("frames and seconds are mutually exclusive")
        frames = self.num_frames()
        if frames is not None and frames > spec.max_frames:
            raise ValueError(f"{frames} frames is over this model's {spec.max_frames}")
        if spec.first_frame_required and getattr(self, "first_frame") is None:
            raise ValueError("this model animates an image: first_frame is required")
        if getattr(self, "reference_images", None) and getattr(self, "first_frame", None) is not None:
            raise ValueError("reference_images cannot be combined with first_frame")
        return self

    def to_body(self, seed: int) -> dict[str, Any]:
        """The LocalAI request, minus ``model`` and the media inputs."""
        spec = self.SPEC
        body: dict[str, Any] = {"prompt": getattr(self, "prompt"), "seed": seed}
        optional = {
            "width": getattr(self, "width"), "height": getattr(self, "height"),
            "num_frames": self.num_frames(),
            "fps": None if spec.fixed_fps else getattr(self, "fps", None) or spec.fps,
            "step": getattr(self, "steps"),
            "cfg_scale": getattr(self, "cfg_scale", None),
            "negative_prompt": (getattr(self, "negative_prompt", "") or "").strip() or None,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        return body


def build_video_job(spec: VideoSpec) -> type[VideoJob]:
    """The request model for ``spec``: only the fields that model takes."""
    ladder = f"{spec.frame_step}k+{spec.min_frames}"
    length = (f" Rounded up to the next {ladder}." if spec.frame_step > 1 else "") + (
        f" Default {spec.default_frames}." if spec.default_frames else " Omit for the model's own default.")
    f: dict[str, Any] = {
        "prompt": (str, _prompt(
            "The clip: subject, motion, camera, and what is heard." if spec.audio else
            "The clip: subject, motion, camera.")),
        "width": (Optional[int], _side(spec.width, 256, spec.max_side, 32, "width")),
        "height": (Optional[int], _side(spec.height, 256, spec.max_side, 32, "height")),
        "frames": (Optional[int], Field(
            default=None, ge=spec.min_frames, le=spec.max_frames,
            description=(f"Frames at {spec.fps} fps." if spec.fps else "Number of frames.") + length,
            json_schema_extra={"x-fps": spec.fps} if spec.fps else None)),
    }
    if spec.fps:
        f["seconds"] = (Optional[float], Field(default=None, gt=0,
                                               description=f"Duration instead of frames, at {spec.fps} fps."))
    else:
        f["fps"] = (Optional[int], Field(default=None, ge=1, le=60,
                                         description="Frames per second. Omit for the model's own default.",
                                         json_schema_extra=_advanced()))
    f["steps"] = (Optional[int], _steps(None))
    if spec.guidance:
        f["cfg_scale"] = (Optional[float], Field(
            default=None, ge=1, le=20,
            description="Classifier-free guidance scale. Omit for the model's own setting in LocalAI.",
            json_schema_extra=_advanced(widget="slider", step=0.5)))
        f["negative_prompt"] = (str, _negative())
    if spec.first_frame:
        f["first_frame"] = (Optional[Media], Field(
            default=None,
            description="The image to animate." if spec.first_frame_required else "First-frame conditioning image.",
            json_schema_extra={**image_asset("first_frame")}))
    if spec.last_frame:
        f["last_frame"] = (Optional[Media], Field(default=None, description="Last-frame conditioning image.",
                                                  json_schema_extra={**image_asset("last_frame")}))
    if spec.max_references:
        f["reference_images"] = (list[Media], Field(
            default_factory=list, max_length=spec.max_references,
            description="Ordered reference images, <Picture 1>, <Picture 2> ... in the prompt."
                        + (" Not with first_frame." if spec.first_frame else ""),
            json_schema_extra={**image_asset("reference"), "x-ui": {"widget": "list", "type": "image"}}))
    f["seed"] = (Optional[int], _seed())

    job = create_model(_class_name(spec.key), __base__=VideoJob, **f)
    job.SPEC = spec
    job.__model__ = f"localai/{spec.key}"
    job.__model_meta__ = ModelMeta(
        type="video",
        display=Display(name=f"{spec.name} (LocalAI)", description=spec.description),
        capabilities={
            "requires_prompt": True,
            "supports_first_frame": spec.first_frame,
            "supports_last_frame": spec.last_frame,
            "supports_reference_images": bool(spec.max_references),
            "supports_reference_videos": False,
            "supports_reference_audio": False,
            "supports_audio_output": spec.audio,
        },
    )
    return job


_WAN = dict(width=832, height=480, max_side=1280, fps=16, frame_step=4, min_frames=1, max_frames=161,
            default_frames=33)
_LTX = dict(width=768, height=512, fps=24, frame_step=8, min_frames=1, max_frames=257, default_frames=97,
            first_frame=True, last_frame=True, audio=True)
# The engine runs at 24 fps with guidance 1 whatever is asked.
_H3 = dict(width=960, height=544, max_side=1536, fps=24, fixed_fps=True, frame_step=17, min_frames=5,
           max_frames=362, default_frames=124, guidance=False, audio=True)

VIDEO_SPECS: tuple[VideoSpec, ...] = (
    VideoSpec("wan-flf2v", "Wan first/last frame",
              "Wan first-and-last-frame-to-video in LocalAI: a clip between two images.",
              match=r"wan.*flf2v", first_frame=True, first_frame_required=True, last_frame=True, **_WAN),
    VideoSpec("wan-i2v", "Wan image-to-video", "Wan image-to-video in LocalAI: animates an image.",
              match=r"wan.*i2v", first_frame=True, first_frame_required=True, **_WAN),
    VideoSpec("wan", "Wan text-to-video", "Wan text-to-video in LocalAI.", match=r"wan", **_WAN),
    VideoSpec("ltx", "LTX-2",
              "LTX-2 in LocalAI: text-to-video and first/last frame, with a generated soundtrack.",
              match=r"ltx", **_LTX),
    VideoSpec("minimax-h3-ref2va", "MiniMax H3 REF2VA",
              "MiniMax H3 in LocalAI, reference checkpoint: ordered reference images, with stereo "
              "audio generated in the same pass.",
              match=r"h3.*ref2va", max_references=9, **_H3),
    VideoSpec("minimax-h3", "MiniMax H3",
              "MiniMax H3 in LocalAI: text-to-video and first/last frame, with stereo audio generated "
              "in the same pass.",
              match=r"minimax[._-]?h3|\bh3\b", first_frame=True, last_frame=True, **_H3),
    VideoSpec("video", "Video model",
              "Any video model LocalAI serves: prompt, size, length, steps, guidance and first/last frame.",
              first_frame=True, last_frame=True),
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
    """The profile a LocalAI model id belongs to, or None."""
    for spec in SPECS.values():
        if spec.match and re.search(spec.match, model_id, re.IGNORECASE):
            return spec.key
    return None


def build_profile(key: str) -> Profile:
    spec = SPECS[key]
    return Profile(spec, build_image_job(spec) if isinstance(spec, ImageSpec) else build_video_job(spec))


def from_env(env: Mapping[str, str] = os.environ) -> tuple[Profile, str]:
    """``(profile, LocalAI model id)`` from ``LOCALAI_MODEL`` / ``LOCALAI_PROFILE``."""
    known = ", ".join(SPECS)
    model_id = (env.get("LOCALAI_MODEL") or "").strip()
    if not model_id:
        raise ProfileError(
            "LOCALAI_MODEL is not set: name the LocalAI model this worker serves, by its id in "
            "GET /v1/models (for example flux.2-klein-4b)")
    key = (env.get("LOCALAI_PROFILE") or "").strip() or profile_key(model_id)
    if key is None:
        raise ProfileError(
            f"cannot tell what kind of model {model_id!r} is; set LOCALAI_PROFILE to `image` or `video`, "
            f"or to one of: {known}")
    if key not in SPECS:
        raise ProfileError(f"LOCALAI_PROFILE={key!r} is not one of: {known}")
    return build_profile(key), model_id
