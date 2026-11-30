"""One request model per kind of model SwarmUI serves, and how to pick one.

SwarmUI takes every model through one generation call, as a flat set of
parameters. Its defaults are generic (20 steps, CFG 7, 512x512), so what a
family of models needs has to be sent: FLUX runs at CFG 1 and ignores a
negative prompt, a distilled FLUX.2 klein takes 8 steps, the edit models read
reference images, Wan makes frame counts of 4k+1. So each family is a
*profile*: a spec of what it takes and its defaults, from which its request
model is built with exactly those fields, under its own catalog id. Two
generic profiles, ``image`` and ``video``, serve any model no family matches.

``SWARMUI_MODEL`` names the SwarmUI model (its ``name`` in ``ListModels``: the
file's path under the models folder). The profile is read off that name (each
spec's ``match``); ``SWARMUI_PROFILE`` names it outright for a file the
patterns do not recognise. When the worker starts it checks the choice
against the architecture SwarmUI detected for the file (each spec's
``classes``).

Videos go one of two ways in SwarmUI. Text-to-video: the video model is the
request's ``model``. Image-to-video: the video model is ``videomodel``, the
first frame is the init image, and ``model`` must still name some image model
(``SWARMUI_BASE_MODEL``), which is not run.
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

MAX_SEED = 2 ** 31 - 1          # the range SwarmUI draws its own random seeds from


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
                 description="Omit for a random seed; the one used is in the X-SwarmUI-Seed header.",
                 json_schema_extra={"x-ui": {"widget": "seed", "randomizable": True}})


def _side(default: int, lo: int, hi: int, step: int, what: str):
    return Field(default=default, ge=lo, le=hi, multiple_of=step,
                 description=f"Output {what}, a multiple of {step}.",
                 json_schema_extra={"x-ui": {"widget": "number", "step": step}})


def _steps(default: Optional[int]):
    return Field(default=default, ge=1, le=100,
                 description="Denoising steps." + ("" if default is not None else " Omit for SwarmUI's default."),
                 json_schema_extra=_advanced(widget="slider", step=1))


def _cfg(default: Optional[float]):
    return Field(default=default, ge=1, le=20,
                 description="Classifier-free guidance scale."
                             + ("" if default is not None else " Omit for SwarmUI's default."),
                 json_schema_extra=_advanced(widget="slider", step=0.5))


def _image_list(limit: int, description: str):
    return Field(default_factory=list, max_length=limit, description=description,
                 json_schema_extra={**image_asset("reference"), "x-ui": {"widget": "list", "type": "image"}})


def _class_name(key: str) -> str:
    return f"{key.title().replace('-', '').replace('.', '')}Job"


def _put(body: dict[str, Any], **values: Any) -> None:
    body.update({k: v for k, v in values.items() if v is not None})


# ---------------------------------------------------------------- images


@dataclass(frozen=True)
class ImageSpec:
    key: str
    name: str
    description: str
    match: str = ""                             # regex on the model's file name; "" = only by SWARMUI_PROFILE
    classes: str = ""                           # regex on SwarmUI's architecture id; "" = unchecked
    steps: Optional[int] = None                 # None = SwarmUI's default
    cfg: Optional[float] = None
    guidance: bool = False                      # runs real guidance: offers cfg_scale and a negative prompt
    max_references: int = 0                     # images an edit model draws from
    size: int = 1024
    max_side: int = 2048

    kind: ClassVar[str] = "image"


class ImageJob(CatalogJob):
    """What every image request shares; ``build_image_job`` adds a spec's fields."""

    SPEC: ClassVar[ImageSpec]

    def to_body(self, seed: int, model: str, base_model: Optional[str] = None,
                swap_model: Optional[str] = None) -> dict[str, Any]:
        """The SwarmUI request, minus the session and the reference images."""
        spec = self.SPEC
        body: dict[str, Any] = {"model": model, "prompt": getattr(self, "prompt"), "seed": seed,
                                "width": getattr(self, "width"), "height": getattr(self, "height")}
        _put(body, steps=getattr(self, "steps"), cfgscale=getattr(self, "cfg_scale", spec.cfg),
             negativeprompt=(getattr(self, "negative_prompt", "") or "").strip() or None)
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
    if spec.guidance:
        f["cfg_scale"] = (Optional[float], _cfg(spec.cfg))
        f["negative_prompt"] = (str, _negative())
    if spec.max_references:
        f["references"] = (list[Media], _image_list(
            spec.max_references,
            f"Up to {spec.max_references} images to edit or draw from. Empty for text-to-image."))
    f["seed"] = (Optional[int], _seed())

    job = create_model(_class_name(spec.key), __base__=ImageJob, **f)
    job.SPEC = spec
    job.__model__ = f"swarmui/{spec.key}"
    job.__model_meta__ = ModelMeta(
        type="image",
        display=Display(name=f"{spec.name} (SwarmUI)", description=spec.description),
        capabilities={
            "requires_prompt": True,
            "min_reference_images": 0,
            "max_reference_images": spec.max_references,
        },
    )
    return job


IMAGE_SPECS: tuple[ImageSpec, ...] = (
    ImageSpec("flux-kontext", "FLUX.1 Kontext",
              "FLUX.1 Kontext in SwarmUI: instruction edits of reference images, and text-to-image.",
              match=r"kontext", classes=r"flux\.1-dev/kontext", steps=20, cfg=1, max_references=4),
    ImageSpec("flux2-klein", "FLUX.2 klein",
              "Distilled FLUX.2 klein in SwarmUI: fast text-to-image and multi-reference editing.",
              match=r"flux[._-]?2.*klein", classes=r"flux\.2-klein", steps=8, cfg=1, max_references=6),
    ImageSpec("flux2", "FLUX.2 dev", "FLUX.2 dev in SwarmUI: text-to-image and multi-reference editing.",
              match=r"flux[._-]?2", classes=r"flux\.2-dev", steps=20, cfg=1, max_references=6),
    ImageSpec("flux-schnell", "FLUX.1 schnell", "FLUX.1 schnell in SwarmUI: 4-step text-to-image.",
              match=r"schnell", classes=r"flux\.1-schnell", steps=4, cfg=1),
    ImageSpec("flux", "FLUX.1 dev", "FLUX.1 dev (or a fine-tune of it) in SwarmUI: text-to-image.",
              match=r"flux", classes=r"flux\.1-dev$", steps=20, cfg=1),
    ImageSpec("qwen-image-edit", "Qwen-Image-Edit",
              "Qwen-Image-Edit in SwarmUI: instruction edits of up to three reference images "
              "(\"Picture 1\", \"Picture 2\" in the prompt).",
              match=r"qwen.*edit", classes=r"qwen-image-edit", steps=20, cfg=1, max_references=3),
    ImageSpec("qwen-image-2", "Qwen-Image 2.1",
              "Qwen-Image 2.1 in SwarmUI: text-to-image and editing with up to ten reference images.",
              match=r"qwen[._-]?image[._-]?2", classes=r"qwen-image-2", steps=20, cfg=1, max_references=10),
    ImageSpec("qwen-image", "Qwen-Image", "Qwen-Image in SwarmUI: text-to-image, strong at rendering text.",
              match=r"qwen[._-]?image", classes=r"qwen-image$", steps=20, cfg=4, guidance=True, size=1328),
    # Turbo and base share one architecture id in SwarmUI: the file name tells them apart.
    ImageSpec("z-image-turbo", "Z-Image Turbo", "Z-Image Turbo in SwarmUI: fast text-to-image.",
              match=r"z[._-]?image.*turbo", classes=r"z-image", steps=8, cfg=1),
    ImageSpec("z-image", "Z-Image", "Z-Image in SwarmUI: text-to-image.",
              match=r"z[._-]?image", classes=r"z-image", steps=20, cfg=4, guidance=True),
    ImageSpec("sd3", "Stable Diffusion 3", "Stable Diffusion 3 / 3.5 in SwarmUI: text-to-image.",
              match=r"sd[._-]?3|stable[._-]?diffusion[._-]?v?3", classes=r"stable-diffusion-v3",
              steps=28, cfg=4.5, guidance=True),
    ImageSpec("sdxl", "Stable Diffusion XL", "Stable Diffusion XL (or a fine-tune of it) in SwarmUI: text-to-image.",
              match=r"sd[._-]?xl|stable[._-]?diffusion[._-]?xl", classes=r"stable-diffusion-xl-v1-base",
              steps=20, cfg=7, guidance=True),
    ImageSpec("chroma", "Chroma", "Chroma in SwarmUI: text-to-image.",
              match=r"chroma", classes=r"chroma", steps=26, cfg=3.5, guidance=True),
    ImageSpec("image", "Image model",
              "Any image model SwarmUI serves: prompt, negative prompt, size, steps, guidance and seed.",
              guidance=True),
)


# ---------------------------------------------------------------- videos

# Architecture ids of the video families: never the image model of a request.
VIDEO_CLASSES = (r"wan-|hunyuan-video|lightricks-ltx|genmo-mochi|stable-video-diffusion|minimax-h3|"
                 r"kandinsky5-video|nvidia-cosmos")


@dataclass(frozen=True)
class VideoSpec:
    key: str
    name: str
    description: str
    match: str = ""
    classes: str = ""
    width: int = 832
    height: int = 480
    max_side: int = 1920
    fps: Optional[int] = None                   # None = SwarmUI's; then lengths are frames only
    frame_step: int = 1                         # frame counts are frame_step * k + min_frames
    min_frames: int = 1
    max_frames: int = 512
    default_frames: Optional[int] = None        # None = SwarmUI's default for the model
    steps: Optional[int] = None
    cfg: Optional[float] = None
    guidance: bool = True                       # offers cfg_scale and a negative prompt
    text: bool = True                           # runs from a prompt alone
    first_frame: bool = False                   # runs as SwarmUI's image-to-video stage
    last_frame: bool = False
    max_references: int = 0                     # MiniMax-H3 REF2VA: reference images
    audio: bool = False                         # the clip comes with a soundtrack

    kind: ClassVar[str] = "video"


class VideoJob(CatalogJob):
    """What every video request shares; ``build_video_job`` adds a spec's fields."""

    SPEC: ClassVar[VideoSpec]

    def num_frames(self) -> Optional[int]:
        """The requested length, rounded up to a frame count the model decodes."""
        spec = self.SPEC
        frames = getattr(self, "frames")
        seconds = getattr(self, "seconds", None)
        if seconds is not None:
            frames = round(seconds * spec.fps)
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
        first = getattr(self, "first_frame", None)
        if spec.first_frame and not spec.text and first is None:
            raise ValueError("this model animates an image: first_frame is required")
        if getattr(self, "last_frame", None) is not None and first is None:
            raise ValueError("last_frame needs a first_frame")
        if getattr(self, "reference_images", None) and first is not None:
            raise ValueError("reference_images cannot be combined with first_frame")
        return self

    def to_body(self, seed: int, model: str, base_model: Optional[str] = None,
                swap_model: Optional[str] = None) -> dict[str, Any]:
        """The SwarmUI request, minus the session and the media inputs."""
        spec = self.SPEC
        body: dict[str, Any] = {"prompt": getattr(self, "prompt"), "seed": seed, "videoformat": "h264-mp4",
                                "width": getattr(self, "width"), "height": getattr(self, "height")}
        steps = getattr(self, "steps")
        cfg = getattr(self, "cfg_scale", spec.cfg)
        _put(body, videofps=getattr(self, "fps", spec.fps),
             negativeprompt=(getattr(self, "negative_prompt", "") or "").strip() or None)
        if getattr(self, "first_frame", None) is None:
            body["model"] = model
            _put(body, textvideoframes=self.num_frames(), steps=steps, cfgscale=cfg)
            if swap_model:                      # Wan 2.2 14B: the low-noise half takes over midway
                body.update(refinermodel=swap_model, refinermethod="StepSwap", refinercontrolpercentage=0.5)
        else:
            # The image stage is skipped at creativity 0, and the video is made at the request's size.
            body.update(model=base_model, initimagecreativity=0, videomodel=model, videoresolution="Image")
            _put(body, videoframes=self.num_frames(), videosteps=steps, videocfg=cfg, videoswapmodel=swap_model)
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
        "width": (int, _side(spec.width, 256, spec.max_side, 32, "width")),
        "height": (int, _side(spec.height, 256, spec.max_side, 32, "height")),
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
                                         description="Frames per second. Omit for SwarmUI's default, 24.",
                                         json_schema_extra=_advanced()))
    f["steps"] = (Optional[int], _steps(spec.steps))
    if spec.guidance:
        f["cfg_scale"] = (Optional[float], _cfg(spec.cfg))
        f["negative_prompt"] = (str, _negative())
    if spec.first_frame:
        f["first_frame"] = (Optional[Media], Field(
            default=None,
            description="First-frame conditioning image." if spec.text else "The image to animate.",
            json_schema_extra={**image_asset("first_frame")}))
    if spec.last_frame:
        f["last_frame"] = (Optional[Media], Field(
            default=None, description="Last-frame conditioning image. Needs a first_frame.",
            json_schema_extra={**image_asset("last_frame")}))
    if spec.max_references:
        f["reference_images"] = (list[Media], _image_list(
            spec.max_references, "Ordered reference images, <Picture 1>, <Picture 2> ... in the prompt."))
    f["seed"] = (Optional[int], _seed())

    job = create_model(_class_name(spec.key), __base__=VideoJob, **f)
    job.SPEC = spec
    job.__model__ = f"swarmui/{spec.key}"
    job.__model_meta__ = ModelMeta(
        type="video",
        display=Display(name=f"{spec.name} (SwarmUI)", description=spec.description),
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


# Wan is trained at 16 fps; SwarmUI would otherwise write the file at 24.
_WAN = dict(width=832, height=480, max_side=1280, fps=16, frame_step=4, min_frames=1, max_frames=161,
            default_frames=81, steps=20)
_HUNYUAN = dict(fps=24, frame_step=4, min_frames=1, steps=20)
_LTX = dict(width=768, height=512, fps=24, frame_step=8, min_frames=1, max_frames=257, default_frames=97,
            steps=20, first_frame=True, last_frame=True)
_H3 = dict(width=960, height=544, max_side=1536, fps=24, frame_step=17, min_frames=5, max_frames=362,
           default_frames=124, steps=20, cfg=1, guidance=False, audio=True)

VIDEO_SPECS: tuple[VideoSpec, ...] = (
    VideoSpec("wan-flf2v", "Wan first/last frame",
              "Wan first-and-last-frame-to-video in SwarmUI: a clip between two images.",
              match=r"wan.*flf2v", classes=r"wan-2_1-flf2v", cfg=4, text=False, first_frame=True,
              last_frame=True, **_WAN),
    VideoSpec("wan-i2v", "Wan image-to-video", "Wan image-to-video in SwarmUI: animates an image.",
              match=r"wan.*(?<!t)(i2v|image2video)", classes=r"wan-2_[12]-image2video", cfg=4, text=False,
              first_frame=True, **_WAN),
    VideoSpec("wan-ti2v", "Wan 2.2 5B", "Wan 2.2 5B in SwarmUI: text-to-video and image-to-video.",
              match=r"wan.*ti2v", classes=r"wan-2_2-ti2v", cfg=3.5, first_frame=True,
              **{**_WAN, "width": 1280, "height": 704, "fps": 24, "default_frames": 49}),
    VideoSpec("wan", "Wan text-to-video", "Wan text-to-video in SwarmUI.",
              match=r"wan", classes=r"wan-2_1-text2video", cfg=6, **_WAN),
    VideoSpec("hunyuan-video-15", "HunyuanVideo 1.5",
              "HunyuanVideo 1.5 in SwarmUI: text-to-video and image-to-video.",
              match=r"hunyuan.*1[._]5", classes=r"hunyuan-video-1_5", width=1280, height=720, cfg=6,
              max_frames=241, default_frames=73, first_frame=True, **_HUNYUAN),
    VideoSpec("hunyuan-video", "HunyuanVideo", "HunyuanVideo in SwarmUI: text-to-video.",
              match=r"hunyuan(?!.*i2v)", classes=r"hunyuan-video(-skyreels)?$", width=960, height=544, cfg=1,
              guidance=False, max_frames=129, default_frames=73, **_HUNYUAN),
    VideoSpec("ltx2", "LTX-2",
              "LTX-2 in SwarmUI: text-to-video and first/last frame, with a generated soundtrack.",
              match=r"ltx[._-]?v?[._-]?2(?!b)", classes=r"lightricks-ltx-video-2", cfg=4, audio=True, **_LTX),
    VideoSpec("ltx", "LTX-Video", "LTX-Video in SwarmUI: text-to-video and first/last frame.",
              match=r"ltx", classes=r"lightricks-ltx-video$", cfg=3, **_LTX),
    VideoSpec("minimax-h3-ref2va", "MiniMax H3 REF2VA",
              "MiniMax H3 in SwarmUI, reference checkpoint: ordered reference images, with stereo "
              "audio generated in the same pass.",
              match=r"h3.*ref2va", classes=r"minimax-h3", max_references=9, **_H3),
    VideoSpec("minimax-h3", "MiniMax H3",
              "MiniMax H3 in SwarmUI: text-to-video and first/last frame, with stereo audio generated "
              "in the same pass.",
              match=r"minimax[._-]?h3|\bh3\b", classes=r"minimax-h3", first_frame=True, last_frame=True, **_H3),
    VideoSpec("video", "Video model",
              "Any text-to-video model SwarmUI serves: prompt, size, length, steps and guidance.",
              classes=VIDEO_CLASSES),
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
    def catalog_id(self) -> str:
        return self.job.__model__

    @property
    def needs_base_model(self) -> bool:
        return isinstance(self.spec, VideoSpec) and self.spec.first_frame


class ProfileError(RuntimeError):
    pass


def is_video_class(architecture: Optional[str]) -> bool:
    return bool(architecture) and re.match(VIDEO_CLASSES, architecture, re.IGNORECASE) is not None


def serves(spec: Spec, architecture: Optional[str]) -> bool:
    """Whether ``spec`` is right for a model SwarmUI gives this architecture id. Unknown is fine."""
    if not architecture:
        return True
    if not spec.classes:                        # the generic image profile: anything but a video model
        return not is_video_class(architecture)
    return re.match(spec.classes, architecture, re.IGNORECASE) is not None


def profile_key(model: str) -> Optional[str]:
    """The profile a SwarmUI model name belongs to, or None. Only the file name counts, not its folder."""
    name = model.replace("\\", "/").rsplit("/", 1)[-1]
    for spec in SPECS.values():
        if spec.match and re.search(spec.match, name, re.IGNORECASE):
            return spec.key
    return None


def build_profile(key: str) -> Profile:
    spec = SPECS[key]
    return Profile(spec, build_image_job(spec) if isinstance(spec, ImageSpec) else build_video_job(spec))


def from_env(env: Mapping[str, str] = os.environ) -> tuple[Profile, str]:
    """``(profile, SwarmUI model name)`` from ``SWARMUI_MODEL`` / ``SWARMUI_PROFILE``."""
    known = ", ".join(SPECS)
    model = (env.get("SWARMUI_MODEL") or "").strip()
    if not model:
        raise ProfileError(
            "SWARMUI_MODEL is not set: name the SwarmUI model this worker serves, as SwarmUI's Models "
            "tab lists it (for example Flux/flux1-dev.safetensors)")
    key = (env.get("SWARMUI_PROFILE") or "").strip() or profile_key(model)
    if key is None:
        raise ProfileError(
            f"cannot tell what kind of model {model!r} is; set SWARMUI_PROFILE to `image` or `video`, "
            f"or to one of: {known}")
    if key not in SPECS:
        raise ProfileError(f"SWARMUI_PROFILE={key!r} is not one of: {known}")
    return build_profile(key), model
