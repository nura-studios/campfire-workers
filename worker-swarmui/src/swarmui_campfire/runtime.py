"""The worker class, built for one profile.

``build_worker`` is a factory because the job model, the output kind and the
catalog binding are all part of the class declaration Campfire reads, and they
differ per profile. ``worker.py`` calls it once with the profile the environment
selects. (No ``from __future__ import annotations`` here: the decorators read
the job class off the method's real annotation.)
"""
import base64
import io
import logging
import os
import random
from typing import Any, ClassVar, Optional

from nura_campfire import (
    CampfireWorker,
    ImageOutput,
    OutputKind,
    VideoOutput,
    campfire_function,
    campfire_worker,
)
from PIL import Image

from .client import DEFAULT_URL, Output, SwarmUI, SwarmUIError
from .profiles import MAX_SEED, SPECS, Profile, is_video_class, serves

log = logging.getLogger("swarmui_campfire")

SEED_HEADER = "X-SwarmUI-Seed"
_MEDIA_KEYS = {"initimage", "videoendimage", "promptimages"}
# Backend states in which no job can run.
_DOWN = {"errored", "empty", "all_disabled", "disabled"}


def image_url(data: bytes) -> str:
    """A data URL SwarmUI decodes: PNG and JPEG as they are, anything else as PNG."""
    mime = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg" if data.startswith(b"\xff\xd8") else ""
    if not mime:
        out = io.BytesIO()
        Image.open(io.BytesIO(data)).save(out, format="PNG")
        data, mime = out.getvalue(), "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _key(name: str) -> str:
    """A model name the way SwarmUI compares them: no case, no spaces, no .safetensors."""
    name = name.replace("\\", "/").replace(" ", "").lower()
    return name[:-len(".safetensors")] if name.endswith(".safetensors") else name


def _find(models: list[dict[str, Any]], name: str) -> Optional[dict[str, Any]]:
    return next((m for m in models if _key(str(m.get("name") or "")) == _key(name)), None)


class SwarmUIBase(CampfireWorker):
    profile: ClassVar[Profile]
    model_id: ClassVar[str]
    _client: Optional[SwarmUI] = None
    _base_model: Optional[str] = None
    _swap_model: Optional[str] = None

    def warm_up(self, device: str) -> None:
        # SwarmUI owns the GPU; the device Campfire picks is irrelevant.
        self._client = SwarmUI(
            os.environ.get("SWARMUI_URL") or DEFAULT_URL,
            authorization=os.environ.get("SWARMUI_AUTHORIZATION") or None,
            stall_timeout=float(os.environ.get("SWARMUI_STALL_TIMEOUT") or 1800),
        )
        profile, kind = self.profile, self.profile.kind
        models = self._client.models()
        entry = _find(models, self.model_id)
        if entry is None:
            have = [str(m.get("name")) for m in models if is_video_class(m.get("architecture")) == (kind == "video")]
            raise RuntimeError(
                f"SwarmUI at {self._client.base_url} does not list {self.model_id!r} (SWARMUI_MODEL). "
                f"Its {kind} models: {', '.join(have[:30]) or 'none'}. Use the name its Models tab shows, "
                f"folder included.")
        architecture = entry.get("architecture")
        if not serves(profile.spec, architecture):
            fits = [s.key for s in SPECS.values() if s.classes and serves(s, architecture)]
            raise RuntimeError(
                f"{self.model_id} has architecture {architecture!r} in SwarmUI, which the {profile.key} profile "
                f"does not serve; set SWARMUI_PROFILE to "
                f"{' or '.join(fits) or ('video' if is_video_class(architecture) else 'image')}")
        if not architecture:
            log.warning("SwarmUI has not detected an architecture for %s; set it in the model's metadata "
                        "there if jobs fail", self.model_id)

        self._swap_model = self._named(models, "SWARMUI_SWAP_MODEL")
        if profile.needs_base_model:
            # SwarmUI wants an image model on every request, even one it will not run.
            self._base_model = self._named(models, "SWARMUI_BASE_MODEL") or next(
                (str(m["name"]) for m in models if m.get("architecture")
                 and not is_video_class(m["architecture"]) and m.get("is_supported_model_format", True)), None)
            if self._base_model is None and not profile.spec.text:
                raise RuntimeError(
                    f"SwarmUI needs an image model alongside an image-to-video model, and it has none. "
                    f"Download any image model in SwarmUI, or name one in SWARMUI_BASE_MODEL")

        status = (self._client.status().get("backend_status") or {})
        if status.get("status") in _DOWN:
            raise RuntimeError(f"SwarmUI has no working backend ({status.get('status')}): "
                               f"{status.get('message') or 'see its Server tab'}")
        if os.environ.get("SWARMUI_PRELOAD") == "1":
            log.info("loading %s", self.model_id)
            self._client.load(str(entry["name"]))
        log.info("ready: %s as %s (%s) at %s", self.model_id, profile.key, kind, self._client.base_url)

    @staticmethod
    def _named(models: list[dict[str, Any]], variable: str) -> Optional[str]:
        name = (os.environ.get(variable) or "").strip()
        if not name:
            return None
        if _find(models, name) is None:
            raise RuntimeError(f"SwarmUI does not list {name!r} ({variable})")
        return name

    # -- one job ------------------------------------------------------------

    def _generate(self, body: dict[str, Any]) -> list[Output]:
        if self._client is None:
            raise RuntimeError("warm_up() has not run")
        fraction = 0.0

        def on_progress(overall: float, stage: str) -> None:
            nonlocal fraction
            fraction = max(fraction, 0.05 + 0.9 * min(max(overall, 0.0), 1.0)) if overall > 0 else fraction
            self._progress.report(fraction, stage)

        shown = {k: v if k not in _MEDIA_KEYS else "<media>" for k, v in body.items() if k != "prompt"}
        log.info("generate %s", shown)
        self._progress.report(0.0, "waiting for SwarmUI")
        outputs = self._client.generate(body, on_progress, self._job.cancelled)
        self._progress.report(1.0, "done")
        return outputs

    def _images(self, urls: list) -> list[str]:
        return [image_url(blob) for blob in self._storage.download_blobs(urls)] if urls else []

    def _body(self, job) -> tuple[dict[str, Any], int]:
        seed = job.seed if job.seed is not None else random.randrange(MAX_SEED + 1)
        return job.to_body(seed, self.model_id, self._base_model, self._swap_model), seed

    def _run_image(self, job) -> ImageOutput:
        body, seed = self._body(job)
        references = self._images(list(getattr(job, "references", [])))
        if references:
            body["promptimages"] = references
        outputs = self._generate(body)
        image = next((o for o in outputs if o.mime.startswith("image/")), None)
        if image is None:
            raise SwarmUIError(f"SwarmUI returned {outputs[0].mime}, not an image; is this an image model?")
        return ImageOutput.encoded(image.data, image.mime, headers={SEED_HEADER: str(seed)})

    def _run_video(self, job) -> VideoOutput:
        first, last = getattr(job, "first_frame", None), getattr(job, "last_frame", None)
        if first is not None and self._base_model is None:
            raise SwarmUIError("a first frame needs an image model in SwarmUI as well: download any, "
                               "or name one in SWARMUI_BASE_MODEL")
        body, seed = self._body(job)
        references = list(getattr(job, "reference_images", []))
        images = self._images([*(i for i in (first, last) if i is not None), *references])
        if first is not None:
            body["initimage"] = images.pop(0)
        if last is not None:
            body["videoendimage"] = images.pop(0)
        if references:
            body["promptimages"] = images
        outputs = self._generate(body)
        video = next((o for o in reversed(outputs) if o.mime.startswith("video/")), None)
        if video is None:
            raise SwarmUIError(f"SwarmUI returned {outputs[-1].mime}, not a video; is this a video model?")
        return VideoOutput(video.data, video.mime, headers={SEED_HEADER: str(seed)})


def build_worker(profile: Profile, model_id: str):
    """The ``@campfire_worker`` class serving ``model_id`` with ``profile``'s request model."""
    job_cls = profile.job
    meta = job_cls.__model_meta__
    description = meta.display.description or meta.display.name

    if profile.kind == "image":
        class SwarmUIWorker(SwarmUIBase, CampfireWorker[job_cls, OutputKind.IMAGE]):
            def execute(self, job: job_cls) -> ImageOutput:
                return self._run_image(job)

            @campfire_function(model=profile.catalog_id, name=meta.display.name, description=description)
            def generate(self, job: job_cls) -> ImageOutput:
                return self._run_image(job)

        timeout = 30 * 60
    else:
        class SwarmUIWorker(SwarmUIBase, CampfireWorker[job_cls, OutputKind.VIDEO]):
            def execute(self, job: job_cls) -> VideoOutput:
                return self._run_video(job)

            @campfire_function(model=profile.catalog_id, name=meta.display.name, description=description)
            def generate(self, job: job_cls) -> VideoOutput:
                return self._run_video(job)

        timeout = 4 * 3600

    SwarmUIWorker.profile = profile
    SwarmUIWorker.model_id = model_id
    SwarmUIWorker.__qualname__ = "SwarmUIWorker"
    return campfire_worker(
        name="swarmui",
        synchronous=False,
        max_batch_size=1,
        max_concurrent_jobs_per_replica=1,   # one generation at a time on one GPU
        execution_timeout_sec=timeout,
        # Which SwarmUI model: tells apart two deployments of one profile.
        variant_template="${SWARMUI_MODEL:-}",
    )(SwarmUIWorker)
