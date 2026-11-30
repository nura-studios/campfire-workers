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

from .client import DEFAULT_URL, LocalAI
from .profiles import MAX_SEED, Profile

log = logging.getLogger("localai_campfire")

SEED_HEADER = "X-LocalAI-Seed"
_MEDIA_KEYS = {"ref_images", "start_image", "end_image"}


def image_b64(data: bytes) -> str:
    """Bare base64 of an image LocalAI decodes: PNG and JPEG as they are, anything else as PNG."""
    if not (data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8")):
        out = io.BytesIO()
        Image.open(io.BytesIO(data)).save(out, format="PNG")
        data = out.getvalue()
    return base64.b64encode(data).decode("ascii")


class LocalAIBase(CampfireWorker):
    profile: ClassVar[Profile]
    model_id: ClassVar[str]
    _client: Optional[LocalAI] = None

    def warm_up(self, device: str) -> None:
        # LocalAI owns the GPU; the device Campfire picks is irrelevant.
        self._client = LocalAI(
            os.environ.get("LOCALAI_URL") or DEFAULT_URL,
            api_key=os.environ.get("LOCALAI_API_KEY") or None,
            timeout=float(os.environ.get("LOCALAI_TIMEOUT") or 7200),
        )
        kind = self.profile.kind
        models = self._client.models()
        entry = next((m for m in models if m.get("id") == self.model_id), None)
        if entry is None:
            have = [m.get("id") for m in models if kind in (m.get("capabilities") or [])]
            raise RuntimeError(
                f"LocalAI at {self._client.base_url} does not list {self.model_id!r} (LOCALAI_MODEL). "
                f"Its {kind} models: {', '.join(map(str, have)) or 'none'}. Install one with "
                f"`local-ai models install <name>`; ids are case-sensitive.")
        capabilities = entry.get("capabilities")
        if capabilities is not None and kind not in capabilities:
            raise RuntimeError(
                f"{self.model_id} is not a {kind} model to LocalAI (capabilities: {capabilities}); "
                f"this worker serves it as {self.profile.key}. Set LOCALAI_PROFILE, or add "
                f"`known_usecases: [{kind}]` to the model's YAML if LocalAI has it wrong")
        if os.environ.get("LOCALAI_PRELOAD") == "1":
            log.info("loading %s", self.model_id)
            self._client.load(self.model_id)
        log.info("ready: %s as %s (%s) at %s", self.model_id, self.profile.key, kind, self._client.base_url)

    # -- one job ------------------------------------------------------------

    def _generate(self, body: dict[str, Any]) -> bytes:
        if self._client is None:
            raise RuntimeError("warm_up() has not run")
        reported = -1

        def on_wait(seconds: float) -> None:
            # LocalAI reports no steps: all there is to show is that the job is alive.
            nonlocal reported
            if int(seconds) // 5 > reported:
                reported = int(seconds) // 5
                self._progress.report(0.05, f"generating ({int(seconds)} s)")

        shown = {k: v if k not in _MEDIA_KEYS else "<media>" for k, v in body.items() if k != "prompt"}
        log.info("%s %s", self.profile.endpoint, shown)
        self._progress.report(0.0, "waiting for LocalAI")
        data = self._client.generate(self.profile.endpoint, {"model": self.model_id, **body},
                                     self._job.cancelled, on_wait)
        self._progress.report(1.0, "done")
        return data

    def _images(self, urls: list) -> list[str]:
        return [image_b64(blob) for blob in self._storage.download_blobs(urls)] if urls else []

    def _run_image(self, job) -> ImageOutput:
        seed = job.seed if job.seed is not None else random.randrange(MAX_SEED + 1)
        body = job.to_body(seed)
        references = self._images(list(getattr(job, "references", [])))
        if references:
            body["ref_images"] = references
        return ImageOutput.encoded(self._generate(body), "image/png", headers={SEED_HEADER: str(seed)})

    def _run_video(self, job) -> VideoOutput:
        seed = job.seed if job.seed is not None else random.randrange(MAX_SEED + 1)
        body = job.to_body(seed)
        frames = {"start_image": getattr(job, "first_frame", None), "end_image": getattr(job, "last_frame", None)}
        frames = {k: v for k, v in frames.items() if v is not None}
        references = list(getattr(job, "reference_images", []))
        images = self._images([*frames.values(), *references])
        for key in frames:
            body[key] = images.pop(0)
        if references:
            body["ref_images"] = images
        return VideoOutput(self._generate(body), headers={SEED_HEADER: str(seed)})


def build_worker(profile: Profile, model_id: str):
    """The ``@campfire_worker`` class serving ``model_id`` with ``profile``'s request model."""
    job_cls = profile.job
    meta = job_cls.__model_meta__
    description = meta.display.description or meta.display.name

    if profile.kind == "image":
        class LocalAIWorker(LocalAIBase, CampfireWorker[job_cls, OutputKind.IMAGE]):
            def execute(self, job: job_cls) -> ImageOutput:
                return self._run_image(job)

            @campfire_function(model=profile.catalog_id, name=meta.display.name, description=description)
            def generate(self, job: job_cls) -> ImageOutput:
                return self._run_image(job)

        timeout = 60 * 60
    else:
        class LocalAIWorker(LocalAIBase, CampfireWorker[job_cls, OutputKind.VIDEO]):
            def execute(self, job: job_cls) -> VideoOutput:
                return self._run_video(job)

            @campfire_function(model=profile.catalog_id, name=meta.display.name, description=description)
            def generate(self, job: job_cls) -> VideoOutput:
                return self._run_video(job)

        timeout = 4 * 3600

    LocalAIWorker.profile = profile
    LocalAIWorker.model_id = model_id
    LocalAIWorker.__qualname__ = "LocalAIWorker"
    return campfire_worker(
        name="localai",
        synchronous=False,
        max_batch_size=1,
        max_concurrent_jobs_per_replica=1,   # one generation at a time on one GPU
        execution_timeout_sec=timeout,
        # Which LocalAI model: tells apart two deployments of one profile.
        variant_template="${LOCALAI_MODEL:-}",
    )(LocalAIWorker)
