"""The worker class, built for one profile.

``build_worker`` is a factory because the job model, the output kind and the
catalog binding are all part of the class declaration Campfire reads, and they
differ per profile. ``worker.py`` calls it once with the profile the environment
selects. (No ``from __future__ import annotations`` here: the decorators read
the job class off the method's real annotation.)
"""
import base64
import logging
import os
import random
import shutil
from typing import Any, ClassVar, Optional

from nura_campfire import (
    CampfireWorker,
    ImageOutput,
    OutputKind,
    VideoOutput,
    campfire_function,
    campfire_worker,
)

from .client import DEFAULT_URL, Cancelled, MlxServe, MlxServeError
from .media import MediaError, encode_mp4, image_b64, video_reference, wav_b64
from .profiles import Profile

log = logging.getLogger("mlx_serve_campfire")

SEED_HEADER = "X-MLX-Serve-Seed"
# The request budget MLX-Serve's own UI keeps to; reference clips are what reach it.
MAX_REQUEST_BYTES = 60 * 1024 * 1024


def _media_bytes(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_media_bytes(v) for v in value.values())
    if isinstance(value, list):
        return sum(_media_bytes(v) for v in value)
    return 0


class MlxServeBase(CampfireWorker):
    profile: ClassVar[Profile]
    model_id: ClassVar[str]
    _client: Optional[MlxServe] = None

    def warm_up(self, device: str) -> None:
        # MLX-Serve owns the GPU; the device Campfire picks is irrelevant.
        self._client = MlxServe(
            os.environ.get("MLX_SERVE_URL") or DEFAULT_URL,
            api_key=os.environ.get("MLX_SERVE_API_KEY") or None,
            stall_timeout=float(os.environ.get("MLX_SERVE_STALL_TIMEOUT") or 1800),
        )
        kind = self.profile.kind
        if kind == "video" and shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not on PATH; it encodes MLX-Serve's raw frames to MP4")
        models = self._client.models()
        entry = next((m for m in models if m.get("id") == self.model_id), None)
        if entry is None:
            have = [m.get("id") for m in models if kind in (m.get("capabilities") or [])]
            raise RuntimeError(
                f"MLX-Serve at {self._client.base_url} does not list {self.model_id!r} (MLX_SERVE_MODEL). "
                f"Its {kind} models: {', '.join(map(str, have)) or 'none'}. Download one in the MLX Core "
                f"app, or `mlx-serve pull {self.model_id}` and POST /v1/models/rescan.")
        capabilities = entry.get("capabilities")
        if capabilities is not None and kind not in capabilities:
            raise RuntimeError(
                f"{self.model_id} is not a {kind} model to MLX-Serve (capabilities: {capabilities}); "
                f"this worker serves it as {self.profile.key}")
        architecture, expected = entry.get("architecture"), self.profile.spec.architecture
        if architecture and expected and not architecture.startswith(expected):
            raise RuntimeError(
                f"{self.model_id} has architecture {architecture!r}, which the {self.profile.key} profile "
                f"does not serve; set MLX_SERVE_PROFILE to the profile that does")
        if os.environ.get("MLX_SERVE_PRELOAD") == "1":
            log.info("loading %s", self.model_id)
            self._client.load(self.model_id)
        log.info("ready: %s as %s (%s) at %s", self.model_id, self.profile.key, kind, self._client.base_url)

    # -- one job ------------------------------------------------------------

    def _generate(self, body: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("warm_up() has not run")
        fraction = 0.0

        def on_progress(stage: str, step: int, total: int) -> None:
            nonlocal fraction
            # Counted stages are the sampling steps ("Generating 3/4"); the ones around
            # them (loading, "Decoding image") repeat the last count or carry none.
            if total > 0:
                fraction = max(fraction, 0.05 + 0.85 * min(step, total) / total)
            self._progress.report(fraction, f"{stage} {step}/{total}" if total > 0 else stage)

        shown = {k: v if k not in _MEDIA_KEYS else "<media>" for k, v in body.items() if k != "prompt"}
        log.info("%s %s", self.profile.endpoint, shown)
        self._progress.report(0.0, "waiting for MLX-Serve")
        try:
            return self._client.generate(self.profile.endpoint, {"model": self.model_id, **body},
                                         on_progress, self._job.cancelled)
        except Cancelled:
            raise
        except MlxServeError as e:
            log.error("%s", e)
            raise

    def _blobs(self, urls: list) -> list[bytes]:
        return self._storage.download_blobs(urls) if urls else []

    def _run_image(self, job) -> ImageOutput:
        seed = job.seed if job.seed is not None else random.randrange(2 ** 32)
        body = job.to_body(seed)
        references = self._blobs(list(getattr(job, "references", [])))
        if references:
            body["image"] = image_b64(references[0])
            if len(references) > 1 and body.get("mode") == "edit":
                body["ref_images"] = [image_b64(r) for r in references[1:]]
        result = self._generate(body)
        try:
            png = base64.b64decode(result["data"][0]["b64_json"])
        except (KeyError, IndexError, TypeError) as e:
            raise MlxServeError("MLX-Serve's result carries no image") from e
        self._progress.report(1.0, "done")
        return ImageOutput.encoded(png, "image/png", headers={SEED_HEADER: str(seed)})

    def _run_video(self, job) -> VideoOutput:
        seed = job.seed if job.seed is not None else random.randrange(2 ** 32)
        body = job.to_body(seed)
        images = {"first_frame_image": job.first_frame, "last_frame_image": getattr(job, "last_frame", None)}
        images = {k: v for k, v in images.items() if v is not None}
        ref_images = list(getattr(job, "reference_images", []))
        audio = [a for a in [getattr(job, "audio", None)] if a is not None]
        ref_audio = list(getattr(job, "reference_audio", []))
        ref_videos = list(getattr(job, "reference_videos", []))
        blobs = self._blobs([*images.values(), *ref_images, *audio, *ref_audio, *(v.url for v in ref_videos)])
        with self._storage.scratch_dir() as scratch:
            for key in images:
                body[key] = image_b64(blobs.pop(0))
            if ref_images:
                body["ref_images"] = [image_b64(blobs.pop(0)) for _ in ref_images]
            if audio:
                body["audio"] = wav_b64(blobs.pop(0), scratch, "audio")
            if ref_audio:
                body["ref_audios"] = [wav_b64(blobs.pop(0), scratch, f"ref{i}") for i in range(len(ref_audio))]
            if ref_videos:
                body["ref_videos"] = [
                    video_reference(blobs.pop(0), scratch, f"clip{i}", body["num_frames"], clip.silent)
                    for i, clip in enumerate(ref_videos)]
            size = _media_bytes(body)
            if size > MAX_REQUEST_BYTES:
                raise MediaError(
                    f"the references come to {size / 2 ** 20:.0f} MiB, over MLX-Serve's 60 MiB request budget: "
                    f"use fewer or shorter reference clips, or smaller files")
            result = self._generate(body)
            body.clear()
            self._progress.report(0.95, "encoding")
            mp4 = encode_mp4(result, scratch)
        self._progress.report(1.0, "done")
        return VideoOutput(mp4, headers={SEED_HEADER: str(seed)})


_MEDIA_KEYS = {"image", "ref_images", "first_frame_image", "last_frame_image", "audio", "ref_audios", "ref_videos"}


def build_worker(profile: Profile, model_id: str):
    """The ``@campfire_worker`` class serving ``model_id`` with ``profile``'s request model."""
    job_cls = profile.job
    meta = job_cls.__model_meta__
    description = meta.display.description or meta.display.name

    if profile.kind == "image":
        class MlxServeWorker(MlxServeBase, CampfireWorker[job_cls, OutputKind.IMAGE]):
            def execute(self, job: job_cls) -> ImageOutput:
                return self._run_image(job)

            @campfire_function(model=profile.catalog_id, name=meta.display.name, description=description)
            def generate(self, job: job_cls) -> ImageOutput:
                return self._run_image(job)

        timeout = 30 * 60
    else:
        class MlxServeWorker(MlxServeBase, CampfireWorker[job_cls, OutputKind.VIDEO]):
            def execute(self, job: job_cls) -> VideoOutput:
                return self._run_video(job)

            @campfire_function(model=profile.catalog_id, name=meta.display.name, description=description)
            def generate(self, job: job_cls) -> VideoOutput:
                return self._run_video(job)

        timeout = 4 * 3600

    MlxServeWorker.profile = profile
    MlxServeWorker.model_id = model_id
    MlxServeWorker.__qualname__ = "MlxServeWorker"
    return campfire_worker(
        name="mlx-serve",
        synchronous=False,
        max_batch_size=1,
        max_concurrent_jobs_per_replica=1,   # MLX-Serve runs one generation at a time
        execution_timeout_sec=timeout,
        # Which MLX-Serve model: tells apart two deployments of one profile.
        variant_template="${MLX_SERVE_MODEL:-}",
    )(MlxServeWorker)
