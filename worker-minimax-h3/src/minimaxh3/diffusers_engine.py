"""MiniMax-H3 on diffusers' modular pipeline, in bf16, for 141 GB-class GPUs.

The ``diffusers-bf16`` launch profile. Same request and result types as the
ComfyUI engine in :mod:`minimaxh3.inference`, so the worker swaps one for the
other at warm-up. Standalone module: no Campfire imports.

Weights are the original ``MiniMaxAI/MiniMax-H3`` repository (not the Comfy-Org
repackaging): the 61.7 GB ``transformer/`` partition, which serves both
``t2va`` and ``fl2va``, plus the 62.1 GB Qwen3-VL conditioner and the two
VAEs, about 135 GB on disk. The transformer and the conditioner never
co-reside; a ``ComponentsManager`` with auto CPU offload moves each onto the
card as the blocks reach it. That needs an H200-class GPU (it peaks at ~135 GB
VRAM at 1344x768) and ~120 GB of host RAM. ``ref2va`` lives in a second
transformer partition and is out of scope.

Guidance is distilled into the weights: one transformer forward per step, no
negative prompt. ``turbo`` (the 8-step LoRA) exists only in ComfyUI's format,
so this engine rejects it.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

from .inference import (
    DEFAULT_STEPS,
    DIFFUSERS_PROFILE,
    FPS,
    GenerationRequest,
    GenerationResult,
    ProgressCallback,
    _noop_progress,
    snap_frames,
    validate_canvas,
)

logger = logging.getLogger(__name__)

REPO = "MiniMaxAI/MiniMax-H3"
CORE_COMPONENTS = ("transformer", "text_encoder", "vae", "audio_vae")


class MiniMaxH3DiffusersEngine:
    """Holds the loaded modular pipeline and renders mp4 clips from it.

    ``MINIMAX_H3_REPO`` overrides the weights (id or path),
    ``MINIMAX_H3_OFFLOAD_RESERVE`` the VRAM the offloader keeps free
    (default ``12GB``), and ``MINIMAX_H3_DIFFUSERS_ATTENTION`` the
    transformer's attention backend (default ``_flash_3_hub``: flash-attention
    3 kernels from the hub, Hopper only; ``native`` or an unavailable backend
    is PyTorch SDPA).
    """

    def __init__(self, device: str = "cuda", progress: ProgressCallback | None = None):
        self.device_str = device
        self.progress: ProgressCallback = progress or _noop_progress
        self.repo = os.environ.get("MINIMAX_H3_REPO", REPO)
        self.reserve = os.environ.get("MINIMAX_H3_OFFLOAD_RESERVE", "12GB")
        self.attention = os.environ.get("MINIMAX_H3_DIFFUSERS_ATTENTION", "_flash_3_hub")
        self.pipe = None
        self._step: Optional[dict] = None

    def describe(self) -> str:
        return f"profile={DIFFUSERS_PROFILE} repo={self.repo} attention={self.attention} offload_reserve={self.reserve}"

    def load(self) -> None:
        if self.pipe is not None:
            return
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        logger.info("MiniMax-H3 launch config: %s", self.describe())
        self.progress(0.01, f"loading {self.repo} (bf16)")
        t0 = time.time()
        manager = ComponentsManager()
        pipe = ModularPipeline.from_pretrained(self.repo, components_manager=manager)
        # One workflow fetches `transformer/` and the shared components, which
        # serves t2va and fl2va both; no `workflow=` would pull ref2va's
        # partition too.
        pipe.load_components(workflow="t2va", dtype=torch.bfloat16)
        # load_components only warns when a component fails; without this the
        # worker would report ready with no weights and fail its first job.
        missing = [n for n in CORE_COMPONENTS if getattr(pipe, n, None) is None]
        if missing:
            raise RuntimeError(f"MiniMax-H3 components failed to load: {missing}")

        manager.enable_auto_cpu_offload(device=self.device_str, memory_reserve_margin=self.reserve)
        if self.attention and self.attention != "native":
            try:
                pipe.transformer.set_attention_backend(self.attention)
            except Exception as e:  # kernels missing, wrong GPU generation, ...
                logger.warning("attention backend %s unavailable, using SDPA: %s", self.attention, e)

        # One transformer forward per sampler step (guidance is distilled).
        pipe.transformer.register_forward_pre_hook(lambda *_: self._on_step())
        self.pipe = pipe
        logger.info("MiniMax-H3 (diffusers) ready in %.1fs", time.time() - t0)

    def close(self) -> None:
        if self.pipe is None:
            return
        import gc
        import torch
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _on_step(self) -> None:
        st = self._step
        if st is None:
            return
        now = time.time()
        st["done"] += 1
        dt = now - st["last"]
        st["last"] = now
        eta = ""
        if st["done"] > 1:
            st["ema"] = dt if st["ema"] is None else 0.6 * st["ema"] + 0.4 * dt
            eta = f" · ~{(st['total'] - st['done']) * st['ema']:.0f}s left"
        self.progress(0.05 + 0.85 * min(st["done"] / st["total"], 1.0),
                      f"generating video + audio · step {st['done']}/{st['total']}{eta}")

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.load()
        import torch
        from PIL import Image, ImageOps
        from diffusers.utils.export_utils import encode_video

        if req.turbo:
            raise ValueError("turbo (the 8-step LoRA) is only available on the ComfyUI profiles")
        if (req.width is None) != (req.height is None):
            raise ValueError("width and height go together; omit both for the model's canvas")
        if req.width is not None:
            validate_canvas(req.width, req.height)
        steps = req.steps if req.steps is not None else DEFAULT_STEPS
        if steps < 1:
            raise ValueError("steps must be >= 1")
        frames = snap_frames(req.num_frames)

        def image(path: str):
            return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

        call = {
            "prompt": req.prompt,
            "num_frames": frames,
            # The pipeline counts sigma grid points, the terminal 0 included.
            "num_inference_steps": steps + 1,
            "generator": torch.Generator().manual_seed(req.seed),
            "output_type": "np",
            "output": ["videos", "audio", "sampling_rate"],
        }
        if req.first_frame:
            call["image"] = image(req.first_frame)
        if req.last_frame:
            call["last_image"] = image(req.last_frame)
        if req.width is not None:
            call["width"], call["height"] = req.width, req.height

        mode = "fl2va" if (req.first_frame or req.last_frame) else "t2va"
        logger.info("generate: %s %s frames, %d steps, seed %d", mode, frames, steps, req.seed)
        t0 = time.time()
        self._step = {"done": 0, "total": steps, "ema": None, "last": t0}
        try:
            with torch.no_grad():
                results = self.pipe(**call)
        finally:
            self._step = None

        video = results["videos"][0]        # [frames, height, width, 3], float in [0, 1]
        self.progress(0.92, "encoding mp4")
        out_dir = tempfile.mkdtemp(prefix="minimax_h3_")
        out_path = os.path.join(out_dir, "out.mp4")
        encode_video(video, fps=FPS, output_path=out_path, audio=results["audio"][0],
                     audio_sample_rate=results["sampling_rate"])
        data = Path(out_path).read_bytes()
        os.remove(out_path)
        os.rmdir(out_dir)

        self.progress(1.0, "done")
        return GenerationResult(mp4=data, num_frames=int(video.shape[0]), width=int(video.shape[2]),
                                height=int(video.shape[1]), steps=steps, seconds=time.time() - t0,
                                audio_sample_rate=int(results["sampling_rate"]))
