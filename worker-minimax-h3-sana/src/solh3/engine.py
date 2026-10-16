"""MiniMax-H3 on Sol-H3 one stage: Sana's HyperFlow engine behind a request/result API.

Standalone module: no Campfire imports, so it can be run directly with
``python -m solh3.engine --prompt "..." [--first-frame a.png]``.

What runs is Sana's ``sol_h3_engine.hyperflow_worker.HyperFlow`` (the engine
behind Sol-H3 Studio's "one stage" profile), configured as that profile is:

* the DiT is MiniMax-H3 with the HyperFlow 8-step LoRA merged into FP8 W8A8
  block linears (:mod:`solh3.prepare` builds it on first boot), its
  ``adaln_proj`` replaced by an exact precomputed table; it streams to the
  card one block at a time (diffusers group offload), the top-level
  parameters stay resident;
* attention: Sol-Attn sparse attention for steps 3-8 outside blocks 0-1,
  SageAttention 2++ for the dense rest;
* regional ``torch.compile`` of each block kind (the first request at a new
  canvas compiles it; ``TORCHINDUCTOR_CACHE_DIR`` keeps the result);
* the NVFP4-AWQ Qwen3-VL conditioner in its own ComfyUI process (Sana's
  resident Qwen session), parked in host RAM between requests;
* Sol-H3-VAE, the distilled noncausal video decoder, in place of the H3 VAE
  decoder (``SOLH3_FAST_VAE=0`` decodes with the original).

Every request is 8 DiT forwards over 124 latent-grid frames, written as the
first 121 (5.04 s at 24 fps) with the stereo soundtrack. Text-to-video and
first- and/or last-keyframe-to-video share one ``transformer`` partition;
reference-image requests run the separate ``transformer_ref``, which Sana's
engine swaps in on demand (one FP8 DiT in host RAM at a time; the swap reads
the other from disk, about a minute each way).
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import prepare, sana

logger = logging.getLogger(__name__)

FPS = 24
NUM_FRAMES = 121            # written; the model generates 124 (17n+5) and the first 121 are kept
STEPS = 8                   # HyperFlow's fixed grid
CANVAS_MULTIPLE = 32
RESOLUTIONS = {"768p": (1344, 768), "480p": (864, 480)}   # the 16:9 canvases Sol-H3 validated
DEFAULT_RESOLUTION = "768p"
MAX_REFERENCES = 9          # the official Ref2VA setup step's image limit

ProgressCallback = Callable[[float, str], None]


def _noop_progress(_p: float, _m: str) -> None:
    pass


def canvas(resolution: str, aspect: float) -> tuple[int, int]:
    """(width, height) for a resolution preset at an aspect ratio: the preset's short edge, its area as the cap, each
    axis rounded to 32 (MiniMax-H3's own canvas rule, at 768 / 1344x768). 16:9 gives the preset itself."""
    cap_w, short = RESOLUTIONS[resolution]
    cap = cap_w * short
    w, h = (short * aspect, short) if aspect >= 1 else (short, short / aspect)
    if w * h > cap:
        s = math.sqrt(cap / (w * h))
        w, h = w * s, h * s
    return (max(CANVAS_MULTIPLE, round(w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    if value.strip().lower() in ("1", "true", "yes", "on"):
        return True
    if value.strip().lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={value!r}; expected 1 or 0")


@dataclass
class LaunchConfig:
    """The ``SOLH3_*`` knobs, read once at load. Defaults are Sol-H3's one-stage profile."""

    fast_vae: bool = True          # Sol-H3-VAE for the video decode
    sol_attn: bool = True          # Sol-Attn sparse attention (else dense everywhere)
    dense_attn: str = "sage2pp"    # dense share: SageAttention 2++ or "native" (SDPA)
    compile: bool = True           # regional torch.compile
    dit_onload: bool = False       # whole DiT on the card while denoising instead of block streaming
    warmup: bool = True            # one 768p text request at load: compiles, checks the AdaLN table
    reference: bool = True         # reference-image requests (transformer_ref: +21 GB disk, a DiT swap per switch)

    @classmethod
    def from_env(cls) -> "LaunchConfig":
        cfg = cls(
            fast_vae=_env_flag("SOLH3_FAST_VAE", True),
            sol_attn=_env_flag("SOLH3_SOL_ATTN", True),
            dense_attn=os.environ.get("SOLH3_DENSE_ATTN", "sage2pp").strip() or "sage2pp",
            compile=_env_flag("SOLH3_COMPILE", True),
            dit_onload=_env_flag("SOLH3_DIT_ONLOAD", False),
            warmup=_env_flag("SOLH3_WARMUP", True),
            reference=_env_flag("SOLH3_REFERENCE", True),
        )
        if cfg.dense_attn not in ("sage2pp", "native"):
            raise ValueError(f"SOLH3_DENSE_ATTN={cfg.dense_attn!r}; expected sage2pp | native")
        return cfg


def _unregister(buf) -> None:
    import torch
    torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())


def _pin_exact(tensors: list, owner) -> list:
    """Pinned copies of ``tensors`` in one exactly sized, page-locked host buffer that lives as long as ``owner``.

    ``Tensor.pin_memory()`` goes through torch's caching host allocator, which rounds every block up to a power of
    two: a 70 MB FP8 FFN weight takes 128 MB, and the DiT, the VAEs and Sol-H3-VAE (27.5 GB) took 42.5 GB of locked
    RAM. Here the tensors are packed into one pageable buffer that ``cudaHostRegister`` page-locks in place. When
    ``owner`` is collected (a DiT swapped out for the other partition), the buffer is unregistered and, once its
    views are gone too, returned to the OS: the cached host allocator would have kept it.
    """
    import weakref
    import torch
    align = 512
    offsets, total = [], 0
    for t in tensors:
        offsets.append(total)
        total += -(-t.numel() * t.element_size() // align) * align
    if total == 0:
        return [t.data for t in tensors]
    buf = torch.empty(total, dtype=torch.uint8)
    err = torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), total, 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister of {total / 1e9:.2f} GB failed: {err}")
    weakref.finalize(owner, _unregister, buf)
    out = []
    for t, off in zip(tensors, offsets):
        n = t.numel() * t.element_size()
        view = buf[off:off + n].view(t.dtype).view(t.shape)
        view.copy_(t.data)
        out.append(view)
    return out


def _lean_host_memory(hyperflow_worker, drop_vae_decoder: bool) -> None:
    """Fit Sol-H3's host-RAM layout (validated on a 90 GB host) into a ~48 GB one. Idempotent; values unchanged.

    * Pinned copies are exactly sized (:func:`_pin_exact`) for diffusers' streamed DiT groups and for Sana's
      ``PinnedModule`` (VAEs, Sol-H3-VAE), instead of power-of-two-rounded ``pin_memory()`` blocks.
    * diffusers' group offload pins a copy of every DiT tensor up front but leaves the module on the pageable original
      until the first forward offloads it: 2x the 21 GB FP8 DiT at load. Each group's tensors are pointed at their
      pinned copies right away, which frees the originals.
    * With Sol-H3-VAE decoding, the H3 VAE's own decoder (2.4B parameters, 9.7 GB in fp32) never runs; only its
      encoder does (keyframes). It is dropped before the VAE is pinned.
    """
    import torch
    from diffusers.hooks.group_offloading import ModuleGroup
    if not getattr(ModuleGroup, "_solh3_lean", False):
        def _init_cpu_param_dict(self):
            if self.stream is None:
                return {}
            tensors = [t for m in self.modules for t in (*m.parameters(), *m.buffers())]
            tensors = list(dict.fromkeys(tensors + [*self.parameters, *self.buffers]))
            if self.low_cpu_mem_usage or any(t.device.type != "cpu" for t in tensors):
                return {t: ModuleGroup._to_cpu(t, self.low_cpu_mem_usage) for t in tensors}
            pinned = _pin_exact(tensors, owner=self)
            for t, p in zip(tensors, pinned):
                t.data = p
            return dict(zip(tensors, pinned))

        ModuleGroup._init_cpu_param_dict = _init_cpu_param_dict
        ModuleGroup._solh3_lean = True

    if not getattr(hyperflow_worker.PinnedModule, "_solh3_lean", False):
        base = hyperflow_worker.PinnedModule

        class PinnedModule(base):
            _solh3_lean = True

            def __init__(self, module):
                if drop_vae_decoder and type(module).__name__ == "AutoencoderKLMiniMaxH3":
                    module.decoder = torch.nn.Module()  # decode goes to Sol-H3-VAE (HyperFlow.fast_video_decode)
                self.module, self.torch, self.on_gpu = module, torch, False
                named = [(n, t) for n, t in (*module.named_parameters(), *module.named_buffers())]
                for (_, t), p in zip(named, _pin_exact([t.data.cpu() for _, t in named], owner=self)):
                    t.data = p
                self.host = {n: t.data for n, t in named}
                import gc
                gc.collect()

        hyperflow_worker.PinnedModule = PinnedModule


def _lean_fast_video_decode(flow, phases: dict):
    """``HyperFlow.fast_video_decode`` with the card's peak lowered by the decoder's fp32 weights (6.5 GB).

    Sana's version keeps the fp32 module on the card through the decode; the fast engine only reads it while it is
    built (bf16 / fp32 copies of its own), so the module goes back to pinned host RAM before decoding, and the DiT's
    cached blocks are released. At 768p the decode's activations alone take ~27 GB: with the fp32 weights still
    resident that is over what a 32 GB card shared with a display (or a second process) has free.
    """
    import gc
    import torch

    def fast_video_decode(step, components, state):
        block_state = step.get_block_state(state)
        t0 = time.monotonic()
        gc.collect()
        torch.cuda.empty_cache()
        flow.fast_vae_pinned.to_gpu()
        try:
            latents = block_state.latents  # (1, 24, T, H, W), normalized
            from noncausal_fast3 import NonCausalFast3
            _, _, frames, height, width = latents.shape
            engine = NonCausalFast3(flow.fast_vae.model, frames, height, width, cuda_graph=False)
            flow.fast_vae_pinned.to_host()
            torch.cuda.empty_cache()
            pixels = engine.decode(latents.transpose(1, 2).float().contiguous())
            del engine
            device = pixels.device
            pixel_mean = torch.tensor(components.pixel_mean, device=device).view(1, -1, 1, 1, 1)
            pixel_std = torch.tensor(components.pixel_std, device=device).view(1, -1, 1, 1, 1)
            video = (pixels.float() * pixel_std + pixel_mean).clamp(0, 1)
            block_state.videos = components.video_processor.postprocess_video(video, output_type=block_state.output_type)
            torch.cuda.synchronize()
        finally:
            flow.fast_vae_pinned.to_host()
            torch.cuda.empty_cache()
        phases["FastVideoDecode"] = time.monotonic() - t0
        step.set_block_state(state, block_state)
        return components, state

    return fast_video_decode


@dataclass
class GenerationRequest:
    prompt: str
    seed: int = 42
    resolution: str = DEFAULT_RESOLUTION
    width: Optional[int] = None     # both or neither; default: the preset at the keyframe's aspect, else 16:9
    height: Optional[int] = None
    first_frame: Optional[str] = None   # local image paths
    last_frame: Optional[str] = None
    reference_images: list[str] = field(default_factory=list)   # 1-9, referred to as <Picture 1>, <Picture 2>, ...


@dataclass
class GenerationResult:
    mp4: bytes
    width: int
    height: int
    num_frames: int
    seconds: float
    phases: dict = field(default_factory=dict)


class SolH3Engine:
    def __init__(self, device: str = "cuda", progress: Optional[ProgressCallback] = None):
        if device not in ("cuda", "cuda:0"):
            # Sol-H3's engine and Qwen session address cuda:0; pick the card with CUDA_VISIBLE_DEVICES.
            raise ValueError(f"device {device!r}: expose one GPU (CUDA_VISIBLE_DEVICES) and use cuda")
        self.progress = progress or _noop_progress
        self.cfg = LaunchConfig.from_env()
        self.assets: Optional[prepare.Assets] = None
        self._flow = None
        self._qwen = None
        self._work: Optional[Path] = None

    # ---- lifecycle -------------------------------------------------------------------------------------------

    def load(self) -> None:
        cfg = self.cfg
        logger.info("Sol-H3 one stage: %s", cfg)
        self.assets = assets = prepare.ensure(fast_vae=cfg.fast_vae, reference=cfg.reference,
                                              progress=lambda p, m: self.progress(0.05 + 0.6 * p, m))
        sana.add_to_path()
        qwen_runtime = sana.qwen_runtime_dir()
        if str(qwen_runtime) not in sys.path:
            sys.path.insert(0, str(qwen_runtime))
        # Compiled blocks reused across boots (the Docker image points this into HF_HOME).
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(prepare.data_root() / "inductor"))
        self._work = Path(tempfile.mkdtemp(prefix="solh3-"))

        self.progress(0.7, "loading the FP8 HyperFlow DiT and VAEs")
        import hyperflow_worker
        _lean_host_memory(hyperflow_worker, drop_vae_decoder=assets.fast_vae is not None)
        from hyperflow_worker import HyperFlow
        flow = {
            "weights": str(assets.lora),
            "deps": str(sana.hyperflow_dir()),
            "fp8_dir": str(assets.fp8_dir),
            "adaln_table": str(assets.adaln_table),
            "sol_attn": cfg.sol_attn,
            "dense_attn": cfg.dense_attn,
            "compile": cfg.compile,
            "pin_unmatched_group": not cfg.dit_onload,
            "dit_onload": cfg.dit_onload,
            # t2va requests run the official t2va blocks over the fl2va pipeline's components: one DiT in RAM.
            "workflows": ["t2va", "fl2va"],
        }
        if assets.ref_fp8_dir is not None:
            # transformer_ref is built on the first reference request and swapped with `transformer` both ways:
            # two FP8 DiTs do not fit beside the rest in host RAM (not in Sana's 90 GB either).
            flow.update(ref_fp8_dir=str(assets.ref_fp8_dir), ref_adaln_table=str(assets.ref_adaln_table),
                        swap_ref_dit=True)
            flow["workflows"].append("ref2va")
        if assets.fast_vae is not None:
            flow["fast_vae"] = {"code": str(assets.fast_vae / "code"),
                                "vae_config": str(assets.h3_model / "vae" / "config.json"),
                                "weights": str(assets.fast_vae / prepare.FAST_VAE_FILE)}
        options = {"name": "solh3-one-stage", "work_dir": str(self._work), "hyperflow": flow}
        self._flow = HyperFlow(options, {"h3_model": str(assets.h3_model)})
        if self._flow.fast_vae is not None:
            self._flow.fast_video_decode = _lean_fast_video_decode(self._flow, hyperflow_worker.PHASES)
        logger.info("HyperFlow engine loaded in %.1f s", self._flow.load_s)

        self.progress(0.85, "loading the NVFP4 Qwen3-VL conditioner")
        from runtime.config import load_recipe
        from runtime.pipeline import Worker
        self._recipe = load_recipe()
        self._recipe["execution"] = {"offload": "cpu", "gpu_count": 1, "qwen_lifetime": "resident",
                                     "overlap_stages": False}
        paths = {"qwen_python": sys.executable, "qwen_checkpoint": str(assets.qwen),
                 "comfy_root": str(sana.comfy_root()),
                 # A torchaudio stand-in: ComfyUI imports it for models this session never loads.
                 "qwen_dependencies": str(Path(__file__).parent / "qwen_overlay")}
        # Loaded once to the card, then parked in (pageable) host RAM between requests.
        self._qwen = Worker("qwen", self._work / "qwen-resident", paths, self._recipe)
        self._qwen.call(op="offload")

        if cfg.warmup:
            self.progress(0.9, "warm-up request (compiles the DiT blocks)")
            started = time.monotonic()
            self.generate(GenerationRequest(prompt="A calm lake at dawn. overall_soundscape: soft wind.", seed=0))
            logger.info("warm-up done in %.1f s", time.monotonic() - started)
        self.progress(1.0, "ready")

    def close(self) -> None:
        if self._qwen is not None:
            self._qwen.close()
            self._qwen = None
        self._flow = None
        if self._work is not None:
            shutil.rmtree(self._work, ignore_errors=True)
            self._work = None

    # ---- requests --------------------------------------------------------------------------------------------

    def resolve_canvas(self, req: GenerationRequest) -> tuple[int, int]:
        if req.resolution not in RESOLUTIONS:
            raise ValueError(f"resolution {req.resolution!r}; expected one of {sorted(RESOLUTIONS)}")
        if (req.width is None) != (req.height is None):
            raise ValueError("width and height go together")
        if req.width is not None:
            if req.width % CANVAS_MULTIPLE or req.height % CANVAS_MULTIPLE:
                raise ValueError(f"{req.width}x{req.height}: both must be multiples of {CANVAS_MULTIPLE}")
            return req.width, req.height
        keyframe = req.first_frame or req.last_frame
        if keyframe is None or req.reference_images:
            return canvas(req.resolution, 16 / 9)
        from PIL import Image, ImageOps
        with Image.open(keyframe) as image:
            w, h = ImageOps.exif_transpose(image).size
        return canvas(req.resolution, w / h)

    def _condition(self, req: GenerationRequest, width: int, height: int, request_dir: Path) -> dict:
        """Sana's ``local_conditioning`` for text, first/last-keyframe and reference requests on any canvas."""
        import torch
        from runtime.qwen_ops.media import load_rgb, prepare_keyframe_image
        case = {"case_id": request_dir.name, "prompt": req.prompt, "seed": req.seed, "task": "t2va"}
        keyframes, anchors = [], []
        if req.reference_images:
            # Qwen sees each reference at the canvas's pixel budget (Sol-H3 Spark's ref2va "match"), not at a 2048
            # short edge: two 2048-edge images overflow the card beside the 15.7 GB encoder.
            case.update(task="ref2va", references=[{"type": "image", "path": p} for p in req.reference_images],
                        reference_pixel_budget=height * width)
        elif req.first_frame or req.last_frame:
            case.update(task="fl2va", keyframe_canvas=(height, width))
            for anchor, key, path in (("first", "first_frame", req.first_frame),
                                      ("last", "last_frame", req.last_frame)):
                if path is None:
                    continue
                case[key] = path
                # As the Qwen session presents them: the first existing keyframe is stretched onto the
                # canvas (the official ResizeStep), a second one cover-cropped. The DiT gets the same pixels.
                keyframes.append(prepare_keyframe_image(load_rgb(path), height, width, stretch=not keyframes))
                anchors.append(anchor)
        torch.cuda.empty_cache()  # the DiT's cached blocks must not crowd the encoder
        self._qwen.call(op="onload")
        try:
            receipt = self._qwen.call(case=case, output_root=str(request_dir / "qwen"))
        finally:
            self._qwen.call(op="offload")
        payload = torch.load(Path(receipt["conditioning_path"]).parent / "conditioning.pt",
                             map_location="cpu", weights_only=True)
        out = {"task": case["task"], "prompt": req.prompt, "prompt_embeds": payload["prompt_embeds"],
               "text_token_tags": payload["text_token_tags"], "height": height, "width": width}
        if keyframes:
            out.update(keyframes=keyframes, keyframe_anchors=tuple(anchors))
        if req.reference_images:
            out["reference_images"] = list(req.reference_images)
        return out

    def generate(self, req: GenerationRequest) -> GenerationResult:
        if self._flow is None:
            raise RuntimeError("load() has not run")
        if req.reference_images:
            if self.assets.ref_fp8_dir is None:
                raise ValueError("reference images are off on this worker (SOLH3_REFERENCE=0)")
            if req.first_frame or req.last_frame:
                raise ValueError("reference images and first/last keyframes are separate modes; pass one or the other")
            if len(req.reference_images) > MAX_REFERENCES:
                raise ValueError(f"at most {MAX_REFERENCES} reference images")
        width, height = self.resolve_canvas(req)
        started = time.monotonic()
        request_dir = self._work / f"req-{uuid.uuid4().hex[:12]}"
        request_dir.mkdir()
        try:
            self.progress(0.05, "encoding the prompt (NVFP4 Qwen3-VL)")
            t0 = time.monotonic()
            payload = self._condition(req, width, height, request_dir)
            qwen_s = time.monotonic() - t0

            def on_progress(stage, step=None, steps=None):
                if stage == "denoising" and step:
                    self.progress(0.15 + 0.7 * step / steps, f"denoising step {step}/{steps}")
                elif stage == "saving":
                    self.progress(0.95, "writing the MP4")

            row = self._flow.generate({"seed": req.seed, "task": payload["task"]}, payload, request_dir, on_progress)
            mp4 = Path(row["output"]).read_bytes()
        finally:
            shutil.rmtree(request_dir, ignore_errors=True)
        seconds = time.monotonic() - started
        phases = {"qwen_s": round(qwen_s, 2), **row.get("phases_s", {})}
        logger.info("Sol-H3 %s %dx%d: %.1f s (%s)", payload["task"], width, height, seconds, phases)
        return GenerationResult(mp4=mp4, width=width, height=height, num_frames=NUM_FRAMES, seconds=seconds,
                                phases=phases)


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniMax-H3 on Sol-H3 one stage")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", choices=sorted(RESOLUTIONS), default=DEFAULT_RESOLUTION)
    parser.add_argument("--first-frame")
    parser.add_argument("--last-frame")
    parser.add_argument("--reference", action="append", default=[], help="reference image; repeat for more")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", default="solh3.mp4")
    args = parser.parse_args()
    # As the Docker image sets it: the DiT's streamed blocks and the decode's large buffers fragment the default
    # allocator. Read once, at torch's first CUDA allocation.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    engine = SolH3Engine(progress=lambda p, m: logger.info("[%3.0f%%] %s", 100 * p, m))
    engine.load()
    try:
        for i in range(args.repeat):
            result = engine.generate(GenerationRequest(prompt=args.prompt, seed=args.seed, resolution=args.resolution,
                                                       first_frame=args.first_frame, last_frame=args.last_frame,
                                                       reference_images=args.reference))
            Path(args.output).write_bytes(result.mp4)
            print(f"{args.output}: {result.width}x{result.height}, {result.seconds:.1f} s, {result.phases}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
