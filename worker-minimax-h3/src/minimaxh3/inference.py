"""MiniMax-H3 inference engine on ComfyUI's model code, sized for a 32 GB GPU.

Standalone module: no Campfire imports, so it can be exercised directly with
``python -m minimaxh3.inference --prompt "..." [--first-frame a.png]``.

Weights come from ``Comfy-Org/MiniMax-H3`` (the ComfyUI repackaging of
``MiniMaxAI/MiniMax-H3``) in one of two ComfyUI **launch profiles**
(``MINIMAX_H3_PROFILE``):

* ``int8-convrot`` (default): the pruned fl2va DiT in ComfyUI's int8 layout
  with a per-group channel rotation before quantisation (21 GB; INT8 tensor
  cores via comfy-kitchen), int8-convrot video VAE decoder. Fits a 32 GB card
  resident.
* ``bf16``: the pruned fl2va DiT in bf16 (40 GB), fp16 video VAE. Does not fit
  resident; ComfyUI's DynamicVRAM loader keeps as much as fits on the GPU and
  streams the rest from host RAM every step.

A third profile, ``diffusers-bf16``, runs the original repository through
diffusers on an H200-class GPU instead; see :mod:`minimaxh3.diffusers_engine`
and :func:`create_engine`, which picks the engine for a profile.

"Pruned" is lossless packaging, not a smaller model: the time embedder and the
full-width adaLN linears are replaced by a shared 1025x8 curve basis
(``adaln_t_table``) the DiT reads from the checkpoint. The full builds
(66 / 34 GB) exist for LoRAs distilled on them; ``MINIMAX_H3_PRUNED=0``.

Shared across profiles: the Qwen3-VL-32B conditioner as NVFP4-AWQ (15.7 GB,
runs on any CUDA GPU, not Blackwell-only), the fp32 audio VAE and, when a job
asks for ``turbo``, the 8-step distilled LoRA.

Modes: ``t2va`` (prompt) and ``fl2va`` (prompt + first and/or last keyframe),
both served by the fl2va checkpoint. ``ref2va`` lives in a separate
transformer and is out of scope.

Memory model: ComfyUI's model manager owns the GPU. The conditioner is loaded
to encode the prompt and evicted when the DiT needs the room; the DiT stays
loaded across jobs; VAEs load for decode. ``LaunchConfig`` is read from
``os.environ`` so a deployment picks a profile with the worker's ``env:`` in
``campfire.yaml``.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

from . import comfy_env

logger = logging.getLogger(__name__)

FPS = 24
FRAME_STRIDE = 17           # the video VAE decodes 17n+5 frames and nothing else
MIN_FRAMES = 124            # 5.17 s, first grid point at or above the 5 s floor
MAX_FRAMES = 345            # 14.375 s; the next point, 362, overshoots the 15 s ceiling
CANVAS_MULTIPLE = 32
MAX_PIXELS = 768 * 1344     # canvas area cap at the trained 768-pixel short edge
SHORT_EDGE = 768
SAMPLER = "res_multistep"   # what every official H3 workflow samples with
SCHEDULER = "simple"
DEFAULT_STEPS = 20          # base weights; the official template's default
TURBO_STEPS = 8             # with the 8-step distilled LoRA

REPO = "Comfy-Org/MiniMax-H3"
TEXT_ENCODER_NVFP4 = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
TEXT_ENCODER_INT8 = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TEXT_ENCODER_BF16 = "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
VIDEO_VAE_INT8 = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
VIDEO_VAE_FP16 = "vae/minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "vae/minimax_h3_audio_vae_fp32.safetensors"
TURBO_LORA = "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

# A profile is a coherent set of defaults for the DiT checkpoint, the video VAE
# and the attention backend. ``MINIMAX_H3_PROFILE`` selects one; each
# individual ``MINIMAX_H3_*`` variable still overrides its field.
PROFILES: dict[str, dict[str, str]] = {
    "int8-convrot": dict(transformer="diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                         video_vae=VIDEO_VAE_INT8, attention="pytorch"),
    "bf16": dict(transformer="diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                 video_vae=VIDEO_VAE_FP16, attention="pytorch"),
}
DEFAULT_PROFILE = "int8-convrot"
# Not a ComfyUI profile: the original weights through diffusers' modular
# pipeline (minimaxh3.diffusers_engine), for 141 GB-class GPUs.
DIFFUSERS_PROFILE = "diffusers-bf16"
ALL_PROFILES = (*PROFILES, DIFFUSERS_PROFILE)

ProgressCallback = Callable[[float, str], None]


def _noop_progress(_p: float, _m: str) -> None:
    pass


# ---- geometry helpers (mirror comfy_extras.nodes_minimax_h3, importable without ComfyUI) ----

def snap_frames(n: int) -> int:
    """Up to the next 17n+5, then into the 5-15 s window the model generates."""
    k = max(0, -(-(n - 5) // FRAME_STRIDE))
    return min(MAX_FRAMES, max(MIN_FRAMES, FRAME_STRIDE * k + 5))


def adapt_canvas(width: int, height: int) -> tuple[int, int]:
    """The model's own canvas for an aspect ratio: 768 short edge, area-capped,
    each axis rounded to 32 (same rule as the ComfyUI node)."""
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = SHORT_EDGE * ratio, SHORT_EDGE
    else:
        nom_w, nom_h = SHORT_EDGE, SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def validate_canvas(width: int, height: int) -> None:
    if width % CANVAS_MULTIPLE or height % CANVAS_MULTIPLE:
        raise ValueError(f"{width}x{height}: width and height must be multiples of {CANVAS_MULTIPLE}")
    if width * height > MAX_PIXELS:
        raise ValueError(f"{width}x{height} is {width * height} pixels, over the {MAX_PIXELS} the model generates "
                         f"(1344x768 at 16:9)")


# ---- launch config -------------------------------------------------------------

@dataclass
class LaunchConfig:
    """Everything the engine reads from the environment, resolved once.

    Build it with :meth:`from_env`; the ``MINIMAX_H3_*`` variables are
    documented in the README. ``profile`` only supplies defaults for the
    fields it covers.
    """

    profile: str = DEFAULT_PROFILE
    repo: str = REPO
    transformer: str = PROFILES[DEFAULT_PROFILE]["transformer"]
    text_encoder: str = TEXT_ENCODER_NVFP4
    video_vae: str = PROFILES[DEFAULT_PROFILE]["video_vae"]
    audio_vae: str = AUDIO_VAE
    # Empty disables the turbo option (jobs asking for it are rejected).
    turbo_lora: str = TURBO_LORA
    # Use the full (unpruned) DiT build: only for LoRAs distilled on it.
    pruned: bool = True
    # Dense attention: "pytorch" (exact SDPA) or "ck" (comfy-kitchen INT8
    # attention with channel rotation; ~Sage speed). "ck" only with a bf16 DiT.
    attention: str = "pytorch"
    # Directory holding the files above at their repo-relative paths; skips the hub.
    local_dir: str = ""
    # VRAM (GB) ComfyUI keeps free for other users of the card; None = its default.
    reserve_vram_gb: Optional[float] = None

    @classmethod
    def from_env(cls, profile: str | None = None) -> "LaunchConfig":
        env = os.environ.get
        profile = profile or env("MINIMAX_H3_PROFILE", DEFAULT_PROFILE)
        if profile not in PROFILES:
            raise ValueError(f"MINIMAX_H3_PROFILE={profile!r}; known profiles: {', '.join(ALL_PROFILES)}")
        p = PROFILES[profile]
        pruned = env("MINIMAX_H3_PRUNED", "1") not in ("0", "false", "no")
        transformer = env("MINIMAX_H3_TRANSFORMER", p["transformer"])
        if not pruned and "MINIMAX_H3_TRANSFORMER" not in os.environ:
            transformer = transformer.replace("_pruned", "")
        reserve = env("MINIMAX_H3_RESERVE_VRAM_GB", "")
        return cls(
            profile=profile,
            repo=env("MINIMAX_H3_REPO", cls.repo),
            transformer=transformer,
            text_encoder=env("MINIMAX_H3_TEXT_ENCODER", cls.text_encoder),
            video_vae=env("MINIMAX_H3_VIDEO_VAE", p["video_vae"]),
            audio_vae=env("MINIMAX_H3_AUDIO_VAE", cls.audio_vae),
            turbo_lora=env("MINIMAX_H3_TURBO_LORA", cls.turbo_lora),
            pruned=pruned,
            attention=env("MINIMAX_H3_ATTENTION", p["attention"]),
            local_dir=env("MINIMAX_H3_LOCAL_DIR", ""),
            reserve_vram_gb=float(reserve) if reserve else None,
        )

    def validate(self) -> None:
        if self.attention not in ("pytorch", "ck"):
            raise ValueError(f"MINIMAX_H3_ATTENTION={self.attention!r}; expected pytorch | ck")
        if self.attention == "ck" and "int8" in Path(self.transformer).name:
            # comfy-kitchen INT8 attention + int8-convrot weights crash with an
            # alignment error (ComfyUI issue #15529); the doc says keep SDPA there.
            raise ValueError("MINIMAX_H3_ATTENTION=ck is only supported with a bf16 transformer "
                             f"(not {Path(self.transformer).name}); use the bf16 profile")

    def describe(self) -> str:
        return (f"profile={self.profile} transformer={Path(self.transformer).name} "
                f"text_encoder={Path(self.text_encoder).name} video_vae={Path(self.video_vae).name} "
                f"attention={self.attention} turbo_lora={'yes' if self.turbo_lora else 'no'}")


# ---- requests ------------------------------------------------------------------

@dataclass
class GenerationRequest:
    prompt: str
    # None -> the model's canvas for the first keyframe's aspect ratio, else 16:9.
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames: int = MIN_FRAMES
    # Model evaluations. None -> DEFAULT_STEPS, or TURBO_STEPS when turbo.
    steps: Optional[int] = None
    seed: int = 42
    first_frame: Optional[str] = None   # image path
    last_frame: Optional[str] = None    # image path
    turbo: bool = False
    extra_images: list = field(default_factory=list)  # reserved


@dataclass
class GenerationResult:
    mp4: bytes
    num_frames: int
    width: int
    height: int
    steps: int
    seconds: float
    audio_sample_rate: int


# ---- engine --------------------------------------------------------------------

class MiniMaxH3Engine:
    """Holds the loaded ComfyUI model patchers and renders mp4 clips from them."""

    def __init__(self, device: str = "cuda", progress: ProgressCallback | None = None,
                 config: LaunchConfig | None = None):
        self.device_str = device
        self.progress: ProgressCallback = progress or _noop_progress
        self.config = config or LaunchConfig.from_env()
        self.config.validate()
        self.paths: dict[str, str] = {}
        self.model = None          # ModelPatcher, base weights
        self.model_turbo = None    # ModelPatcher clone with the 8-step LoRA
        self.clip = None
        self.vae = None
        self.audio_vae = None
        self._loaded = False

    def describe(self) -> str:
        return self.config.describe()

    # ---- weights -----------------------------------------------------------

    def resolve_weights(self) -> dict[str, str]:
        """Locate (downloading if needed) every checkpoint; returns name -> path."""
        cfg = self.config
        wanted = {
            "transformer": cfg.transformer,
            "text_encoder": cfg.text_encoder,
            "video_vae": cfg.video_vae,
            "audio_vae": cfg.audio_vae,
        }
        if cfg.turbo_lora:
            wanted["turbo_lora"] = cfg.turbo_lora
        if cfg.local_dir:
            for name, rel in wanted.items():
                p = Path(cfg.local_dir) / rel
                if not p.is_file():
                    raise FileNotFoundError(f"{name}: {p} missing under MINIMAX_H3_LOCAL_DIR")
                self.paths[name] = str(p)
            return self.paths

        from huggingface_hub import hf_hub_download

        n = len(wanted)
        for i, (name, rel) in enumerate(wanted.items()):
            self.progress(0.01 + 0.04 * i / n, f"resolving weights · {rel}")
            logger.info("Resolving %s/%s", cfg.repo, rel)
            self.paths[name] = hf_hub_download(cfg.repo, rel)
        return self.paths

    # ---- models ------------------------------------------------------------

    @staticmethod
    def _load_vae(path: str):
        import comfy.sd
        import comfy.utils
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata)
        vae.throw_exception_if_invalid()
        return vae

    def load(self) -> None:
        """Resolve weights, bootstrap ComfyUI and build the model patchers (CPU-side;
        the GPU fills on the first job)."""
        if self._loaded:
            return
        cfg = self.config
        logger.info("MiniMax-H3 launch config: %s", cfg.describe())
        self.resolve_weights()

        comfy_env.bootstrap(self.device_str, reserve_vram_gb=cfg.reserve_vram_gb)
        import torch
        # Under inference_mode, as ComfyUI's executor runs everything: the
        # weights must be inference tensors from the start. Built outside it,
        # a model ends up with a mix once a job has moved it under
        # inference_mode, and the legacy loader's partial unload of it then
        # fails ("Cannot set version_counter for inference tensor").
        with torch.inference_mode():
            self._build_models()

        self._loaded = True
        logger.info("MiniMax-H3 ready (device=%s, dynamic_vram=%s, %s)", self.device_str,
                    comfy_env.is_dynamic_vram(), cfg.describe())

    def _build_models(self) -> None:
        import comfy.sd
        import comfy.utils
        import comfy.ldm.modules.attention as attention

        cfg = self.config
        self.progress(0.05, "loading transformer")
        t0 = time.time()
        self.model = comfy.sd.load_diffusion_model(self.paths["transformer"])
        logger.info("DiT patcher built in %.1fs (%.1f GB of weights)", time.time() - t0,
                    self.model.model_size() / 2 ** 30)

        if cfg.attention == "ck":
            fn = attention.get_attention_function("comfy_kitchen_int8", None)
            if fn is None:
                logger.warning("comfy-kitchen INT8 attention unavailable on this GPU; using PyTorch SDPA")
            else:
                self.model = self.model.clone()
                self.model.set_model_optimized_attention(fn)
                logger.info("dense attention: comfy-kitchen INT8 (channel-rotated)")

        if "turbo_lora" in self.paths:
            lora, lora_meta = comfy.utils.load_torch_file(self.paths["turbo_lora"], safe_load=True,
                                                          return_metadata=True)
            self.model_turbo, _ = comfy.sd.load_lora_for_models(self.model, None, lora, 1.0, 0.0,
                                                                lora_metadata=lora_meta)
            del lora

        self.progress(0.07, "loading text encoder")
        t0 = time.time()
        self.clip = comfy.sd.load_clip(ckpt_paths=[self.paths["text_encoder"]], embedding_directory=None,
                                       clip_type=comfy.sd.CLIPType.MINIMAX)
        logger.info("Qwen3-VL conditioner patcher built in %.1fs", time.time() - t0)

        self.progress(0.09, "loading VAEs")
        self.vae = self._load_vae(self.paths["video_vae"])
        self.audio_vae = self._load_vae(self.paths["audio_vae"])

    def close(self) -> None:
        """Drop the model patchers and free the GPU. Call before interpreter exit in
        one-shot runs: ComfyUI's ``ModelPatcher.__del__`` trips over torn-down
        module globals otherwise (harmless, noisy). A long-lived worker never
        needs it."""
        if not self._loaded:
            return
        import gc
        import torch
        import comfy.model_management
        # Unload while the patchers are alive: ComfyUI's loaded-model list holds
        # weak references, and unloading a collected one raises.
        with torch.inference_mode():
            comfy.model_management.unload_all_models()
        self.model = self.model_turbo = self.clip = self.vae = self.audio_vae = None
        self._loaded = False
        gc.collect()
        comfy.model_management.soft_empty_cache()

    # ---- generation --------------------------------------------------------

    @staticmethod
    def _load_image(path: str):
        """PIL file -> ComfyUI IMAGE tensor [1, H, W, 3] in 0..1."""
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        img = Image.open(path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr)[None]

    def resolve_steps(self, req: GenerationRequest) -> int:
        if req.steps is not None:
            return req.steps
        return TURBO_STEPS if req.turbo else DEFAULT_STEPS

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.load()
        import torch
        import comfy.model_management
        import comfy.sample
        import comfy.samplers
        from comfy_extras.nodes_audio import vae_decode_audio
        from comfy_extras.nodes_custom_sampler import Guider_Basic
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
        from comfy_api.latest import VideoCodec, VideoComponents, VideoContainer, VideoFromComponents

        if req.turbo and self.model_turbo is None:
            raise ValueError("turbo needs the 8-step LoRA; this deployment was launched with MINIMAX_H3_TURBO_LORA=")
        steps = self.resolve_steps(req)
        if steps < 1:
            raise ValueError("steps must be >= 1")
        frames = snap_frames(req.num_frames)
        if frames != req.num_frames:
            logger.info("num_frames %d snapped to %d (17k+5 grid)", req.num_frames, frames)

        first = self._load_image(req.first_frame) if req.first_frame else None
        last = self._load_image(req.last_frame) if req.last_frame else None
        if (req.width is None) != (req.height is None):
            raise ValueError("width and height go together; omit both for the model's canvas")
        if req.width is None:
            anchor = first if first is not None else last
            if anchor is not None:
                width, height = adapt_canvas(anchor.shape[2], anchor.shape[1])
            else:
                width, height = adapt_canvas(16, 9)
        else:
            width, height = req.width, req.height
        validate_canvas(width, height)

        model = self.model_turbo if req.turbo else self.model
        t0 = time.time()
        mode = "fl2va" if (first is not None or last is not None) else "t2va"
        logger.info("generate: %s %dx%d %d frames, %d steps, seed %d, turbo=%s", mode, width, height, frames,
                    steps, req.seed, req.turbo)

        with torch.inference_mode():
            # Prompt + keyframes -> conditioning (Qwen3-VL, then evicted as the
            # DiT needs the room) and the empty video+audio latent pair.
            self.progress(0.06, "encoding prompt (Qwen3-VL-32B)")
            out = MiniMaxH3ImageToVideo.execute(self.clip, self.vae, req.prompt, width, height, frames,
                                                first_frame=first, last_frame=last)
            positive, latent = out.args[0], out.args[1]

            # The official template's sampler: res_multistep over the simple
            # schedule, shift 12 / audio shift 3 from the model definition, CFG
            # distilled (BasicGuider: positive only).
            sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), SCHEDULER, steps).cpu()
            sampler = comfy.samplers.sampler_object(SAMPLER)
            guider = Guider_Basic(model)
            guider.set_conds(positive)
            latent_image = comfy.sample.fix_empty_latent_channels(model, latent["samples"])
            noise = comfy.sample.prepare_noise(latent_image, req.seed)

            reporter = _StepProgress(self.progress, steps)
            self.progress(0.10, f"generating video + audio · step 0/{steps}")
            samples = guider.sample(noise, latent_image, sampler, sigmas, denoise_mask=None,
                                    callback=reporter, disable_pbar=True, seed=req.seed)
            samples = samples.to(comfy.model_management.intermediate_device())
            del noise, latent_image

            self.progress(0.86, "decoding video")
            video_latent = samples.unbind()[0]
            images = self.vae.decode(video_latent)
            if images.ndim == 5:
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])

            self.progress(0.94, "decoding audio")
            audio = vae_decode_audio(self.audio_vae, {"samples": samples})
            del samples, video_latent

        self.progress(0.96, "encoding mp4")
        out_dir = tempfile.mkdtemp(prefix="minimax_h3_")
        out_path = os.path.join(out_dir, "out.mp4")
        video = VideoFromComponents(VideoComponents(images=images, audio=audio, frame_rate=Fraction(FPS)))
        video.save_to(out_path, format=VideoContainer.MP4, codec=VideoCodec.H264)
        data = Path(out_path).read_bytes()
        os.remove(out_path)
        os.rmdir(out_dir)

        self.progress(1.0, "done")
        return GenerationResult(mp4=data, num_frames=int(images.shape[0]), width=width, height=height,
                                steps=steps, seconds=time.time() - t0,
                                audio_sample_rate=int(audio["sample_rate"]))


def create_engine(device: str = "cuda", progress: ProgressCallback | None = None,
                  profile: str | None = None):
    """The engine for a launch profile (default: ``$MINIMAX_H3_PROFILE``): the
    ComfyUI one for ``int8-convrot`` / ``bf16``, diffusers for ``diffusers-bf16``.
    Both take a :class:`GenerationRequest` and return a :class:`GenerationResult`."""
    profile = profile or os.environ.get("MINIMAX_H3_PROFILE", DEFAULT_PROFILE)
    if profile == DIFFUSERS_PROFILE:
        from .diffusers_engine import MiniMaxH3DiffusersEngine
        return MiniMaxH3DiffusersEngine(device=device, progress=progress)
    return MiniMaxH3Engine(device=device, progress=progress, config=LaunchConfig.from_env(profile=profile))


class _StepProgress:
    """Sampler callback -> progress fraction with a per-step EMA ETA.

    Sampling spans 10%..85% of the job; ComfyUI calls back after each
    completed step with ``(step, x0, x, total_steps)``.
    """

    def __init__(self, progress: ProgressCallback, total: int):
        self.progress = progress
        self.total = max(1, total)
        self.last_ts = time.time()
        self.ema: float | None = None

    def __call__(self, step: int, _x0, _x, total_steps: int) -> None:
        now = time.time()
        dt = now - self.last_ts
        self.last_ts = now
        total = total_steps or self.total
        self.ema = dt if self.ema is None else 0.6 * self.ema + 0.4 * dt
        done = step + 1
        eta = f" · ~{(total - done) * self.ema:.0f}s left" if done < total else ""
        self.progress(0.10 + 0.75 * done / total, f"generating video + audio · step {done}/{total}{eta}")


# ---- CLI -----------------------------------------------------------------------

def _main() -> None:
    ap = argparse.ArgumentParser(description="MiniMax-H3 t2va / fl2va (single GPU)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--first-frame", help="keyframe the clip starts from")
    ap.add_argument("--last-frame", help="keyframe the clip ends on")
    ap.add_argument("--width", type=int, help="multiple of 32; omit both for the model's canvas")
    ap.add_argument("--height", type=int)
    ap.add_argument("--frames", type=int, default=MIN_FRAMES, help="snapped up to 17k+5 (124..345)")
    ap.add_argument("--steps", type=int, help=f"model evaluations (default {DEFAULT_STEPS}, turbo {TURBO_STEPS})")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--turbo", action="store_true", help="apply the 8-step distilled LoRA")
    ap.add_argument("--out", default="minimax_h3_out.mp4")
    ap.add_argument("--profile", choices=ALL_PROFILES,
                    help=f"launch profile (default: $MINIMAX_H3_PROFILE or {DEFAULT_PROFILE}); "
                         "individual MINIMAX_H3_* env vars still override its fields")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    def progress(p: float, msg: str) -> None:
        print(f"[{p * 100:5.1f}%] {msg}", flush=True)

    engine = create_engine(progress=progress, profile=args.profile)
    atexit.register(engine.close)
    t0 = time.time()
    engine.load()
    print(f"models built in {time.time() - t0:.1f}s ({engine.describe()})", flush=True)

    req = GenerationRequest(prompt=args.prompt, width=args.width, height=args.height, num_frames=args.frames,
                            steps=args.steps, seed=args.seed, first_frame=args.first_frame,
                            last_frame=args.last_frame, turbo=args.turbo)
    res = engine.generate(req)
    Path(args.out).write_bytes(res.mp4)
    import torch
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"wrote {args.out}: {res.width}x{res.height} {res.num_frames}f @ {FPS}fps, {res.steps} steps "
          f"({len(res.mp4) / 1e6:.1f} MB) in {res.seconds:.1f}s, peak VRAM {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    _main()
