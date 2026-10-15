"""LTX-2.5 inference engine sized for a 32 GB Blackwell GPU (RTX 5090).

Standalone module: no Campfire imports, so it can be exercised directly with
``python -m ltx25.inference --prompt "..." [--image first_frame.png]``.

Model stack (all from ``Lightricks/LTX-2.5``, env-overridable below):

* the distilled 22B DiT, in one of three **launch profiles** (``LTX25_PROFILE``):

  - ``nvfp4`` (default): the NVFP4 pre-quantized checkpoint (~18.7 GB) through
    ``ltx-pipelines``' ``nvfp4-prequant`` policy (``ltx-kernels`` cuBLASLt FP4
    GEMM, Blackwell only), fully GPU-resident while denoising;
  - ``bf16``: the full-precision checkpoint (~42 GB) **block-streamed** through
    ``ltx-core``'s ``OffloadMode.CPU`` / ``DISK`` path -- only two transformer
    blocks live on the GPU at a time, so it fits a 32 GB card at full quality;
  - ``fp8``: the bf16 checkpoint cast to fp8 at load (``fp8-cast``), also
    block-streamed; half the pinned RAM of ``bf16``;

* Gemma 4 12B text encoder + projections, bf16 single file (~26 GB). It is only
  resident while the prompt is encoded, then freed before the DiT is built;
* conv video VAE (bf16, lighter than the diffusion decoder), audio VAE, x2 latent
  spatial upscaler and the duration head (auto frame count from the prompt).

Memory model: ``ltx-pipelines`` blocks build their model on each call and free it
afterwards, so at no point are the text encoder and the DiT on the GPU together.
The DiT is built twice per generation (stage 1 at half resolution, stage 2 at
full). Resident (nvfp4) builds can keep the state dict in CPU RAM between builds
(``LTX25_CACHE_WEIGHTS=transformer``); streamed builds re-pin their blocks from
the checkpoint each time (page cache permitting) and release them after the stage.

Every knob is read from ``os.environ`` when :class:`LaunchConfig` is built, so a
deployment picks a profile with the container's env (``env:`` of the worker in
``campfire.yaml``).
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

# Recommended by upstream whenever a quantization policy is active: avoids
# fragmentation-driven OOMs when the 19 GB DiT is built/freed repeatedly.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logger = logging.getLogger(__name__)

# ---- launch profiles ------------------------------------------------------------

TRANSFORMER_NVFP4 = "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
TRANSFORMER_BF16 = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"

# A profile is a coherent set of defaults for the DiT checkpoint, the
# quantization policy, how the DiT reaches the GPU and what stays cached in
# RAM. ``LTX25_PROFILE`` selects one; each individual ``LTX25_*`` variable
# below still overrides its field.
PROFILES: dict[str, dict[str, str]] = {
    # 18.7 GB FP4 DiT fully on the GPU. Fastest; visible quality loss.
    "nvfp4": dict(transformer=TRANSFORMER_NVFP4, quantization="nvfp4-prequant",
                  transformer_offload="none", cache_weights="transformer"),
    # 42 GB bf16 DiT block-streamed (full quality). ~42 GB of pinned RAM in
    # "cpu" mode, ~5 GB in "disk" mode (re-reads the checkpoint every step).
    "bf16": dict(transformer=TRANSFORMER_BF16, quantization="none",
                 transformer_offload="auto", cache_weights="none"),
    # bf16 checkpoint cast to fp8 at load, block-streamed: ~21 GB pinned RAM.
    "fp8": dict(transformer=TRANSFORMER_BF16, quantization="fp8-cast",
                transformer_offload="auto", cache_weights="none"),
}
DEFAULT_PROFILE = "nvfp4"

# Headroom kept free beyond the pinned block buffers when "auto" decides
# between RAM ("cpu") and disk streaming.
AUTO_OFFLOAD_HEADROOM_BYTES = 8 << 30

ProgressCallback = Callable[[float, str], None]

# Stage-2 video token budget: ((frames-1)/8+1) * (H/32) * (W/32). 32640 is
# 1920x1088 @ 121 frames, measured at a 31.7 GB peak on a 32 GB RTX 5090 --
# the ceiling this worker was validated at. Beyond it the DiT stage OOMs.
MAX_VIDEO_TOKENS = int(os.environ.get("LTX25_MAX_VIDEO_TOKENS", "32640"))


def _mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


@dataclass
class LaunchConfig:
    """Everything the engine reads from the environment, resolved once.

    Build it with :meth:`from_env`; the ``LTX25_*`` variables are documented in
    the README. ``profile`` only supplies defaults for the four fields it covers.
    """

    profile: str = DEFAULT_PROFILE
    repo: str = "Lightricks/LTX-2.5"
    transformer: str = TRANSFORMER_NVFP4
    text_encoder: str = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
    video_vae: str = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    audio_vae: str = "vae/ltx-2.5-audio-vae-bf16.safetensors"
    spatial_upscaler: str = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    duration_head: str = "model_patches/ltx-2.5-duration-head-bf16.safetensors"
    # Directory holding the files above at their repo-relative paths; skips the HF hub.
    local_dir: str = ""
    # "nvfp4-prequant" | "fp8-cast" | "fp8-scaled-mm" | "nvfp4-cast" | "none".
    quantization: str = "nvfp4-prequant"
    # How the DiT reaches the GPU: "none" (fully resident) | "cpu" (blocks
    # pinned in RAM, streamed two at a time) | "disk" (streamed from the
    # checkpoint file) | "auto" ("cpu" when RAM allows, else "disk").
    transformer_offload: str = "none"
    # Which checkpoints keep their state dict in CPU RAM between builds:
    # "transformer" (~19 GB RAM for the NVFP4 DiT; ignored when streaming),
    # "all" (also Gemma + VAEs, ~50 GB), "none".
    cache_weights: str = "transformer"
    # "none" (Gemma fully on GPU while encoding) | "cpu" | "disk" -- streams
    # the text encoder layer-by-layer instead, for cards where 26 GB does not fit.
    text_encoder_offload: str = "none"
    # Optional generative Gemma root (HF dir) for prompt enhancement; the
    # LTX-2.5 encoder checkpoint alone cannot rewrite prompts.
    prompt_enhancer_root: str = ""

    @classmethod
    def from_env(cls, profile: str | None = None) -> "LaunchConfig":
        env = os.environ.get
        profile = profile or env("LTX25_PROFILE", DEFAULT_PROFILE)
        if profile not in PROFILES:
            raise ValueError(f"LTX25_PROFILE={profile!r}; known profiles: {', '.join(PROFILES)}")
        p = PROFILES[profile]
        return cls(
            profile=profile,
            repo=env("LTX25_REPO", cls.repo),
            transformer=env("LTX25_TRANSFORMER", p["transformer"]),
            text_encoder=env("LTX25_TEXT_ENCODER", cls.text_encoder),
            video_vae=env("LTX25_VIDEO_VAE", cls.video_vae),
            audio_vae=env("LTX25_AUDIO_VAE", cls.audio_vae),
            spatial_upscaler=env("LTX25_SPATIAL_UPSCALER", cls.spatial_upscaler),
            duration_head=env("LTX25_DURATION_HEAD", cls.duration_head),
            local_dir=env("LTX25_LOCAL_DIR", ""),
            quantization=env("LTX25_QUANTIZATION", p["quantization"]) or "none",
            transformer_offload=env("LTX25_TRANSFORMER_OFFLOAD", p["transformer_offload"]),
            cache_weights=env("LTX25_CACHE_WEIGHTS", p["cache_weights"]),
            text_encoder_offload=env("LTX25_TEXT_ENCODER_OFFLOAD", cls.text_encoder_offload),
            prompt_enhancer_root=env("LTX25_PROMPT_ENHANCER_ROOT", ""),
        )

    def validate(self) -> None:
        if self.transformer_offload not in ("none", "cpu", "disk", "auto"):
            raise ValueError(f"LTX25_TRANSFORMER_OFFLOAD={self.transformer_offload!r}; "
                             "expected none | cpu | disk | auto")
        if self.cache_weights not in ("none", "transformer", "all"):
            raise ValueError(f"LTX25_CACHE_WEIGHTS={self.cache_weights!r}; expected none | transformer | all")
        if self.text_encoder_offload not in ("none", "cpu", "disk"):
            raise ValueError(f"LTX25_TEXT_ENCODER_OFFLOAD={self.text_encoder_offload!r}; expected none | cpu | disk")
        if self.transformer_offload != "none" and self.quantization not in ("none", "fp8-cast"):
            # ltx-core's StreamingModelBuilder only fuses bf16 / fp8_cast weights;
            # NVFP4 (companion .weight_scale keys) cannot be streamed.
            raise ValueError(f"block streaming (LTX25_TRANSFORMER_OFFLOAD={self.transformer_offload}) supports "
                             f"only LTX25_QUANTIZATION=none or fp8-cast, not {self.quantization!r}")
        if self.quantization == "nvfp4-prequant" and "nvfp4" not in Path(self.transformer).name:
            logger.warning("LTX25_QUANTIZATION=nvfp4-prequant with a transformer that does not look "
                           "pre-quantized: %s", self.transformer)
        if self.quantization in ("none", "fp8-cast", "fp8-scaled-mm", "nvfp4-cast") \
                and "nvfp4" in Path(self.transformer).name:
            raise ValueError(f"LTX25_QUANTIZATION={self.quantization} needs a bf16 transformer checkpoint, "
                             f"not {self.transformer} (set LTX25_TRANSFORMER={TRANSFORMER_BF16})")

    def pinned_block_bytes(self, transformer_path: str) -> int:
        """RAM the streamed DiT pins in "cpu" mode: the block weights at their
        streamed dtype (fp8-cast halves the bf16 checkpoint)."""
        size = Path(transformer_path).stat().st_size
        return size // 2 if self.quantization == "fp8-cast" else size

    def resolve_transformer_offload(self, transformer_path: str) -> str:
        """Turn "auto" into "cpu" or "disk" from the host's available RAM."""
        if self.transformer_offload != "auto":
            return self.transformer_offload
        need = self.pinned_block_bytes(transformer_path) + AUTO_OFFLOAD_HEADROOM_BYTES
        avail = _mem_available_bytes()
        if avail is None:
            logger.warning("LTX25_TRANSFORMER_OFFLOAD=auto: cannot read MemAvailable; using disk streaming")
            return "disk"
        mode = "cpu" if avail >= need else "disk"
        logger.info("LTX25_TRANSFORMER_OFFLOAD=auto -> %s (pinned blocks need %.1f GB + %.0f GB headroom, "
                    "%.1f GB RAM available)", mode, self.pinned_block_bytes(transformer_path) / 2**30,
                    AUTO_OFFLOAD_HEADROOM_BYTES / 2**30, avail / 2**30)
        return mode

    def describe(self) -> str:
        return (f"profile={self.profile} transformer={Path(self.transformer).name} "
                f"quantization={self.quantization} transformer_offload={self.transformer_offload} "
                f"cache_weights={self.cache_weights} text_encoder_offload={self.text_encoder_offload}")


@dataclass
class ImageInput:
    """Condition the clip on an image at ``frame`` (frame 0 = image-to-video)."""

    path: str
    frame: int = 0
    strength: float = 1.0


@dataclass
class GenerationRequest:
    prompt: str
    width: int = 1280
    height: int = 704
    # None -> the duration head predicts the clip length from the prompt.
    num_frames: Optional[int] = 121
    frame_rate: float = 24.0
    seed: int = 42
    images: list[ImageInput] = field(default_factory=list)
    enhance_prompt: bool = False
    auto_duration_min_s: float = 1.0
    auto_duration_max_s: float = 10.0


@dataclass
class GenerationResult:
    mp4: bytes
    num_frames: int
    frame_rate: float
    width: int
    height: int
    seconds: float


def _noop_progress(_p: float, _m: str) -> None:
    pass


class LTX25Engine:
    """Holds one resident ``DistilledPipeline`` and renders mp4 clips from it."""

    def __init__(self, device: str = "cuda", progress: ProgressCallback | None = None,
                 config: LaunchConfig | None = None):
        self.device_str = device
        self.progress: ProgressCallback = progress or _noop_progress
        self.config = config or LaunchConfig.from_env()
        self.config.validate()
        self.paths: dict[str, str] = {}
        # Effective DiT offload ("cpu" / "disk" / "none") once "auto" is resolved in load().
        self.transformer_offload: str = self.config.transformer_offload
        self._pipeline = None
        self._torch = None

    # ---- weights -----------------------------------------------------------

    def resolve_weights(self) -> dict[str, str]:
        """Locate (downloading if needed) every checkpoint; returns name -> path."""
        cfg = self.config
        wanted = {
            "transformer": cfg.transformer,
            "text_encoder": cfg.text_encoder,
            "video_vae": cfg.video_vae,
            "audio_vae": cfg.audio_vae,
            "spatial_upscaler": cfg.spatial_upscaler,
            "duration_head": cfg.duration_head,
        }
        if cfg.local_dir:
            for name, rel in wanted.items():
                p = Path(cfg.local_dir) / rel
                if not p.is_file():
                    raise FileNotFoundError(f"{name}: {p} missing under LTX25_LOCAL_DIR")
                self.paths[name] = str(p)
            return self.paths

        from huggingface_hub import hf_hub_download

        n = len(wanted)
        for i, (name, rel) in enumerate(wanted.items()):
            self.progress(0.01 + 0.04 * i / n, f"resolving weights · {rel}")
            logger.info("Resolving %s/%s", cfg.repo, rel)
            self.paths[name] = hf_hub_download(cfg.repo, rel)
        return self.paths

    # ---- pipeline ----------------------------------------------------------

    @property
    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    def _quantization_policy(self):
        if self.config.quantization in ("", "none"):
            return None
        from ltx_pipelines.utils.quantization_factory import QuantizationKind
        return QuantizationKind(self.config.quantization).to_policy(self.paths["transformer"])

    def _build_registry(self, cache_weights: bool):
        from ltx_core.loader.registry import ModelRegistry
        return ModelRegistry(cache_models=True, cache_weights=cache_weights)

    def load(self) -> None:
        """Resolve weights and construct the pipeline (no GPU memory held yet)."""
        if self._pipeline is not None:
            return
        cfg = self.config
        logger.info("LTX-2.5 launch config: %s", cfg.describe())
        self.resolve_weights()

        from ltx_pipelines.distilled import DistilledPipeline
        from ltx_pipelines.utils.blocks import DiffusionStage, PromptEncoder
        from ltx_pipelines.utils.model_paths import ModelPaths
        from ltx_pipelines.utils.types import OffloadMode

        torch = self.torch
        device = torch.device(self.device_str)
        model_paths = ModelPaths.from_split(
            transformer_path=self.paths["transformer"],
            text_encoder_path=self.paths["text_encoder"],
            video_vae_path=self.paths["video_vae"],
            audio_vae_path=self.paths["audio_vae"],
            duration_head_path=self.paths["duration_head"],
        )
        quantization = self._quantization_policy()
        self.transformer_offload = cfg.resolve_transformer_offload(self.paths["transformer"])
        dit_offload = OffloadMode(self.transformer_offload)
        streaming = dit_offload != OffloadMode.NONE
        cache_all = cfg.cache_weights == "all"
        # A streamed DiT must not cache its state dict: the pinned-block loader
        # consumes the loaded tensors in place, and keeping a second copy would
        # double the RAM anyway.
        cache_transformer = cfg.cache_weights in ("all", "transformer") and not streaming
        if cfg.cache_weights == "transformer" and streaming:
            logger.info("LTX25_CACHE_WEIGHTS=transformer is ignored for a block-streamed DiT")

        self.progress(0.05, "building pipeline")
        logger.info("Building DistilledPipeline (quantization=%s, transformer_offload=%s, cache_weights=%s)",
                    cfg.quantization, self.transformer_offload, cfg.cache_weights)
        pipeline = DistilledPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=self.paths["spatial_upscaler"],
            loras=[],
            device=device,
            quantization=quantization,
            registry=self._build_registry(cache_weights=cache_all),
            offload_mode=OffloadMode.NONE,
            prompt_enhancer_gemma_root=cfg.prompt_enhancer_root or None,
        )

        # The DiT gets its own stage/registry whenever it must differ from the
        # pipeline default: block streaming (bf16 / fp8 profiles), or keeping
        # its state dict in RAM between the two stages without also pinning Gemma.
        if streaming or (cache_transformer and not cache_all):
            pipeline.stage = DiffusionStage.from_checkpoint(
                model_paths.transformer(),
                pipeline.dtype,
                device,
                loras=(),
                quantization=quantization,
                registry=self._build_registry(cache_weights=cache_transformer),
                offload_mode=dit_offload,
            )

        # Text encoder streaming is independent of the DiT: Gemma (bf16) can be
        # streamed for cards that cannot hold 26 GB.
        te_offload = OffloadMode(cfg.text_encoder_offload)
        if te_offload != OffloadMode.NONE:
            pipeline.prompt_encoder = PromptEncoder(
                model_paths,
                pipeline.dtype,
                device,
                registry=self._build_registry(cache_weights=False),
                offload_mode=te_offload,
                prompt_enhancer_gemma_root=cfg.prompt_enhancer_root or None,
            )

        self._pipeline = pipeline
        logger.info("LTX-2.5 pipeline ready (device=%s, %s)", device, cfg.describe())

    # ---- generation --------------------------------------------------------

    @staticmethod
    def snap_frames(n: int) -> int:
        """Frame counts must be 8k+1 (causal VAE grid)."""
        return max(9, ((n - 1) // 8) * 8 + 1)

    @staticmethod
    def validate_resolution(width: int, height: int) -> None:
        if width % 64 or height % 64:
            raise ValueError(f"{width}x{height}: width and height must be multiples of 64 "
                             "(two-stage pipeline; stage 1 runs at half resolution)")

    @staticmethod
    def video_tokens(width: int, height: int, num_frames: int) -> int:
        """Stage-2 latent token count (8x32x32 VAE grid)."""
        return ((num_frames - 1) // 8 + 1) * (height // 32) * (width // 32)

    @classmethod
    def validate_budget(cls, width: int, height: int, num_frames: int) -> None:
        tokens = cls.video_tokens(width, height, num_frames)
        if tokens > MAX_VIDEO_TOKENS:
            raise ValueError(
                f"{width}x{height} x {num_frames} frames = {tokens} video tokens exceeds the "
                f"{MAX_VIDEO_TOKENS}-token budget of this GPU class (e.g. 1920x1088 x 121 or "
                f"1280x704 x 281); lower the resolution or the frame count")

    def generate(self, req: GenerationRequest) -> GenerationResult:
        self.load()
        torch = self.torch
        pipeline = self._pipeline

        from ltx_core.model.video_vae import AUTO_TILING, get_video_chunks_number
        from ltx_pipelines.chunks import pipeline_output_from_chunks
        from ltx_pipelines.utils.media_io import encode_video
        from ltx_pipelines.utils.types import AutoDuration, ImageConditioningInput

        self.validate_resolution(req.width, req.height)
        if req.num_frames is None:
            num_frames = AutoDuration(min_seconds=req.auto_duration_min_s,
                                      max_seconds=req.auto_duration_max_s)
            self.validate_budget(req.width, req.height,
                                 int(req.auto_duration_max_s * req.frame_rate) + 1)
        else:
            num_frames = self.snap_frames(req.num_frames)
            if num_frames != req.num_frames:
                logger.info("num_frames %d snapped to %d (8k+1 grid)", req.num_frames, num_frames)
            self.validate_budget(req.width, req.height, num_frames)
        if req.enhance_prompt and not self.config.prompt_enhancer_root:
            raise ValueError("enhance_prompt needs LTX25_PROMPT_ENHANCER_ROOT (a generative Gemma "
                             "checkpoint); the LTX-2.5 text encoder alone cannot rewrite prompts")

        images = [ImageConditioningInput(im.path, im.frame, im.strength) for im in req.images]
        t0 = time.time()
        reporter = _StageProgress(self.progress)

        self.progress(0.06, "encoding prompt (Gemma 4)")
        with torch.inference_mode(), reporter.patched(pipeline):
            chunks, resolved_frames, tiling_config = pipeline.stream_chunks(
                prompt=req.prompt,
                seed=req.seed,
                height=req.height,
                width=req.width,
                num_frames=num_frames,
                frame_rate=req.frame_rate,
                images=images,
                enhance_prompt=req.enhance_prompt,
                tiling_config=AUTO_TILING,
            )
            result = pipeline_output_from_chunks(
                chunks, num_frames=resolved_frames, tiling_config=tiling_config)

            self.progress(0.9, "decoding + encoding mp4")
            n_chunks = get_video_chunks_number(result.num_frames, result.tiling_config)

            def counted(frames):
                done = 0
                for chunk in frames:
                    done += 1
                    self.progress(0.9 + 0.09 * done / max(n_chunks, 1),
                                  f"decoding + encoding mp4 · chunk {done}/{n_chunks}")
                    yield chunk

            out_dir = tempfile.mkdtemp(prefix="ltx25_")
            out_path = os.path.join(out_dir, "out.mp4")
            encode_video(
                video=counted(result.video),
                fps=req.frame_rate,
                audio=result.audio,
                output_path=out_path,
                video_chunks_number=n_chunks,
            )

        data = Path(out_path).read_bytes()
        os.remove(out_path)
        os.rmdir(out_dir)
        self.progress(1.0, "done")
        return GenerationResult(
            mp4=data, num_frames=result.num_frames, frame_rate=req.frame_rate,
            width=req.width, height=req.height, seconds=time.time() - t0)


class _StageProgress:
    """Per-denoise-step progress by wrapping the pipeline's ``DiffusionStage``.

    ``denoise_chunks`` hands the stage a fresh ``SimpleDenoiser`` per chunk; we
    wrap that denoiser so each step reports. Stage boundaries show up as
    ``step_index`` resetting to 0: pass 1 is stage 1 (8%..55%), pass 2 is stage 2
    (58%..88%).
    """

    def __init__(self, progress: ProgressCallback):
        self.progress = progress
        self.pass_no = 0
        self.last_ts = 0.0
        self.ema: dict[int, float] = {}

    def _on_step(self, step_index: int, total: int) -> None:
        now = time.time()
        if step_index == 0:
            self.pass_no += 1
        eta = ""
        if step_index > 0:
            dt = now - self.last_ts
            e = self.ema.get(self.pass_no)
            e = dt if e is None else 0.6 * e + 0.4 * dt
            self.ema[self.pass_no] = e
            eta = f" · ~{(total - step_index - 1) * e:.0f}s left"
        self.last_ts = now
        if self.pass_no == 1:
            lo, hi, label = 0.08, 0.55, "stage 1 (half res)"
        else:
            lo, hi, label = 0.58, 0.88, "stage 2 (2x refine)"
        self.progress(lo + (hi - lo) * (step_index + 1) / total,
                      f"generating · {label} · step {step_index + 1}/{total}{eta}")

    def patched(self, pipeline):
        from contextlib import contextmanager

        on_step = self._on_step

        class ReportingStage:
            def __init__(self, stage):
                self._stage = stage

            def __call__(self, denoiser, sigmas, *args, **kwargs):
                def reporting_denoiser(transformer, video_state, audio_state, sig, step_index):
                    on_step(step_index, max(1, len(sig) - 1))
                    return denoiser(transformer, video_state, audio_state, sig, step_index)
                return self._stage(reporting_denoiser, sigmas, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._stage, name)

        @contextmanager
        def ctx():
            original = pipeline.stage
            pipeline.stage = ReportingStage(original)
            try:
                yield
            finally:
                pipeline.stage = original

        return ctx()


# ---- CLI -----------------------------------------------------------------------

def _main() -> None:
    ap = argparse.ArgumentParser(description="LTX-2.5 t2v / i2v (single GPU)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--image", help="first-frame image for image-to-video")
    ap.add_argument("--image-strength", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--frames", type=int, default=121, help="0 = auto duration from prompt")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="ltx25_out.mp4")
    ap.add_argument("--enhance-prompt", action="store_true")
    ap.add_argument("--profile", choices=sorted(PROFILES),
                    help=f"launch profile (default: $LTX25_PROFILE or {DEFAULT_PROFILE}); "
                         "individual LTX25_* env vars still override its fields")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    def progress(p: float, msg: str) -> None:
        print(f"[{p * 100:5.1f}%] {msg}", flush=True)

    engine = LTX25Engine(progress=progress, config=LaunchConfig.from_env(profile=args.profile))
    t0 = time.time()
    engine.load()
    print(f"pipeline built in {time.time() - t0:.1f}s ({engine.config.describe()}, "
          f"effective transformer_offload={engine.transformer_offload})", flush=True)

    req = GenerationRequest(
        prompt=args.prompt, width=args.width, height=args.height,
        num_frames=None if args.frames == 0 else args.frames, frame_rate=args.fps,
        seed=args.seed, enhance_prompt=args.enhance_prompt,
        images=[ImageInput(args.image, 0, args.image_strength)] if args.image else [],
    )
    res = engine.generate(req)
    Path(args.out).write_bytes(res.mp4)
    print(f"wrote {args.out}: {res.width}x{res.height} {res.num_frames}f @ {res.frame_rate}fps "
          f"({len(res.mp4) / 1e6:.1f} MB) in {res.seconds:.1f}s", flush=True)


if __name__ == "__main__":
    _main()
