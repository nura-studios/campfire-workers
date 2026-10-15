# worker-ltx25

A Campfire worker for
[Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), built on the
`nura-campfire` SDK.
Text-to-video and image-to-video, sized for a **32 GB GPU** (RTX 5090). Output
is `video/mp4` with the synchronized audio track LTX 2.5 generates.

> **Model weights.** This repository contains no weights. On first launch the
> worker downloads [`Lightricks/LTX-2.5`](https://huggingface.co/Lightricks/LTX-2.5)
> (about 49 GB) from Hugging Face; the repository is gated, so accept its terms
> there and provide an `HF_TOKEN`. Those weights are distributed under their
> own license and terms, separate from this code; you are responsible for
> reviewing them and complying with their legal requirements, including any
> use restrictions, in your deployment.

```
worker-ltx25/
  pyproject.toml            nura-campfire, ltx-pipelines / ltx-core from the
                            LTX-2 repo, torch cu132
  src/ltx25/inference.py    LTX25Engine: weights, pipeline, generate(). No Campfire
                            imports; runnable on its own (python -m ltx25.inference)
  src/ltx25/worker.py       Ltx25Worker: request schema, file staging, progress,
                            catalog binding (lightricks/ltx25)
  Dockerfile                the whole worker as one image, kernels built in (no weights)
  wheels/                   the ltx-kernels NVFP4 wheel (sm_120a) for local runs; not tracked
  scripts/build_kernels_wheel.sh
  test_t2v.json, test_i2v.json   requests for the __main__ smoke test
```

One worker class, three **launch profiles** for the 22B distilled DiT, chosen
per deployment with the worker's `env:` (see [Launch profiles](#launch-profiles)):

| `LTX25_PROFILE` | DiT checkpoint | how it runs | quality | RAM |
|---|---|---|---|---|
| `nvfp4` (default) | NVFP4 pre-quantized, 18.7 GB | fully GPU-resident, FP4 GEMMs (Blackwell only) | visible degradation | ~19 GB (state-dict cache) |
| `bf16` | bf16, 42 GB | **block-streamed**: two transformer blocks on the GPU at a time | full | ~42 GB pinned (`cpu`) or ~5 GB (`disk`) |
| `fp8` | bf16, 42 GB, cast to fp8 at load | block-streamed | close to full | ~21 GB pinned (`cpu`) or ~5 GB (`disk`) |

## Request

`POST /infer` with an `Ltx25Job` (catalog model `lightricks/ltx25`):

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | Text prompt; LTX 2.5 also renders audio from it |
| `image` | – | First-frame image URL (or data URL): makes this image-to-video |
| `image_strength` | `1.0` | How strongly the first frame is held |
| `images` | `[]` | Keyframes: `{"image": …, "frame": 48, "strength": 0.8}` |
| `width`, `height` | `1280`, `704` | Multiples of 64, at most 1920x1088 |
| `num_frames` | `121` | Snapped to 8k+1, at most 241; `0` = the duration head picks from the prompt |
| `frame_rate` | `24.0` | 8 to 50 |
| `seed` | `0` | |
| `enhance_prompt` | `false` | Only with `LTX25_PROMPT_ENHANCER_ROOT` set on the worker |

```jsonc
{
  "prompt": "…",
  "image": {"url": "https://… or data:image/png;base64,…", "key": "sha-of-content"},
  "width": 1280, "height": 704, "num_frames": 121, "frame_rate": 24.0, "seed": 42
}
```

The result is the mp4 (`video/mp4`). Progress is reported per denoising step
and per decoded chunk. Resolution × frames is capped by a **video-token
budget** (`MAX_VIDEO_TOKENS` = 32640 = 1920x1088 × 121 frames, the validated
ceiling): the job schema rejects anything larger (e.g. 1920x1088 × 241) at
validation time instead of OOM-ing mid-job. `LTX25_MAX_VIDEO_TOKENS` overrides
it for bigger cards.

## Model stack

All from `Lightricks/LTX-2.5` (gated: the container needs `HF_TOKEN`),
downloaded into `HF_HOME` at warm-up:

| component | file | size |
|---|---|---|
| DiT (distilled, **NVFP4** pre-quantized) — `nvfp4` profile | `diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors` | 18.7 GB |
| DiT (distilled, bf16) — `bf16` / `fp8` profiles | `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 42.0 GB |
| text encoder (Gemma 4 12B + projections, bf16) | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | 26.3 GB |
| video VAE (conv) | `vae/ltx-2.5-video-vae-conv-bf16.safetensors` | 1.5 GB |
| audio VAE + vocoder | `vae/ltx-2.5-audio-vae-bf16.safetensors` | 0.4 GB |
| x2 latent spatial upscaler | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1.0 GB |
| duration head | `model_patches/ltx-2.5-duration-head-bf16.safetensors` | tiny |

Why NVFP4 and not the int8 files: the `*-comfy-int8-convrot.safetensors`
checkpoints are ComfyUI-only (their `comfy_quant` layout has no loader in
`ltx-pipelines`). NVFP4 is the quantized format the official `ltx-pipelines`
loads (`--quantization nvfp4-prequant`), and FP4 tensor cores are exactly what
Blackwell has. The text encoder has no NVFP4 variant, so it stays bf16.

Why block streaming for bf16: the 42 GB checkpoint cannot be resident on a
32 GB card, but `ltx-core`'s streaming loader (`OffloadMode.CPU` / `DISK`)
keeps only two transformer blocks on the GPU and prefetches the next ones from
pinned RAM or from the file, so the full-precision model runs at the cost of
PCIe / disk bandwidth per denoising step. Streaming fuses bf16 and `fp8-cast`
weights only; the NVFP4 checkpoint (companion `.weight_scale` keys) cannot be
streamed, so `nvfp4` is always resident.

Why the conv VAE: the diffusion VAE (`ltx-2.5-video-vae-bf16`) is the
higher-quality decoder but wants NATTEN (pinned to a specific torch build) or
falls back to slower Triton/eager neighborhood attention. Switch with
`LTX25_VIDEO_VAE=vae/ltx-2.5-video-vae-bf16.safetensors`.

## Launch profiles

`LTX25_PROFILE` sets coherent defaults for four knobs; each knob can still be
overridden individually with its own variable:

| profile | `LTX25_TRANSFORMER` | `LTX25_QUANTIZATION` | `LTX25_TRANSFORMER_OFFLOAD` | `LTX25_CACHE_WEIGHTS` |
|---|---|---|---|---|
| `nvfp4` | `…-distilled-transformer-nvfp4.safetensors` | `nvfp4-prequant` | `none` | `transformer` |
| `bf16` | `…-distilled-transformer-bf16.safetensors` | `none` | `auto` | `none` |
| `fp8` | `…-distilled-transformer-bf16.safetensors` | `fp8-cast` | `auto` | `none` |

`LTX25_TRANSFORMER_OFFLOAD` is the block-streaming switch for the DiT:

- `none` — build the whole DiT on the GPU (only fits the NVFP4 checkpoint);
- `cpu` — every transformer block is pre-loaded into its own pinned CPU buffer
  (42 GB for bf16, 21 GB for fp8) and streamed through a 2-slot GPU pool;
  needs that much RAM **free** while a stage runs (the buffers are released
  between stages and jobs);
- `disk` — a 2-slot pinned pool fed from the checkpoint file: ~5 GB RAM, but
  every denoising step re-reads the whole 42 GB, so it is bound by disk speed
  (NVMe: tens of seconds per stage; keep the HF cache on fast local storage);
- `auto` — `cpu` when `MemAvailable` ≥ pinned size + 8 GB, otherwise `disk`.
  Logged at pipeline build.

The profile is read from the environment when the engine starts, so one
image serves every profile; the worker's `env:` in `campfire.yaml`
picks it (see [Deploy to Campfire](#deploy-to-campfire)).

## Memory model (32 GB)

`ltx-pipelines` blocks build their model on each call and free it afterwards,
so the text encoder and the DiT are never resident together:

1. **prompt encode** — Gemma 4 bf16 (~26 GB) on the GPU, then freed;
2. **stage 1** — DiT at half resolution, 8 steps, then freed (`nvfp4`: ~19 GB
   resident; `bf16` / `fp8`: two streamed blocks + activations);
3. **upsample** — x2 latent upscaler;
4. **stage 2** — DiT again at full resolution, 4 steps, then freed;
5. **decode** — conv VAE + audio VAE, streamed into the mp4 encoder.

Env knobs (all read by `inference.py` into `LaunchConfig`):

| var | default | meaning |
|---|---|---|
| `LTX25_PROFILE` | `nvfp4` | `nvfp4` / `bf16` / `fp8`, see above |
| `LTX25_QUANTIZATION` | per profile | `nvfp4-prequant` (NVFP4 checkpoint) / `fp8-cast` / `none` (bf16 checkpoint) |
| `LTX25_TRANSFORMER_OFFLOAD` | per profile | DiT block streaming: `none` / `cpu` / `disk` / `auto` |
| `LTX25_CACHE_WEIGHTS` | per profile | keep the resident DiT state dict in CPU RAM (~19 GB) across its two builds and across jobs (`transformer`; ignored when streaming). `all` also pins Gemma/VAEs (~50 GB RAM); `none` re-reads from disk each build |
| `LTX25_TEXT_ENCODER_OFFLOAD` | `none` | `cpu` / `disk` stream Gemma layer-by-layer instead of holding 26 GB on the GPU |
| `LTX25_VIDEO_VAE`, `LTX25_TRANSFORMER`, … | see `inference.py` | per-component file overrides inside `LTX25_REPO` |
| `LTX25_LOCAL_DIR` | — | directory with the files at their repo-relative paths; skips the hub |
| `LTX25_PROMPT_ENHANCER_ROOT` | — | HF dir of a generative Gemma; enables `enhance_prompt` |
| `LTX25_WARMUP_GEN` | `0` | `1` runs a tiny generation at warm-up |
| `LTX25_MAX_VIDEO_TOKENS` | `32640` | stage-2 token budget the schema enforces |

## Measured on an RTX 5090 (local, torch 2.13+cu132)

| run | wall time | peak VRAM | notes |
|---|---|---|---|
| t2v 1280x704, 121 f (5 s) | 77 s | 27.9 GB | Gemma build+encode 45 s, DiT build 12 s, stage 1 5 s, stage 2 7 s, decode+mux 6 s |
| i2v 1280x704, 97 f (4 s), via the worker | 51 s | 28.1 GB | first frame reproduced, camera push-in as prompted |
| t2v 1920x1088, 121 f (schema max res) | 71 s | **31.7 GB** | works, ~1 GB headroom — this is the ceiling |
| t2v 1280x704, 241 f (10 s, schema max frames) | 69 s | 30.3 GB | |
| t2v 1280x704, auto duration (`num_frames=0`) | 43 s | — | duration head picked 2.94 s → 65 frames |
| **`fp8` profile**, t2v 768x448, 49 f | 80 s | 26.4 GB | block-streamed from pinned RAM (`auto` → `cpu`, 19.6 GB pinned); ~20 s per streamed DiT build |
| **`bf16` profile**, t2v 768x448, 49 f | 98 s | 27.6 GB | block-streamed from disk (`auto` → `disk` on a 47 GB RAM box); ~2.6 s/step at stage 2 |

Where the time goes: the generation itself is ~12 s of DiT work; the rest is
building models from page cache every call (26 GB Gemma dominates). The peak
VRAM is the Gemma phase, not the DiT, so output size barely moves the peak.
`LTX25_CACHE_WEIGHTS=all` keeps Gemma in RAM too (needs ~50 GB RAM) and
`LTX25_TEXT_ENCODER_OFFLOAD=cpu` trades the 26 GB VRAM peak for streaming.

## Dependencies & the kernel wheel

- `ltx-pipelines` / `ltx-core` from the official LTX-2 repo, pinned by git rev
  (the PyPI releases lag the 2.5 checkpoints).
- The upstream workspace pins the **torch cu132** index, which uv honours for
  git dependencies, so this worker runs torch 2.13.0+cu132 / torchvision
  0.28.0+cu132 / torchaudio 2.11.0+cu132 and the matching cuDNN override —
  exactly the stack upstream validates. The cu132 wheels bundle the CUDA
  runtime, so the image needs no CUDA base. Hosts need an NVIDIA driver
  **≥ 580** (CUDA 13).
- NVFP4 needs `ltx-kernels` (`nvfp4_cpp`: CUDA quantize + cuBLASLt FP4 GEMM),
  a source-built extension that upstream excludes from `uv sync`. The
  Dockerfile compiles it for **sm_120a** in a build stage (Ubuntu 22.04 +
  CUDA 13.2, as below) and installs it with the other dependencies, so the
  image builds from a clean checkout. It only loads on consumer Blackwell
  (RTX 50xx); datacenter Blackwell (B200, sm_100a) needs
  `--build-arg TORCH_CUDA_ARCH_LIST="12.0 10.0"`. The stage's `LTX_REV` and
  `TORCH_VERSION` build args must match `pyproject.toml` and the torch build
  uv installs; the build fails, saying so, when they do not.
- For a local `uv sync` the wheel is **prebuilt** into `wheels/`, which
  `pyproject.toml` points at with a relative `[tool.uv.sources]` path (a
  `{root:uri}` dependency would not work because uv locks it as an absolute
  host path). It is **not tracked in git** (20 MB binary; `wheels/*.whl` is
  ignored), so a fresh checkout must build it before `uv sync`. `uv.lock`
  pins its sha256, so a rebuild that does not reproduce the same bytes needs
  the `uv lock --refresh-package` step below.

Build the wheel with `scripts/build_kernels_wheel.sh` (needs Docker, no
GPU). It compiles inside `nvidia/cuda:13.2.1-runtime-ubuntu22.04` using the
pip CUDA 13.2 toolchain from the `kernels-build` dependency group, then checks
the `.so`'s glibc requirement and imports it in that image. **Do not build it
on the host**: a wheel built on Ubuntu 24.04 (glibc 2.39) needs `GLIBC_2.38`
and fails to import on older systems with the misleading "requires the
'nvfp4_cpp' extension" error.
After a rebuild: `uv lock --refresh-package ltx-kernels && uv sync --frozen`
(the lock pins the wheel's sha256; a plain `uv lock` keeps the stale hash).

The torch pin, the LTX-2 rev and the wheel move together: the extension links
the torch C++ ABI it was built against, and the script reads both pins from
`pyproject.toml` (and `uv.lock`, when there is one).

## Run locally

```bash
scripts/build_kernels_wheel.sh                        # once: wheels/ltx_kernels-*.whl (untracked)
uv sync
export HF_TOKEN=…                                     # gated repo

# engine only
uv run python -m ltx25.inference --prompt "a corgi surfing at sunset" --out t2v.mp4
uv run python -m ltx25.inference --prompt "the camera pushes in" --image frame.png --out i2v.mp4
uv run python -m ltx25.inference --profile bf16 --prompt "…" --out bf16.mp4   # or LTX25_PROFILE=bf16

# through the worker (warm_up + execute)
uv run python -m ltx25.worker test_t2v.json
uv run python -m ltx25.worker test_i2v.json frame.png   # inlines the image as the i2v first frame

# as Campfire runs it
uv run campfire-cli serve                              # http://127.0.0.1:7860
curl -s -X POST localhost:7860/infer -d @test_t2v.json -o out.mp4
```

## Deploy to Campfire

The worker ships as one Docker image with its code, dependencies and the NVFP4
kernels baked in, so nothing is installed at boot. Build from this directory:

```bash
docker build -t ltx25:latest .
```

The kernel stage and the dependencies are cached layers keyed on their pins
and `pyproject.toml`, so a code change rebuilds in seconds. Weights are
not in the image: the first boot downloads them (~49 GB, gated: `HF_TOKEN`)
into `HF_HOME=/root/.cache/huggingface`, so mount a shared volume there and
every container and every rebuild reuses the one copy. Then list it in
`campfire.yaml`, in a GPU worker group:

```yaml
workers:
  ltx25:
    image: ltx25:latest                    # or a registry tag you pushed
    env:
      HF_TOKEN: hf_xxx
      # DiT launch profile: nvfp4 (resident FP4, default) | bf16 | fp8 (block-streamed)
      # LTX25_PROFILE: bf16
      # LTX25_TRANSFORMER_OFFLOAD: cpu    # auto (default) | cpu (pinned RAM) | disk
    volumes:
      - hf-cache:/root/.cache/huggingface   # shared weights; never in the image

worker_groups:
  gpu0:
    docker:
      gpus: all
      # devices:                            # podman ignores `gpus`: pass the CDI device
      #   - nvidia.com/gpu=all
    workers:
      ltx25: {}
```

Rebuilding the tag redeploys: Campfire sees the new image ID within seconds
and rolls the container over. Set `docker.boot_timeout_seconds` above the
first download's duration on a cold cache.
