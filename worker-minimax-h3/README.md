# worker-minimax-h3

A Campfire worker for
[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), built on the
`nura-campfire` SDK. Text-to-video and keyframe-to-video: output is
`video/mp4` with the stereo soundtrack H3 generates in the same denoising loop
(speech, effects and score are all promptable).

> **Model weights.** This repository contains no weights. On first launch the
> worker downloads them from Hugging Face:
> [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) (about
> 42 GB, or 64 GB for the `bf16` profile) or, for the `diffusers-bf16`
> profile, [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
> (about 135 GB). Those weights are distributed under their own license and
> terms, separate from this code; you are responsible for reviewing them and
> complying with their legal requirements, including any use restrictions, in
> your deployment. MiniMax's H3 Community Licence in particular restricts
> where the model may be deployed and reaches the model's outputs; read it
> before deploying.

```
worker-minimax-h3/
  pyproject.toml                   nura-campfire, ComfyUI's runtime deps, diffusers 0.41, torch cu132
  Dockerfile                       the whole worker as one image, ComfyUI baked in (no weights)
  src/minimaxh3/comfy_env.py       headless ComfyUI: puts the checkout on sys.path, replicates the
                                   parts of its main.py an engine needs (allocator, DynamicVRAM)
  src/minimaxh3/inference.py       MiniMaxH3Engine (ComfyUI profiles) and create_engine(). No
                                   Campfire imports; runnable on its own (python -m minimaxh3.inference)
  src/minimaxh3/diffusers_engine.py  MiniMaxH3DiffusersEngine (the diffusers-bf16 profile)
  src/minimaxh3/worker.py          MiniMaxH3Worker: request schema, file staging, progress,
                                   catalog binding (nura/minimax-h3)
  test_t2v.json, test_i2v.json     requests for the __main__ smoke test
```

One worker class, three **launch profiles**, chosen per deployment with the
worker's `env:` (see [Launch profiles](#launch-profiles)):

| `MINIMAX_H3_PROFILE` | engine | DiT checkpoint | how it runs | GPU |
|---|---|---|---|---|
| `int8-convrot` (default) | ComfyUI | pruned fl2va, int8 + channel rotation, 21 GB | fully GPU-resident, INT8 tensor-core GEMMs; near-bf16 quality | 32 GB (RTX 5090) |
| `bf16` | ComfyUI | pruned fl2va, bf16, 40 GB | **streamed**: the loader keeps what fits on the GPU, the rest comes from host RAM every step | 32 GB (RTX 5090) |
| `diffusers-bf16` | diffusers | original `transformer/`, bf16, 61.7 GB | resident, with the 62 GB conditioner offloaded around it | 141 GB (H200) |

## Request

`POST /infer` with an `H3Job` (catalog model `nura/minimax-h3`):

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | The shots and the audio (dialogue, effects, music) in one block |
| `first_frame` | – | Keyframe image URL (or data URL) the clip starts from |
| `last_frame` | – | Keyframe the clip ends on; valid on its own |
| `num_frames` | `124` | 24 fps, snapped up to 17n+5: 124 (5.17 s) to 345 (14.375 s) |
| `width`, `height` | derived | Both or neither; multiples of 32, at most 1344x768 worth of pixels. Omitted: the model's canvas for the keyframe's aspect ratio, or 16:9 |
| `num_inference_steps` | `21` (`9` with turbo) | Sigma grid points including the terminal 0, so one fewer model evaluation |
| `turbo` | `false` | 8-step distilled LoRA: ~2.5x faster, slightly lower audio/motion quality. ComfyUI profiles only |
| `seed` | `42` | |

```jsonc
{
  "prompt": "…",
  "first_frame": {"url": "https://… or data:image/png;base64,…", "key": "sha-of-content"},
  "num_frames": 124, "width": 1344, "height": 768, "seed": 42
}
```

The result is the mp4 (`video/mp4`, H.264 + AAC stereo). Progress is reported
per denoising step.

Prompting: H3's audio follows the prompt. A bare visual prompt gives a vague
soundtrack; name the sounds and quote dialogue. The official guide is in the
model repo (`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`). Guidance is
distilled into the weights: there is no negative prompt or guidance scale.

## Why ComfyUI as the engine

The int8-convrot checkpoints only exist in ComfyUI's `comfy_quant` layout
(per-row INT8 with a Hadamard-style channel rotation per 256-wide group, so the
few outlier channels H3's last blocks lean on survive quantisation). The only
loader and the only INT8 kernels for that layout are ComfyUI's
(`comfy/ops.py`, `comfy/quant_ops.py`) and the `comfy-kitchen` package. So for
the 32 GB profiles this worker imports ComfyUI as a library and drives the
same node code the official MiniMax-H3 templates run:

- `MiniMaxH3ImageToVideo` for the prompt/keyframe conditioning and the
  video+audio latent pair (t2va and fl2va);
- `res_multistep` over the `simple` schedule with the model definition's flow
  shifts (video 12, audio 3), one forward per step;
- the video VAE and audio VAE decoders, muxed to mp4 through PyAV.

ComfyUI is not pip-installable (flat layout, no build backend), so the
Dockerfile clones it at the commit pinned in `comfy_env.py` into
`/opt/comfyui` (`MINIMAX_H3_COMFY_ROOT`). Outside the image, `comfy_env.py`
fetches that commit at warm-up into `comfyui/<rev>` next to the HF cache, or
uses an existing checkout named by `MINIMAX_H3_COMFY_ROOT`. ComfyUI's own
runtime dependencies are declared in `pyproject.toml`; the frontend, template
and docs packages are left out.

What the engine takes from ComfyUI's runtime:

- **DynamicVRAM** (`comfy-aimdo`): weights are mapped from the safetensors
  file and moved to the GPU on demand, with the loader deciding how much stays
  resident. This is what lets the 40 GB bf16 DiT run on 32 GB and what evicts
  the 15.7 GB conditioner before the DiT needs the card.
- **cudaMallocAsync** allocator, as ComfyUI selects on cu130+ torch.
- **comfy-kitchen** CUDA kernels: INT8 GEMMs for the int8-convrot DiT and VAE,
  NVFP4-AWQ GEMV for the text encoder, optional INT8 attention.

## Model stack

### ComfyUI profiles

All from [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3),
downloaded into `HF_HOME` at warm-up:

| component | file | size |
|---|---|---|
| DiT (fl2va, pruned, **int8-convrot**) — `int8-convrot` profile | `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 21.0 GB |
| DiT (fl2va, pruned, bf16) — `bf16` profile | `diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors` | 40.2 GB |
| text encoder (Qwen3-VL-32B, 50 layers, **NVFP4-AWQ**) | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB |
| video VAE (int8-convrot decoder) — `int8-convrot` profile | `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2.8 GB |
| video VAE (fp16) — `bf16` profile | `vae/minimax_h3_video_vae_fp16.safetensors` | 5.2 GB |
| audio VAE (fp32) | `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB |
| 8-step distilled LoRA (`turbo`) | `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 2.0 GB |

"Pruned" is packaging, not a smaller model: the time embedder and the
full-width adaLN linears are replaced by a shared 1025x8 curve basis
(`adaln_t_table`) that the DiT reads from the checkpoint. ComfyUI's docs say to
take the pruned build whenever a repository publishes both; the full builds
(66 GB bf16 / 34 GB int8) only matter for LoRAs distilled on them
(`MINIMAX_H3_PRUNED=0`).

Why NVFP4-AWQ for the text encoder on both profiles: the bf16 conditioner is
51.5 GB and the int8-convrot one 27 GB; neither fits a 32 GB card next to
anything. The 15.7 GB NVFP4-AWQ quant (what the official templates load; it
does not need Blackwell) runs resident. `MINIMAX_H3_TEXT_ENCODER` swaps it for
the int8 or bf16 file on bigger cards.

Why the fl2va checkpoint only: it serves both `t2va` (prompt) and `fl2va`
(prompt + first and/or last keyframe). `ref2va` (image / video / audio
references) is a separate transformer and is out of scope.

### diffusers profile

`diffusers-bf16` loads the original
[`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) through
diffusers' modular pipeline (`ModularPipeline`, `workflow="t2va"`): the
61.7 GB `transformer/` partition, which serves t2va and fl2va both, the
62.1 GB Qwen3-VL conditioner and the two VAEs, about 135 GB on disk. The
transformer and the conditioner never co-reside: a `ComponentsManager` with
auto CPU offload moves each onto the card as the pipeline reaches it, which is
why this needs a 141 GB H200 rather than an 80 GB card (peak ~135 GB VRAM at
1344x768) and about 120 GB of host RAM. `turbo` is not available: the LoRA
only exists in ComfyUI's format.

## Launch profiles

`MINIMAX_H3_PROFILE` picks the engine and, for the ComfyUI profiles, coherent
defaults for the DiT, the video VAE and the attention backend; each knob can
still be overridden individually:

| profile | `MINIMAX_H3_TRANSFORMER` | `MINIMAX_H3_VIDEO_VAE` | `MINIMAX_H3_ATTENTION` |
|---|---|---|---|
| `int8-convrot` | `…fl2va_pruned_int8_convrot.safetensors` | `…video_vae_int8_convrot.safetensors` | `pytorch` |
| `bf16` | `…fl2va_pruned_bf16.safetensors` | `…video_vae_fp16.safetensors` | `pytorch` |

`MINIMAX_H3_ATTENTION` is the ComfyUI profiles' dense attention backend:

- `pytorch` — exact SDPA (default on both profiles);
- `ck` — comfy-kitchen INT8 attention with channel rotation: roughly Sage
  Attention's speed (about 2x on long clips) at a small quality cost, and
  **bf16 only**: with the int8-convrot weights it crashes with an alignment
  error (ComfyUI issue #15529), so the engine rejects that combination.

The profile is read from the environment when the engine starts, so one
image serves every profile; the worker's `env:` in `campfire.yaml` picks it
(see [Deploy to Campfire](#deploy-to-campfire)). The deployment's catalog
`variant` is the profile name.

## Memory model

ComfyUI profiles (32 GB): ComfyUI's model manager owns the card. Per job:

1. **prompt encode** — the NVFP4-AWQ Qwen3-VL (15.7 GB) is loaded, encodes the
   prompt and the keyframes, and stays until something needs its room;
2. **keyframe encode** — video VAE encoder on each keyframe (fl2va only);
3. **sampling** — the DiT is loaded (evicting the conditioner): `int8-convrot`
   resident at 21 GB; `bf16` partially resident, the remainder streamed from
   host RAM each step. The DiT stays loaded between jobs, so the second job
   skips the load;
4. **decode** — video VAE, then audio VAE, then the mp4 mux.

`diffusers-bf16` (141 GB): the conditioner encodes, is offloaded to host RAM,
then the transformer samples, then the VAEs decode; the components manager
keeps `MINIMAX_H3_OFFLOAD_RESERVE` of VRAM free.

Env knobs:

| var | default | meaning |
|---|---|---|
| `MINIMAX_H3_PROFILE` | `int8-convrot` | `int8-convrot` / `bf16` / `diffusers-bf16`, see above |
| `MINIMAX_H3_REPO` | per engine | weights repository (id or path): `Comfy-Org/MiniMax-H3` or `MiniMaxAI/MiniMax-H3` |
| **ComfyUI profiles** | | |
| `MINIMAX_H3_TRANSFORMER`, `MINIMAX_H3_VIDEO_VAE` | per profile | per-component file overrides inside `MINIMAX_H3_REPO` |
| `MINIMAX_H3_TEXT_ENCODER` | `…qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `…_int8_convrot` (27 GB) or `…_bf16` (51.5 GB) for bigger cards |
| `MINIMAX_H3_AUDIO_VAE` | `…audio_vae_fp32.safetensors` | |
| `MINIMAX_H3_TURBO_LORA` | `…turbo_8step_v1.0_comfyui_bf16.safetensors` | empty disables `turbo` (jobs asking for it are rejected) |
| `MINIMAX_H3_PRUNED` | `1` | `0` = the full (unpruned) DiT build; for LoRAs distilled on it |
| `MINIMAX_H3_ATTENTION` | per profile | `pytorch` / `ck` (bf16 only) |
| `MINIMAX_H3_RESERVE_VRAM_GB` | ComfyUI default (0.4) | VRAM kept free for other users of the card |
| `MINIMAX_H3_DYNAMIC_VRAM` | `auto` | ComfyUI DynamicVRAM loader: `auto` (on, except under WSL2) / `1` / `0`; see [Loader caveats](#loader-caveats) |
| `MINIMAX_H3_LOCAL_DIR` | — | directory with the files at their repo-relative paths; skips the hub |
| `MINIMAX_H3_COMFY_ROOT` | `/opt/comfyui` in the image | ComfyUI checkout to use instead of fetching one |
| `MINIMAX_H3_COMFY_REV` | pinned in `comfy_env.py` | ComfyUI commit to fetch when there is no checkout |
| **`diffusers-bf16`** | | |
| `MINIMAX_H3_DIFFUSERS_ATTENTION` | `_flash_3_hub` | diffusers attention backend; flash-attention 3 from the hub (Hopper). `native` = SDPA, which is also the fallback |
| `MINIMAX_H3_OFFLOAD_RESERVE` | `12GB` | VRAM the components manager keeps free |
| **all** | | |
| `MINIMAX_H3_WARMUP_GEN` | `0` | `1` runs a tiny generation at warm-up (fills the GPU before the first job) |

## Measured

ComfyUI profiles on an RTX 5090 (torch 2.13+cu132, ComfyUI 2472a20b), with
the **legacy loader** (the test machine is WSL2, where DynamicVRAM does not
work, see below; native Linux gets the dynamic loader, which should only be
faster for `bf16`). Times are end to end for one job after warm-up, including
the model loads the job triggers.

| run | wall time | sampling | peak VRAM | notes |
|---|---|---|---|---|
| `int8-convrot`, t2va 1344x768, 124 f (5.2 s), 20 steps | 314 s | 13.3 s/step | 23.4 GB | conditioner 15.0 GB loaded in 9 s, then evicted; DiT 20.0 GB resident, loaded in 21 s |
| `int8-convrot`, fl2va 768x768, 124 f, **turbo** 8 steps, via the worker | 91 s | — | — | first frame reproduced at 29.7 dB PSNR against the keyframe |
| `bf16`, t2va 1344x768, 124 f, 20 steps | 528 s | 18.5 s/step | 26.5 GB | DiT loaded partially: 21.4 GB resident, 17.0 GB offloaded and cast per step; load took 2 min on a 47 GB-RAM box |

Same seed, same prompt: the two profiles give the same shots and timing, with
the int8 frames differing from bf16 in texture detail (17–25 dB PSNR between
them, i.e. a different realisation, not a degraded one). Audio is stereo AAC at
32 kHz, 5.17 s for 124 frames.

Where the time goes: the sampler. At 1344x768 x 124 frames the packed sequence
is ~11k video tokens plus audio and text; SDPA attention dominates the step.
`MINIMAX_H3_ATTENTION=ck` (bf16 only) is the lever ComfyUI's docs give for
roughly halving that.

The same diffusers pipeline as `diffusers-bf16`, on one H200 (960x544, 124
frames, 24 steps): 149 s end to end, 2.23 s/step, peak 133.3 GB VRAM and
116 GB host RAM; 1344x768 is 6.35 s/step and peaks at 135.2 GB. Frame 0 lands
at 30.9 dB against the first keyframe. Those numbers predate this worker; the
`diffusers-bf16` profile itself has not been run.

### Loader caveats

- **DynamicVRAM vs legacy**: `comfy_env.py` enables ComfyUI's DynamicVRAM
  (`comfy-aimdo`) by default. It maps weights into VRAM on demand through CUDA
  virtual-memory mappings, keeps the safetensors mmap'd (no RAM copy) and pages
  the DiT in and out as the conditioner and VAEs need room. Under **WSL2** the
  mappings fail with "VRAM Allocation failed" (model-vbar.c) once two models
  compete for the card, so `auto` turns it off there and falls back to
  ComfyUI's legacy loader: full load when the model fits, otherwise partial
  load with the remaining layers cast from RAM each step.
  `MINIMAX_H3_DYNAMIC_VRAM=1` forces it on, `0` off.
- **Host RAM with the legacy loader**: it copies state dicts into RAM, so the
  `bf16` profile wants ~40 GB for the DiT plus 15 GB for the conditioner; a
  47 GB box pages. The dynamic loader keeps them mmap'd. 64 GB of RAM is
  comfortable for `int8-convrot`, 96 GB for `bf16` on the legacy path.

## Dependencies

- torch 2.13.0+cu132 / torchvision 0.28.0+cu132 from the `pytorch-cu132`
  index; hosts need an NVIDIA driver ≥ 580 (CUDA 13). Two reasons it has to be
  CUDA 13: ComfyUI requires a cu130+ torch on 20-series and newer GPUs, and
  `comfy-kitchen`'s GEMM kernels dlopen `libcublasLt.so.13`.
- `comfy-kitchen==0.2.37` and `comfy-aimdo==0.5.5`, pinned to what the pinned
  ComfyUI rev lists in its `requirements.txt`; move the three together (and
  `COMFY_REV` in the Dockerfile with `comfy_env.py`: the build fails when they
  differ).
- `diffusers==0.41.0` for `diffusers-bf16`, with `kernels` for its
  flash-attention 3 backend.
- No torchaudio: neither engine's audio path imports it, and the cu132 build
  only exists on PyTorch's pre-release index.
- `nvidia-cudnn-cu13==9.24.0.43` override: torch's pinned 9.20 lacks a
  sub-library and fails at the first SDPA.

## Run locally

```bash
uv sync

# engine only (downloads ~42 GB on the first run; the bf16 profile another 45 GB)
uv run python -m minimaxh3.inference --prompt "a corgi surfing at sunset, waves crashing, gulls" --out t2v.mp4
uv run python -m minimaxh3.inference --prompt "the camera pushes in" --first-frame frame.png --turbo --out i2v.mp4
uv run python -m minimaxh3.inference --profile bf16 --prompt "…" --out bf16.mp4   # or MINIMAX_H3_PROFILE=bf16

# through the worker (warm_up + execute)
uv run python -m minimaxh3.worker test_t2v.json
uv run python -m minimaxh3.worker test_i2v.json frame.png   # inlines the image as the first keyframe

# as Campfire runs it
uv run campfire-cli serve                                   # http://127.0.0.1:7860
curl -s -X POST localhost:7860/infer -d @test_t2v.json -o out.mp4
```

`MINIMAX_H3_COMFY_ROOT=/path/to/ComfyUI` reuses a local checkout instead of
fetching one into `~/.cache/comfyui/<rev>`.

## Deploy to Campfire

The worker ships as one Docker image with its code, dependencies and ComfyUI
baked in, so nothing is installed at boot. Build from this directory:

```bash
docker build -t minimax-h3:latest .
```

The ComfyUI checkout and the dependencies are cached layers keyed on the
pinned rev and `pyproject.toml`, so a code change rebuilds in seconds. Weights
are not in the image: the first boot downloads them into
`HF_HOME=/root/.cache/huggingface`, so mount a shared volume there and every
container and every rebuild reuses the one copy. Then list it in
`campfire.yaml`, in a GPU worker group:

```yaml
workers:
  minimax-h3:
    image: minimax-h3:latest              # or a registry tag you pushed
    env:
      # MINIMAX_H3_PROFILE: bf16          # int8-convrot (default) | bf16 | diffusers-bf16
    volumes:
      - hf-cache:/root/.cache/huggingface   # shared weights; never in the image

worker_groups:
  gpu0:
    docker:
      gpus: all
      # devices:                            # podman ignores `gpus`: pass the CDI device
      #   - nvidia.com/gpu=all
    workers:
      minimax-h3: {}
```

Rebuilding the tag redeploys: Campfire sees the new image ID within seconds
and rolls the container over. Set `docker.boot_timeout_seconds` above the
first download's duration on a cold cache.
