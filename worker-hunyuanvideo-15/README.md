# worker-hunyuanvideo-15

A Campfire worker for
[HunyuanVideo 1.5](https://huggingface.co/tencent/HunyuanVideo-1.5), built on
the `nura-campfire` SDK. Text-to-video and image-to-video, 480p or 720p, up
to 5 s at 24 fps; output is `video/mp4` (H.264, no audio). Each deployment
chooses the DiT's quantisation (`F16`, `Q8_0`, `Q6_K` or `Q4_K_M`) and a
profile: `standard`, `cfg_distilled`, or `fast` (480p: LightX2V 4-step t2v and
step-distilled i2v). An optional super-resolution stage takes 480p to 720p, or
720p to 1080p.

> **Model weights.** This repository contains no weights. On first launch the
> worker downloads them from Hugging Face:
> [`Comfy-Org/Hunyuan-Video-1.5`](https://huggingface.co/Comfy-Org/Hunyuan-Video-1.5)
> (text encoders, VAE, SigLIP, the fp16 DiTs for `F16`, the `fast`
> profile's LightX2V LoRA and step-distilled DiT, and the super-resolution
> DiTs and latent upsamplers) and, for the GGUF quants, the
> community conversions `jayn7/HunyuanVideo-1.5_{T2V,I2V}_{480p,720p}-GGUF`.
> Those weights are distributed under the **Tencent Hunyuan Community
> License**, separate from this code. You are responsible for reviewing it
> and following it in your deployment. Among other things, it does not
> license use in the EU, the UK or South Korea.

```
worker-hunyuanvideo-15/
  pyproject.toml                 nura-campfire, ComfyUI's runtime deps, gguf, SageAttention, torch cu132
  Dockerfile                     the whole worker as one image: SageAttention built for sm_120,
                                 ComfyUI + ComfyUI-GGUF baked in (no weights)
  scripts/build_sage_wheel.sh    the SageAttention wheel for local `uv sync` (runs the Dockerfile stage)
  src/hunyuanvideo15/comfy_env.py   headless ComfyUI + ComfyUI-GGUF at pinned revs
  src/hunyuanvideo15/inference.py   HunyuanVideo15Engine and LaunchConfig. No Campfire imports;
                                 runnable on its own (python -m hunyuanvideo15.inference)
  src/hunyuanvideo15/worker.py      HunyuanVideo15Worker: request schema, file staging, catalog
                                 binding (tencent/hunyuanvideo-1.5)
  test_t2v.json, test_i2v.json   requests for the __main__ smoke test
```

## Quantisation

`HYV15_QUANT` picks the DiT file. The rest of the stack is the same for every
quant.

| `HYV15_QUANT` | DiT file (per task) | size | loader |
|---|---|---|---|
| `F16` | Comfy-Org `hunyuanvideo1.5_<res>_<task>_fp16.safetensors` | 16.7 GB | ComfyUI native |
| `Q8_0` (default) | jayn7 `hunyuanvideo1.5_<res>_<task>-Q8_0.gguf` | 9.0 GB | ComfyUI-GGUF |
| `Q6_K` | jayn7 `…-Q6_K.gguf` | 7.0 GB | ComfyUI-GGUF |
| `Q4_K_M` | jayn7 `…-Q4_K_M.gguf` | 5.1 GB | ComfyUI-GGUF |

Notes:

- **Why `F16` isn't a GGUF.** Nobody publishes an F16 GGUF of HunyuanVideo
  1.5. The GGUFs were converted from the Comfy-Org fp16 safetensors, so `F16`
  loads those directly: the same weights, without GGUF's per-layer
  dequantisation step.
- **Mixed quants.** The GGUFs are mixed-precision, as llama.cpp's K-quant
  recipes are. In `Q4_K_M`, for example, the QKV projections are Q5_K, and
  norms, biases and the small embedders stay F16.
- **What a lower quant saves.** The weights stay quantised in VRAM and are
  dequantised per layer during the forward pass. A lower quant saves VRAM,
  host RAM and download size, but not compute. Each step costs about the
  same, or slightly more because of the dequantisation.
- **Choosing a quant.** On a 32 GB card the fp8 text encoder (9.4 GB) and
  even the F16 DiT fit next to each other. There, the quant is a quality
  versus footprint choice. `Q8_0` is generally near-lossless for DiTs, and
  `Q4_K_M` is for 16 GB cards. This worker's own comparison is still to be
  done (see [Measured](#measured)).

## Profiles

`HYV15_PROFILE` picks which checkpoint serves each task and the sampling
defaults it was distilled or tuned for. A request can still override steps,
guidance and shift.

| `HYV15_PROFILE` | t2v | i2v | steps · cfg · shift |
|---|---|---|---|
| `standard` (default) | base DiT | base DiT | 20 · 6 · 5 at 480p (9 t2v / 7 i2v at 720p) |
| `cfg_distilled` | cfg-distilled DiT (480p only; 720p t2v stays on base) | cfg-distilled DiT | 20 · 1 · as `standard` |
| `fast` (480p only) | base DiT + LightX2V 4-step LoRA (rank 32, 0.3 GB) | Tencent's step-distilled DiT | t2v 4 · 1 · 9; i2v 8 · 1 · 7 |

- **LightX2V t2v.** LightX2V distilled the 480p t2v DiT to 4 steps without
  CFG. Comfy-Org publishes it as a LoRA over the base model, so it composes
  with every quant. On a GGUF it is applied per layer after dequantisation;
  on `F16` it is merged as the weights load.
- **Step-distilled i2v.** Tencent recommends 8 or 12 steps, at guidance 1 and
  shift 7. Pass `num_inference_steps: 12` for its higher-quality setting.
  Nobody publishes a GGUF of it, so with `Q8_0` / `Q6_K` / `Q4_K_M` it loads
  Comfy-Org's **fp8-scaled** file (8.3 GB) instead. With `F16` it loads the
  fp16 file (16.7 GB).
- `fast` is 480p only because both checkpoints are 480p only.

## Super-resolution

`HYV15_SR=1` adds Tencent's second stage to a deployment. Requests then opt in
with `upscale: true`.

| Deployment tier | Output | SR DiT (step-distilled) | Latent upsampler | Steps |
|---|---|---|---|---|
| `480p` | 720p (848x480 → 1280x720) | `hunyuanvideo1.5_720p_sr_distilled` | `…latent_upsampler_720p` (0.1 GB) | 6 |
| `720p` | 1080p (1280x720 → 1904x1072) | `hunyuanvideo1.5_1080p_sr_distilled` | `…latent_upsampler_1080p` (0.2 GB) | 8 |

How it runs:

1. **Resize the latent.** The stage-1 latent is resized bilinearly to the
   output canvas and refined by the latent upsampler.
2. **Generate with the SR DiT.** The SR DiT runs at guidance 1 and shift 2. It
   is conditioned on that latent after noise augmentation of 0.7, and on the
   first frame for i2v.
3. **Drop the low-resolution conditioning below σ 0.7.** Tencent's SR
   pipeline does this, and ComfyUI's template does it with `SplitSigmas`. The
   worker samples the two sigma ranges back to back.
4. **Decode in tiles.**

Details:

- **Output canvas.** The output canvas is the bucket Tencent's `BucketMap`
  picks for the stage-1 aspect ratio.
- **SR DiT precision.** Nobody publishes a GGUF of the SR DiTs, so
  `HYV15_SR_PRECISION` picks between the fp16 (16.7 GB) and fp8-scaled
  (8.3 GB) files. `auto` uses fp16, except fp8 with `Q4_K_M`. In testing, fp8
  was visibly harsher.
- **Known limitation: invented texture.** In regions the stage-1 video has
  motion-blurred, the 720p SR model tends to invent crunchy, high-contrast
  texture. Glass façades are a good example. Sharp regions do gain real
  detail.
  - Not caused by fp8. fp16 reduces the effect but doesn't remove it.
  - Not caused by the distilled base. A `standard` base shows it too.
  - Not caused by dropping the conditioning below σ 0.7. Keeping it shows it
    too.
  - The 720p → 1080p stage looked clean in the one 33-frame test.
- **Loading and memory.** The SR DiT is built on the first `upscale` request.
  ComfyUI swaps it with the stage-1 DiT on the card.
- **Profiles.** SR works with every profile. `fast` at 480p plus SR gives
  720p output in a few distilled steps per stage.

## Request

`POST /infer` with a `HunyuanVideo15Job` (catalog model `tencent/hunyuanvideo-1.5`):

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | Subject, motion, camera, lighting; quoted text renders as on-screen text |
| `negative_prompt` | `""` | Used when `guidance_scale` > 1 |
| `first_frame` | – | Image URL (or data URL): makes it image-to-video |
| `num_frames` | `121` | 24 fps, snapped up to 4k+1, 33..121 (121 = 5 s) |
| `width`, `height` | tier canvas | Both or neither; multiples of 16, at most the tier's pixels. Omitted: 1280x720 / 848x480, or the first frame's aspect ratio at that area |
| `num_inference_steps` | per profile | 20 (ComfyUI's template default; the HunyuanVideo team uses 50); `fast`: 4 t2v, 8 i2v |
| `guidance_scale` | per profile | 6; 1 on cfg- and step-distilled models. 1 skips the unconditional pass |
| `flow_shift` | per profile | 5 at 480p; 9 for 720p t2v, 7 for 720p i2v (the model card's values); `fast`: 9 t2v, 7 i2v |
| `upscale` | `false` | Super-resolution stage: 480p → 720p, 720p → 1080p. Needs `HYV15_SR=1` |
| `seed` | `42` | |

## Pipeline

ComfyUI is the engine. It has the HunyuanVideo 1.5 model code, and the GGUFs
use ComfyUI's key layout (`double_blocks.N.img_attn_qkv`, arch `hyvid`), not
diffusers'. diffusers 0.41 has the pipeline but cannot load a single-file or
GGUF HunyuanVideo 1.5 transformer. The engine drives the same nodes as the
official `video_hunyuan_video_1.5_720p_{t2v,i2v}` templates:

1. **Prompt encode.** Qwen2.5-VL-7B (fp8 scaled, 9.4 GB) plus the glyph
   ByT5 (`CLIPType.HUNYUAN_VIDEO_15`). This runs for both the positive and
   the negative prompt.
2. **i2v only.** SigLIP-so400m/384 encodes the first frame (center crop).
   The VAE encodes it into the concat latent (`HunyuanVideo15ImageToVideo`).
3. **Sampling.** The `ModelSamplingSD3` shift, then `CFGGuider` with Euler
   over the `simple` schedule. At guidance 1, ComfyUI skips the
   unconditional pass. Attention runs on **SageAttention 2.2** (INT8 QK,
   FP8 PV) when it is installed. ComfyUI falls back to SDPA for any call that
   has an attention mask, which only padded text batches do.
4. **Decode.** The VAE decodes the frames (ComfyUI falls back to tiled
   decoding when it estimates an OOM). PyAV then muxes the mp4.

The t2v and i2v checkpoints are separate DiTs. The worker builds the first
enabled one at warm-up and the other on its first job. ComfyUI's model
manager decides what stays on the card. `HYV15_TASKS=t2v` (or `i2v`)
downloads and serves only one.

## Env knobs

| var | default | meaning |
|---|---|---|
| `HYV15_QUANT` | `Q8_0` | `F16` / `Q8_0` / `Q6_K` / `Q4_K_M` |
| `HYV15_RESOLUTION` | `720p` | `480p` / `720p`. Each tier is a different checkpoint, trained at that resolution |
| `HYV15_TASKS` | `t2v,i2v` | Which DiTs to serve. Requests for a disabled task fail |
| `HYV15_PROFILE` | `standard` | `standard` / `cfg_distilled` / `fast`, see [Profiles](#profiles) |
| `HYV15_SR` | `0` | `1`: download and serve the super-resolution stage (`upscale` requests) |
| `HYV15_SR_PRECISION` | `auto` | SR DiT file: `fp16` / `fp8` / `auto` (fp16, except fp8 with `Q4_K_M`) |
| `HYV15_SR_TRANSFORMER` | – | Local `.safetensors` overriding the SR DiT |
| `HYV15_ATTENTION` | `auto` | `sage` (fail if SageAttention doesn't import) / `sdpa` / `auto` (sage when installed) |
| `HYV15_TRANSFORMER_T2V`, `HYV15_TRANSFORMER_I2V` | – | Local `.gguf` / `.safetensors` overriding a task's DiT. The profile's LoRA and sampling defaults still apply |
| `HYV15_TEXT_ENCODER` | `…qwen_2.5_vl_7b_fp8_scaled.safetensors` | `split_files/text_encoders/qwen_2.5_vl_7b.safetensors` (bf16, 16.6 GB) or an absolute path |
| `HYV15_RESERVE_VRAM_GB` | ComfyUI default | VRAM ComfyUI keeps free |
| `HYV15_DYNAMIC_VRAM` | `auto` | ComfyUI DynamicVRAM. `auto` = off for GGUF quants (ComfyUI-GGUF's patcher is the legacy one) and under WSL2. `1` only with `F16` |
| `HYV15_COMFY_ROOT`, `HYV15_GGUF_ROOT` | `/opt/comfyui` in the image | Checkouts to use instead of fetching the pinned revs |

The deployment's catalog `variant` is `<resolution>-<quant>-<profile>`, for
example `720p-Q8_0-standard` or `480p-Q8_0-fast`.

## Measured

RTX 5090 (32 GB), WSL2, torch 2.13+cu132, ComfyUI 2472a20b. Each case is one
run with seed 42 and a warm weight cache. Times are for `generate()` (prompt
encode through mp4) and exclude model building.

480p, 848x480, 121 frames (5 s), `Q8_0`:

| Case | Steps · cfg | SDPA | SageAttention | Peak VRAM |
|---|---|---|---|---|
| t2v `standard` | 20 · 6 | 316 s | **165 s** | 25.7 GB |
| t2v `fast` (LightX2V LoRA) | 4 · 1 | 46 s | **31 s** | 25.7 GB |
| i2v `standard` | 20 · 6 | 305 s | **170 s** | 25.0 GB |
| i2v `fast` (step-distilled, fp8) | 8 · 1 | 72 s | **44 s** | 25.1 GB |

Notes on the table:

- **SageAttention.** It cuts sampling time about 1.9x. Its outputs are
  visually indistinguishable from SDPA's.
- **`fast` profile.** `fast` matches the composition of `standard` and is
  cleaner at these step counts. `standard` at 20 steps (not Tencent's 50)
  streaks more.
- **Peak VRAM.** Peak VRAM includes the resident fp8 text encoder.

Quants, 480p t2v `standard`, 33 frames, 20 steps, SDPA:

| Quant | Generate | Sampling | Peak VRAM | Output vs F16 |
|---|---|---|---|---|
| `F16` | 48 s | 41 s | 24.7 GB | reference |
| `Q8_0` | 48 s | 44 s | 25.4 GB | near-identical |
| `Q6_K` | 56 s | 52 s | 24.3 GB | near-identical |
| `Q4_K_M` | 53 s | 49 s | 22.3 GB | coherent, but a visibly different scene |

As expected, the K-quants are slower than `F16` (dequantisation) and save
memory rather than time.

Super-resolution, SageAttention:

| Case | Output | Generate | Peak VRAM |
|---|---|---|---|
| 480p t2v `fast` + SR (fp8) | 1280x720, 121 f | 149 s (base ≈ 20 s, SR 6 steps ≈ 90 s) | 19.0 GB |
| 480p i2v `fast` + SR (fp8) | 1280x720, 121 f | 157 s | – |
| 480p i2v `fast` + SR (fp16) | 1280x720, 121 f | 168 s | – |
| 480p t2v `standard` + SR (fp8) | 1280x720, 121 f | 279 s | 19.1 GB |
| 720p t2v `standard` + SR (fp8) | 1904x1072, 33 f | 171 s (base 87 s) | 23.3 GB |

Not measured yet: 720p at 121 frames, 1080p SR at 121 frames, the
`cfg_distilled` profile, and DynamicVRAM with `F16`.

## Run locally

```bash
scripts/build_sage_wheel.sh      # once: the SageAttention wheel into wheels/ (needs Docker)
uv sync

# engine only
uv run python -m hunyuanvideo15.inference --prompt "a paper airplane gliding between skyscrapers" --out t2v.mp4
uv run python -m hunyuanvideo15.inference --prompt "the camera pushes in" --image frame.png --out i2v.mp4
HYV15_RESOLUTION=480p uv run python -m hunyuanvideo15.inference --quant Q4_K_M --prompt "…" --frames 33
HYV15_RESOLUTION=480p uv run python -m hunyuanvideo15.inference --profile fast --prompt "…"
HYV15_RESOLUTION=480p uv run python -m hunyuanvideo15.inference --profile fast --upscale --prompt "…"   # 720p out

# through the worker (warm_up + execute)
uv run python -m hunyuanvideo15.worker test_t2v.json
uv run python -m hunyuanvideo15.worker test_i2v.json frame.png

# as Campfire runs it
uv run campfire-cli serve
curl -s -X POST localhost:7860/infer -d @test_t2v.json -o out.mp4
```

Outside the image, the pinned ComfyUI and ComfyUI-GGUF are fetched into
`~/.cache/comfyui/<rev>` and `~/.cache/comfyui-gguf/<rev>` (beside `HF_HOME`)
on first use.

## Deploy to Campfire

```bash
docker buildx build --load -t worker-hunyuanvideo-15:latest .
```

```yaml
workers:
  hunyuanvideo-15:
    image: worker-hunyuanvideo-15:latest
    pull_policy: never
    description: HunyuanVideo 1.5, 720p, Q8_0
    env:
      HYV15_QUANT: Q8_0                     # F16 | Q8_0 | Q6_K | Q4_K_M
      HYV15_RESOLUTION: 720p                # 480p | 720p
      HYV15_PROFILE: standard               # standard | cfg_distilled | fast (480p)
      HYV15_SR: "1"                         # optional: `upscale` requests (720p -> 1080p here)
    volumes:
      - hf-cache:/root/.cache/huggingface   # Q8_0: ~22 GB for one task, +9 GB for the other; never in the image

worker_groups:
  gpu0:
    workers:
      hunyuanvideo-15: {}
```

To offer two quants or tiers, list the image twice under different worker
names with different `env:`. Each one becomes its own catalog variant.
