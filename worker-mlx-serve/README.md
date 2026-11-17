# mlx-serve-campfire

Image and video models on Apple Silicon, as a Campfire worker
(`MlxServeWorker`). The worker runs no model itself: it forwards each job to
[MLX-Serve](https://github.com/ddalcu/mlx-serve), which must already be
installed and running on this Mac (default `http://127.0.0.1:11234`), with the
model downloaded.

One project serves every model. `MLX_SERVE_MODEL` names the MLX-Serve model,
and the worker offers the options that model takes and no others: FLUX.2 klein
gets quality presets, edits and LoRAs; Mage-Flow Turbo, which runs a fixed 4
steps, gets a prompt, a size and a seed.

## Configuration

| env | |
|---|---|
| `MLX_SERVE_MODEL` | Required. The model's id in MLX-Serve (`curl -s localhost:11234/v1/models`), e.g. `krea/Krea-2-Turbo`. |
| `MLX_SERVE_PROFILE` | The profile (table below), for a model id the worker cannot place by name. |
| `MLX_SERVE_URL` | Where MLX-Serve listens. Default `http://127.0.0.1:11234`. |
| `MLX_SERVE_API_KEY` | Bearer token, for a server started with `--api-key`. |
| `MLX_SERVE_LORA_DIR` | A folder of `.safetensors` LoRAs to offer on models that take them. Jobs pick one by file name, never by path. |
| `MLX_SERVE_PRELOAD` | `1` loads the model when the worker starts instead of on its first job. |
| `MLX_SERVE_STALL_TIMEOUT` | Seconds MLX-Serve may stay silent mid-job (a model load sends nothing). Default 1800. |

`ffmpeg` must be on `PATH` for the video models: MLX-Serve returns raw frames
and PCM, and the worker encodes them to H.264/AAC MP4.

## Profiles

The profile is read off the model id. Each has its own catalog id
(`mlx-serve/<profile>`), because each has its own request schema.

| profile | matches ids like | quality (steps) | also takes |
|---|---|---|---|
| `flux2` | `mlx-community/flux2-klein-4b-4bit` | 4 / 8 / 12 / 20 | edit (4 images), variation, conditioning weights, LoRAs; sides ≤ 1536, multiples of 32 |
| `flux2-base` | `mflux/flux2-klein-9b-base-q4` | 20 / 30 / 40 / 50 | the same, plus guidance and a negative prompt |
| `krea-2` | `krea/Krea-2-Turbo` | 6 / 8 / 12 / 16 | variation, conditioning weights |
| `mage-flow` | `microsoft/Mage-Flow-Turbo` | fixed 4 | nothing: prompt, size, seed |
| `mage-flow-edit` | `…/Mage-Flow-Edit…` | fixed 4 | edit (4 images) |
| `qwen-image` | `mlx-community/Qwen-Image-2.1-4bit` | 20 / 30 / 40 / 50 | edit (10 images), variation, guidance, negative prompt, `transparent`, `ref_resolution` |
| `moss-image` | `mlx-community/MOSS-Image-SFT-bf16` | 20 / 30 / 40 / 50 | guidance (default 3), negative prompt; the prompt may be a layout JSON |
| `ltx` | `dgrauet/ltx-2.3-mlx-q4` | 8 / 8 / 30 / 15, with the pipeline | first/last frame, audio-to-video, `pipeline_mode`, `cfg_scale`, `stg_scale`, `refine_steps` |
| `ltx-2.5` | `ddalcu/LTX-2.5-MLX-Serve-8bit` | the same | the same, plus `decoder: diffusion` |
| `minimax-h3` | `ddalcu/MiniMax-H3-MLX-Serve-4bit` | 16 / 30 / 30 / 50 | first/last frame, `turbo`, `chain_windows`, `best` |
| `minimax-h3-ref2va` | `ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit` | 16 / 30 / 30 / 50 | reference images (9), videos (3) and audio (3), 12 in all; `ref_image_size`, `best` |
| `fasth3-omni` | `ddalcu/FastH3-Omni-MLX-Serve-8bit` | fixed 8 | reference images, videos and audio; `ref_image_size` |

`quality` is `fast`, `good`, `quality` or `super`; `steps` overrides it. For
LTX, `quality` and `super` also select the two-stage pipelines and their
guidance, as in MLX-Serve's own UI. Every profile takes `prompt` and `seed`;
images take `width`/`height`, videos `width`/`height` and `frames` or
`seconds` (rounded up to a length the model decodes: 8k+9 for LTX, 17k+5 for
H3). The seed used comes back in the `X-MLX-Serve-Seed` header.

The exact schema of a profile:

```bash
MLX_SERVE_MODEL=krea/Krea-2-Turbo uv run campfire-cli meta | jq '.metadata.job_schema | fromjson'
```

Reference videos are given as ordinary video files (`reference_videos:
[{url, silent}]`). MLX-Serve decodes no video itself and takes a clip as a
list of frames, so the worker samples each one the way MLX-Serve's own UI
does: 24 fps, no longer than the clip being generated, longest side at most
1024, JPEG, with the soundtrack as WAV unless `silent`. A whole request is
capped at 60 MiB, which a few long clips can reach; the job then fails saying
so.

Not exposed: LoRAs on anything but FLUX.2. To add a model, add a spec to `IMAGE_SPECS` or `VIDEO_SPECS` in
[`profiles.py`](src/mlx_serve_campfire/profiles.py).

## Running under Campfire (no Docker)

```bash
cp campfire.example.yaml campfire.yaml     # then set the API key and models
campfire -config campfire.yaml
```

[`campfire.example.yaml`](campfire.example.yaml) declares one `source: command`
worker per model, all running this project with a different
`MLX_SERVE_MODEL`. Campfire passes that env to both `campfire-cli meta` and
`campfire-cli serve`, so the schema it publishes is the one the worker
validates against. The workers share one slot, since MLX-Serve runs one
generation at a time.

When a worker starts it checks that MLX-Serve is up, lists the model, and
agrees it is that kind of model; if not, it fails with what MLX-Serve does
have. Progress comes from MLX-Serve's own events, and cancelling a job closes
the connection, which stops the generation.

## Tests

```bash
uv run pytest
```

They run against a fake MLX-Serve, so they need no model (the video test
needs `ffmpeg`).
