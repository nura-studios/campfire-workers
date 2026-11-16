# campfire-workers

Campfire runs AI models on your own GPUs and makes them available in
Showcraft. This repo holds the Campfire configuration and a set of ready-made
GPU workers. Each worker is a Docker image that serves one model.

| Worker | Model | Does |
|---|---|---|
| [worker-qwen-image-21](worker-qwen-image-21/README.md) | Qwen-Image-2.1 | Text-to-image, multi-reference editing, transparency |
| [worker-ideogram-4](worker-ideogram-4/README.md) | Ideogram 4 (nf4) | Design-focused text-to-image: typography, layout, palettes |
| [worker-ltx25](worker-ltx25/README.md) | LTX-2.5 | Text/image-to-video with audio, NVFP4 kernels for RTX 50xx |
| [worker-minimax-h3](worker-minimax-h3/README.md) | MiniMax-H3 | Text/keyframe-to-video with audio, on ComfyUI's engine |
| [worker-minimax-h3-sana](worker-minimax-h3-sana/README.md) | MiniMax-H3 (Sol-H3) | The same, ~80 s per clip on an RTX 5090: NVIDIA Sana's 8-step HyperFlow + FP8 + Sol-Attn runtime |
| [worker-mlx-serve](worker-mlx-serve/README.md) | FLUX.2, Krea 2, Mage-Flow, Qwen-Image, MOSS-Image, LTX, MiniMax-H3 | macOS: any image or video model served by MLX-Serve, chosen by `MLX_SERVE_MODEL` |
| [worker-hunyuanvideo-15](worker-hunyuanvideo-15/README.md) | HunyuanVideo 1.5 | Text/image-to-video at 480p or 720p; DiT in F16 or GGUF Q8_0 / Q6_K / Q4_K_M; `fast` 480p profile (LightX2V 4-step t2v, step-distilled i2v); optional 720p / 1080p super-resolution; SageAttention |

This page walks you from a fresh clone to generating images in Showcraft with
the Qwen-Image-2.1 worker. To have an AI agent (Claude Code, Codex) do the
whole setup for you, picking workers that fit your GPU, use the
[campfire-setup skill](skill/README.md). To build your own worker, see
[README_WORKERS.md](README_WORKERS.md).

## What you need

- A Linux machine (or WSL2) with an NVIDIA GPU. Qwen-Image-2.1 needs 24 GB
  of VRAM or more.
- Docker with the NVIDIA Container Toolkit, so containers can use the GPU
  (`docker run --rm --gpus all ubuntu nvidia-smi` should list your GPU).
  Podman works too; see the notes below.
- About 31 GB of free disk for the Qwen-Image-2.1 weights, plus room for the
  image.
- A Showcraft account.
- The Campfire server image, `nura-campfire:latest`. *TBD: where to get it.*

## 1. Clone this repo

```bash
git clone git@github.com:nura-studios/campfire-workers.git
cd campfire-workers
```

## 2. Build the Qwen-Image-2.1 worker

```bash
docker buildx build --load -t worker-qwen-image-21:latest worker-qwen-image-21
```

This builds an image with the worker's code and dependencies. The model
weights are not in it: the worker downloads them the first time it starts.

`--load` puts the image where Docker (and so Campfire) can find it. Plain
Docker Engine does that anyway, but a buildx builder using the
`docker-container` driver (the usual setup with Podman) otherwise keeps the
result to itself.

The other workers build the same way; check each one's README first, as some
need extra steps (a Hugging Face token, a prebuilt kernel wheel).

## 3. Get a Showcraft API key

Campfire connects to Showcraft with an API key from your Showcraft account.
In Showcraft, create a Local Models API key. It starts with `nu_live_`.
*TBD: exact location in the Showcraft UI.*

## 4. Configure Campfire

Copy the example configuration:

```bash
cp campfire.example.yaml campfire.yaml
```

Then edit `campfire.yaml`:

1. **Name your server.** `server.name` is how this machine and its models
   are listed in Showcraft:

   ```yaml
   server:
     name: my-workstation
   ```

2. **Add your Showcraft API key**:

   ```yaml
   showcraft:
     api_key: nu_live_...
   ```

   You can set it in the environment instead, as
   `CAMPFIRE_SHOWCRAFT_API_KEY`, and leave it out of the file.

3. **Point Campfire at your worker image.** The example already lists
   `qwen-image-21` under `workers:`, using the image you built in step 2:

   ```yaml
   workers:
     qwen-image-21:
       image: worker-qwen-image-21:latest
       pull_policy: never                  # built locally: never try to pull it
       env:
         QWEN_CPU_OFFLOAD: "1"
       volumes:
         - hf-cache:/root/.cache/huggingface
   ```

   - `QWEN_CPU_OFFLOAD: "1"` keeps part of the model in system memory so it
     fits on a 24-32 GB card. With 48 GB of VRAM or more, set it to `"0"`
     for faster generation.
   - Add `HF_TOKEN: hf_...` under `env:` if you have a Hugging Face token.
     The model isn't gated, but a token avoids download rate limits.
   - The `hf-cache` volume holds the downloaded weights, so they survive
     restarts and rebuilds.

4. **Choose which GPU runs it.** `worker_groups:` decides which workers run
   on which hardware. The example puts `qwen-image-21` in a `my_gpu` group
   that uses all GPUs:

   ```yaml
   worker_groups:
     my_gpu:
       docker:
         gpus: all
         devices:
           - nvidia.com/gpu=all
       workers:
         qwen-image-21:
           required_resource: 1.0
           # prewarm: true
   ```

   Workers start when Showcraft sends them their first job and stop again
   when idle. Uncomment `prewarm: true` to start the worker (and download
   its weights) as soon as Campfire starts instead.

   With Podman, `gpus` is ignored and the `nvidia.com/gpu=all` device is
   what gives the worker the GPU.

The comments in `campfire.example.yaml` explain the remaining settings,
including how several workers share one GPU.

## 5. Start Campfire

```bash
docker compose up -d
```

Campfire starts, registers itself with Showcraft and lists the models its
workers serve. Follow along with `docker compose logs -f campfire`, or open
the dashboard at http://localhost:3001.

The first time the Qwen-Image-2.1 worker starts, it downloads about 31 GB of
weights. That first job waits for the download; later starts reuse the
weights. If the download takes longer than 20 minutes, raise
`docker.boot_timeout_seconds` in `campfire.yaml`.

To stop Campfire, run `docker compose down`. It stops the worker containers
too.

## 6. Generate in Showcraft

*TBD.* Once Campfire is connected, its models are available in Showcraft's
model dropdowns, listed under the server name you chose in step 4 (here as
**Qwen Image 2.1**). Pick it and generate as you would with any other model;
the job runs on your GPU.

## Updating a worker

To update a worker, pull the latest changes and rebuild its image with the
same tag:

```bash
git pull
docker buildx build --load -t worker-qwen-image-21:latest worker-qwen-image-21
```

Campfire notices the new image within seconds and moves the worker onto it.
No restart is needed.

## Adding more workers

Every worker follows the same steps: build its image, add it under `workers:`
in `campfire.yaml`, and give it a place in a worker group. Each worker's
README lists the settings and memory it needs.
