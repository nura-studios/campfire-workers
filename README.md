# campfire-workers

Campfire runs AI models on your own GPUs and makes them available in
Showcraft. This repo holds the Campfire configuration and a set of ready-made
GPU workers. Each worker serves one model: as a Docker image on Linux and
Windows, as a host process on macOS. (worker-localai and worker-swarmui are the
exceptions: host processes on all three, run by the native Campfire binary.)

| Worker | Model | Does |
|---|---|---|
| [worker-qwen-image-21](worker-qwen-image-21/README.md) | Qwen-Image-2.1 | Text-to-image, multi-reference editing, transparency |
| [worker-ideogram-4](worker-ideogram-4/README.md) | Ideogram 4 (nf4) | Design-focused text-to-image: typography, layout, palettes |
| [worker-ltx25](worker-ltx25/README.md) | LTX-2.5 | Text/image-to-video with audio, NVFP4 kernels for RTX 50xx |
| [worker-minimax-h3](worker-minimax-h3/README.md) | MiniMax-H3 | Text/keyframe-to-video with audio, on ComfyUI's engine |
| [worker-minimax-h3-sana](worker-minimax-h3-sana/README.md) | MiniMax-H3 (Sol-H3) | The same, ~80 s per clip on an RTX 5090: NVIDIA Sana's 8-step HyperFlow + FP8 + Sol-Attn runtime |
| [worker-mlx-serve](worker-mlx-serve/README.md) | FLUX.2, Krea 2, Mage-Flow, Qwen-Image, MOSS-Image, LTX, MiniMax-H3 | macOS: any image or video model served by MLX-Serve, chosen by `MLX_SERVE_MODEL` |
| [worker-localai](worker-localai/README.md) | FLUX, Qwen-Image, Z-Image, SD 3.5, Wan, LTX-2, MiniMax-H3 | macOS, Linux, Windows: any image or video model served by [LocalAI](https://github.com/mudler/LocalAI), chosen by `LOCALAI_MODEL`; a host process, no Docker image |
| [worker-swarmui](worker-swarmui/README.md) | FLUX, Qwen-Image, Z-Image, SD 3.5, SDXL, Chroma, Wan, HunyuanVideo, LTX, MiniMax-H3 | Windows, Linux, macOS: any image or video model served by [SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI), chosen by `SWARMUI_MODEL`; a host process, no Docker image |
| [worker-hunyuanvideo-15](worker-hunyuanvideo-15/README.md) | HunyuanVideo 1.5 | Text/image-to-video at 480p or 720p; DiT in F16 or GGUF Q8_0 / Q6_K / Q4_K_M; `fast` 480p profile (LightX2V 4-step t2v, step-distilled i2v); optional 720p / 1080p super-resolution; SageAttention |

The quickest way to set Campfire up is to let an AI agent do it with the
[campfire-setup skill](#set-up-with-the-campfire-setup-skill-recommended).
To set it up by hand, see [manual setup](#manual-setup-linux-and-windows);
to build your own worker, see [README_WORKERS.md](README_WORKERS.md).

## Set up with the campfire-setup skill (recommended)

[`skill/campfire-setup`](skill/README.md) is an agent skill that checks your
machine (OS, GPU, memory, disk), proposes workers that fit it, asks for your
Showcraft API key, then installs and starts everything.

It works best in an agent that can run commands on the machine being set up
(Claude Code, Codex CLI). In a chat app, the agent gives you each command
and asks you to paste the output.

First get this repo, which holds the skill and the worker sources:

```bash
git clone https://github.com/nura-studios/campfire-workers.git
cd campfire-workers
```

Then add the skill to your agent:

- **Claude Code**

  ```bash
  mkdir -p ~/.claude/skills
  cp -R skill/campfire-setup ~/.claude/skills/
  ```

  Or link it, to pick up updates from `git pull`:
  `ln -s "$PWD/skill/campfire-setup" ~/.claude/skills/campfire-setup`.
  Start a new Claude Code session afterwards.

- **Claude apps (claude.ai, desktop)**: zip the directory and upload the zip
  under Settings → Capabilities → Skills.

  ```bash
  (cd skill && zip -r campfire-setup.zip campfire-setup)
  ```

- **OpenAI Codex CLI**

  ```bash
  mkdir -p ~/.codex/skills
  cp -R skill/campfire-setup ~/.codex/skills/
  ```

  Restart Codex; the skill is listed under `/skills`.

- **ChatGPT**: upload the same `campfire-setup.zip` where your ChatGPT plan
  lets you add skills.

Then ask your agent:

> Using this skill please set up campfire for me on this machine and connect it to showcraft

Tell it where you cloned this repo when it asks for the worker sources.
[skill/README.md](skill/README.md) has more on what the skill does and
contains.

## What you need

On every platform: a paid Showcraft account, and free disk for the model weights
(tens of GB per model; each worker's README gives its size).

### Linux and Windows

- An NVIDIA GPU. Qwen-Image-2.1 needs 24 GB of VRAM or more; each worker's
  README lists its own needs.
- **Docker or Podman.** Campfire and every worker run as containers.
  - Linux: Docker Engine with the compose plugin, plus the NVIDIA Container
    Toolkit so containers can use the GPU. Podman with its Docker-compatible
    socket works too; see the notes in the manual setup below.
  - Windows: WSL2 with Docker Desktop and its WSL integration turned on.
    Docker Desktop passes the GPU through, so only the normal NVIDIA driver
    on Windows is needed. Run every command on this page inside the WSL2
    distro.
- Check that containers see the GPU:
  `docker run --rm --gpus all ubuntu nvidia-smi` should list it.

### macOS

- Apple Silicon, and macOS 26.2 or later.
- **[`uv`](https://docs.astral.sh/uv/)**, which runs the workers, and
  `ffmpeg` for the video models: `brew install uv ffmpeg`.
- **[MLX-Serve](https://github.com/ddalcu/mlx-serve)**, the suggested way to
  run models on a Mac. It downloads and runs the models (FLUX.2 klein,
  Krea 2, Mage-Flow, Qwen-Image, MOSS-Image, LTX, MiniMax-H3), and
  [worker-mlx-serve](worker-mlx-serve/README.md) connects any of them to
  Campfire, one worker entry per model.

  ```bash
  brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve
  brew trust ddalcu/mlx-serve
  brew install --cask mlx-serve    # the app; `brew install mlx-serve` for only the command-line server
  mlx-serve pull krea/Krea-2-Turbo
  ```

- The native Campfire binary, below.

## Get the Campfire binary

Download Campfire from this repo's
[releases page](https://github.com/nura-studios/campfire-workers/releases/latest):

| Platform | File |
|---|---|
| macOS (Apple Silicon) | `campfire_<version>_darwin_arm64.tar.gz` |
| Linux x86-64 | `campfire_<version>_linux_amd64.tar.gz` |
| Linux arm64 | `campfire_<version>_linux_arm64.tar.gz` |
| Windows x86-64 | `campfire_<version>_windows_amd64.zip` |

`SHA256SUMS` on the same page lists the checksums.

On macOS, check, unpack and install it (shown for v0.1.1, with both files
in `~/Downloads`):

```bash
cd ~/Downloads
grep darwin_arm64 SHA256SUMS | shasum -a 256 -c -
mkdir -p ~/campfire/bin
tar -xzf campfire_0.1.1_darwin_arm64.tar.gz -C ~/campfire/bin --strip-components=1
xattr -d com.apple.quarantine ~/campfire/bin/campfire 2>/dev/null || true
~/campfire/bin/campfire -version
```

The `xattr` line clears the quarantine flag macOS puts on browser downloads.
Run it with `~/campfire/bin/campfire -config campfire.yaml`. The skill
writes that configuration for you; to write it by hand, start from
[`campfire.macos.yaml`](skill/campfire-setup/assets/campfire.macos.yaml) and
the [macOS setup notes](skill/campfire-setup/references/macos-setup.md).

On Linux and Windows, Campfire runs from its Docker image instead; see the
manual setup below.

## Manual setup (Linux and Windows)

These steps take you from a fresh clone to generating images in Showcraft
with the Qwen-Image-2.1 worker, on a machine that meets the
[Linux and Windows requirements](#linux-and-windows). About 31 GB of free
disk is needed for the Qwen-Image-2.1 weights, plus room for the image.

The `docker-compose.yaml` here runs the Campfire server as
`nura-campfire:latest`, so give the published image that name:

```bash
docker pull ghcr.io/nura-studios/nura-campfire:latest
docker tag ghcr.io/nura-studios/nura-campfire:latest nura-campfire:latest
```

### 1. Clone this repo

```bash
git clone https://github.com/nura-studios/campfire-workers.git
cd campfire-workers
```

### 2. Build the Qwen-Image-2.1 worker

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

### 3. Get a Showcraft API key

Campfire connects to Showcraft with an API key from your Showcraft account.
In Showcraft, create a Local Models API key: open user settings, select
"Model Servers", and then create a new Registration key.

### 4. Configure Campfire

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
     # url: https://showcraft.nurastudios.com # not required 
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

### 5. Start Campfire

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

### 6. Generate in Showcraft

Campfire works with paid Showcraft accounts only. On a free account, the
Model Servers page says the account can have 0 model servers.

1. **Check the connection.** In Showcraft, open user settings and select
   "Model Servers". Your server is listed there, under the name you chose in
   step 4, and shown as online.
2. **Pick your model.** In any generation panel, open the model selection.
   Your models are listed under your server name; here, **Qwen Image 2.1**
   under `my-workstation`.
3. **Generate.** Run the job as you would with a cloud model. It renders on
   your GPU, at no token cost, and the result appears in Showcraft just like
   a cloud render.

The first job on a worker waits while it downloads its weights (about 31 GB
for Qwen-Image-2.1), as described in step 5. Later starts reuse the weights.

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
