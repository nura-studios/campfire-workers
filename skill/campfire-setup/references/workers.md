# Worker catalog

The workers are samples whose sources are the `worker-*` directories of the
public `campfire-workers` repository (`distribution.md`). On Linux/Windows the user builds each one into a Docker
image on their machine; on macOS the workers run as host processes and the
models run in MLX-Serve.
Each worker's own `README.md` is the source of truth: read it before setting
the worker up, and prefer it over this file if they disagree.

Weights are never in the Docker images: each Docker worker downloads them
from Hugging Face on its first boot into a shared `hf-cache` Docker volume,
so they survive restarts and image updates. (On macOS, MLX-Serve downloads
and keeps the weights: see the macOS section.) Disk figures below are weights; add roughly
10-20 GB per worker image, plus the build cache (an estimate: check with
`docker system df` after a build).

"Blackwell" means an RTX 50xx-class consumer GPU, compute capability 12.0
(`compute_cap` in the detection output). Ada (RTX 40xx) is 8.9, Ampere
(RTX 30xx, A6000) 8.6, Hopper (H100/H200) 9.0.

## Summary

| Worker (`workers:` key) | Does | Platform | Min VRAM | GPU | Host RAM | Weights | HF token | License notes |
|---|---|---|---|---|---|---|---|---|
| `qwen-image-21` | Text-to-image, multi-reference editing, transparent PNG | Linux/Win | 24 GB (offload) | any recent NVIDIA, driver ≥ 570 | 32 GB+ with offload | ~31 GB | optional | Qwen license |
| `ideogram-4` | Design-focused text-to-image: typography, layout, palettes | Linux/Win | 24 GB (smaller sizes); 32 GB for 2K | NVIDIA (bitsandbytes nf4), driver ≥ 570 | 32 GB | ~17 GB | **required, gated** | **Non-commercial** license |
| `ltx25` | Text/image-to-video with audio | Linux/Win | 32 GB | Blackwell for the default `nvfp4`; others use `fp8`; driver ≥ 580 | 32 GB (nvfp4), 48 GB+ (fp8/bf16 streamed) | ~49 GB | **required, gated** | LTX license |
| `minimax-h3` | Text/keyframe-to-video with audio | Linux/Win | 32 GB | driver ≥ 580; sized for RTX 5090 | 64 GB (bf16 profile streams from RAM) | ~42 GB (64 GB bf16) | optional | **MiniMax H3 Community Licence** (deployment and output restrictions) |
| `minimax-h3-sana` | The same as minimax-h3, ~80 s per clip | Linux/Win | 32 GB, whole card | **Blackwell only** (sm_120 kernels), driver ≥ 580 | 46 GB minimum, 64 GB comfortable | ~150 GB download | optional | **MiniMax H3 Community Licence** |
| `mlx-<model>` (`worker-mlx-serve`, one entry per model) | Image and video models served by MLX-Serve: FLUX.2 klein, Krea 2, Mage-Flow, Qwen-Image, MOSS-Image, LTX, MiniMax-H3 | macOS 26.2+, Apple Silicon | n/a (unified memory) | Metal, through MLX-Serve | depends on the model: see the macOS section | per model, in `~/.mlx-serve/models` | no | per model: check its Hugging Face page |
| `minimax-h3-metal` | Text/keyframe/reference-to-video with audio (h3.c). Alternative to MLX-Serve, only on request | macOS, Apple Silicon | n/a (streams the model from SSD, ~2 GiB resident) | Metal | 32 GB+ unified recommended | ~40 GB+ (see h3.c) | no | **MiniMax H3 Community Licence** |
| `localai-<model>` (`worker-localai`, one entry per model) | Image and video models served by LocalAI: FLUX, Qwen-Image, Z-Image, SD 3.5, Wan, LTX-2, MiniMax-H3. Only on request | macOS, Linux, Windows; a host process under the native Campfire binary, no Docker image | depends on the model | whatever LocalAI's backends support | depends on the model | per model, in LocalAI's models folder | no | per model: check its gallery entry |
| `swarm-<model>` (`worker-swarmui`, one entry per model) | Image and video models served by SwarmUI: FLUX, Qwen-Image, Z-Image, SD 3.5, SDXL, Chroma, Wan, HunyuanVideo, LTX, MiniMax-H3. Only on request | Windows, Linux, macOS; a host process under the native Campfire binary, no Docker image | depends on the model | whatever SwarmUI's ComfyUI backend supports | depends on the model | per model, in SwarmUI's models folder | no | per model: check its source |

`minimax-h3` and `minimax-h3-sana` serve the same model; pick one (sana is
much faster on Blackwell; minimax-h3 is the fallback elsewhere).

## Proposal rules

Per NVIDIA GPU (each becomes its own worker group):

- **≥ 32 GB, Blackwell (cc 12.x), e.g. RTX 5090**: everything fits.
  Recommend `qwen-image-21` (`QWEN_CPU_OFFLOAD=1` below 48 GB), `ltx25`
  (default `nvfp4`), and `minimax-h3-sana` if host RAM ≥ 46 GB and disk
  allows (else `minimax-h3`). Offer `ideogram-4` (needs the HF token and is
  non-commercial). All with `required_resource: 1.0` in the same group: they
  take turns on the card.
- **≥ 32 GB, not Blackwell (e.g. 48 GB A6000 / RTX 6000 Ada)**: `qwen-image-21`
  (offload `0` at ≥ 48 GB), `ideogram-4`, `ltx25` with `LTX25_PROFILE: fp8`
  (block-streamed; needs ~21 GB free host RAM while running), `minimax-h3`
  (default profile). Not `minimax-h3-sana`.
- **24 GB (RTX 3090/4090)**: `qwen-image-21` with `QWEN_CPU_OFFLOAD: "1"`, and
  `ideogram-4` (limited to smaller sizes). The video workers are sized for
  32 GB; offer them only as "may not fit", never as a recommendation.
- **≥ 80 GB (H100/H200)**: `qwen-image-21` with offload `0`, `ideogram-4`,
  `ltx25` (`fp8` or `bf16` on Hopper; nvfp4 is Blackwell-only),
  `minimax-h3`; on a 141 GB H200 with ~120 GB host RAM, `minimax-h3` can use
  `MINIMAX_H3_PROFILE: diffusers-bf16` (135 GB download).
- **< 24 GB**: none of these fit. Say so.
- **Driver**: below 580, skip `ltx25`, `minimax-h3`, `minimax-h3-sana` (CUDA
  13 wheels) and tell the user a driver update would enable them.
- **Several GPUs**: one group per GPU (`docker.gpus: device=N`). A worker can
  be listed in several groups to run on each. Put the heavy video worker on
  the biggest card.
- **Apple Silicon**: `worker-mlx-serve`, with the models chosen as the
  macOS section below describes. Offer `minimax-h3-metal` only if the user
  asks for the h3.c worker. Intel Macs: nothing.

## Docker worker snippets (Linux/Windows)

Each Docker worker is built from its source directory (see
`docker-setup.md`):

```bash
docker buildx build --load -t worker-<name>:latest ~/campfire/workers-src/worker-<name>
```

and listed with `pull_policy: never`, since the image exists only on this
machine. Combine the snippets below under one `workers:` key and one group
per GPU.

### qwen-image-21

```yaml
workers:
  qwen-image-21:
    image: worker-qwen-image-21:latest
    pull_policy: never              # built locally, never pulled
    env:
      QWEN_CPU_OFFLOAD: "1"          # "0" with 48 GB+ of VRAM (faster)
      # HF_TOKEN: hf_...             # optional; avoids download rate limits
    volumes:
      - hf-cache:/root/.cache/huggingface
```

### ideogram-4

The user must accept the license at
https://huggingface.co/ideogram-ai/ideogram-4-nf4-diffusers with the account
whose token goes here. Non-commercial weights: tell the user.

```yaml
  ideogram-4:
    image: worker-ideogram-4:latest
    pull_policy: never              # built locally, never pulled
    env:
      HF_TOKEN: hf_...               # required (gated)
    volumes:
      - hf-cache:/root/.cache/huggingface
```

### ltx25

The user must accept the terms at https://huggingface.co/Lightricks/LTX-2.5.
The image build compiles CUDA kernels, so it takes longer than the others.

```yaml
  ltx25:
    image: worker-ltx25:latest
    pull_policy: never              # built locally, never pulled
    env:
      HF_TOKEN: hf_...               # required (gated)
      # LTX25_PROFILE: fp8           # on non-Blackwell GPUs (default nvfp4 needs RTX 50xx)
      # LTX25_TRANSFORMER_OFFLOAD: cpu   # auto (default) | cpu | disk, for fp8/bf16
    volumes:
      - hf-cache:/root/.cache/huggingface
```

### minimax-h3

```yaml
  minimax-h3:
    image: worker-minimax-h3:latest
    pull_policy: never              # built locally, never pulled
    env:
      # MINIMAX_H3_PROFILE: int8-convrot   # default; bf16 (streams from host RAM) | diffusers-bf16 (H200)
    volumes:
      - hf-cache:/root/.cache/huggingface
```

### minimax-h3-sana

Needs the whole card and its first boot downloads ~150 GB and builds FP8
checkpoints (~25 min after the download). Set `docker.boot_timeout_seconds:
3600` at least, and preferably prepare the volume before Campfire first
starts it, with nothing else using the GPU (idempotent; it detects a
prepared volume and skips the work):

```bash
docker run --rm --gpus all -v hf-cache:/root/.cache/huggingface \
  worker-minimax-h3-sana:latest python -m solh3.prepare
```

(Add `--no-reference` after `solh3.prepare` if the worker runs with
`SOLH3_REFERENCE: "0"`.)

```yaml
  minimax-h3-sana:
    image: worker-minimax-h3-sana:latest
    pull_policy: never              # built locally, never pulled
    # env:
    #   SOLH3_REFERENCE: "0"         # no reference-image mode: skips a 66 GB download
    volumes:
      - hf-cache:/root/.cache/huggingface
```

### Group

```yaml
worker_groups:
  gpu0:
    docker:
      gpus: device=0                 # or "all" on a single-GPU machine
    available_resource: 1.0
    # idle_seconds: 120              # how long an idle worker stays loaded
    workers:
      qwen-image-21: {required_resource: 1.0, prewarm: true}
      ltx25:         {required_resource: 1.0, prewarm: true}
```

Every worker here needs the whole card, so `required_resource: 1.0` for
each. With `prewarm: true` each one boots once at startup (one after the
other, since they don't fit together), downloading its weights, then stops
until a job arrives. Raise `docker.boot_timeout_seconds` above the slowest
first download (1200 s default; ~1 h for a 50 GB download at 15 MB/s).

Under Podman instead of Docker, `gpus` is ignored; add
`devices: [nvidia.com/gpu=all]` to the group's `docker:` section.

## LocalAI workers (any platform, on request)

`worker-localai` forwards jobs to a [LocalAI](https://github.com/mudler/LocalAI)
server the user already runs, the way `worker-mlx-serve` does for MLX-Serve:
one `workers:` entry per LocalAI model, all running the same project, with
`LOCALAI_MODEL` selecting the model. It is a host process (`source: command`)
on macOS, Linux and Windows, so it needs the native Campfire binary rather
than the Docker image, including on Linux and Windows. Don't propose it by
default; set it up when the user asks for LocalAI or already runs it. Its
`README.md` has the prerequisites, the profiles, the port clash with
Campfire (both default to 8080) and the LocalAI settings that keep one model
loaded at a time; its `campfire.example.yaml` is the configuration to start
from.

## SwarmUI workers (any platform, on request)

`worker-swarmui` is the same arrangement for a
[SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI) server the user
already runs: one `workers:` entry per SwarmUI model, with `SWARMUI_MODEL`
selecting it, as a host process under the native Campfire binary. SwarmUI
runs natively on Windows (LocalAI's image and video backends do not), so
prefer it there when the user wants a native setup. Don't propose it by
default. Its `README.md` has the prerequisites, the profiles and how
image-to-video models are configured; its `campfire.example.yaml` is the
configuration to start from.

## macOS workers: MLX-Serve

On a Mac the models run in [MLX-Serve](https://github.com/ddalcu/mlx-serve),
which the user installs and which downloads and holds the weights.
`worker-mlx-serve` runs no model itself: it is a host process
(`source: command`) that forwards each job to MLX-Serve on
`http://127.0.0.1:11234`. One `workers:` entry per MLX-Serve model, all
running the same project; `MLX_SERVE_MODEL` selects the model, and with it
the options the worker offers in Showcraft. Its `README.md` lists the
profiles, what each takes, and every environment variable.

Prerequisites on the Mac: Apple Silicon, macOS 26.2 or later (MLX-Serve's
requirement), `uv`, and `ffmpeg` on `PATH` for the video models.

### Choosing models

What the user picks on a Mac is models, not workers. The worker serves
these families; the ids are examples, and any MLX-Serve model of the same
family works:

| Family (profile) | Kind | Example model id | Notes |
|---|---|---|---|
| FLUX.2 klein (`flux2`, `flux2-base`) | image | `mlx-community/flux2-klein-4b-4bit`, `mflux/flux2-klein-9b-base-q4` | edits, LoRAs; the 4-bit 4B is a few GB, the smallest here |
| Krea 2 (`krea-2`) | image | `krea/Krea-2-Turbo` | |
| Mage-Flow (`mage-flow`, `mage-flow-edit`) | image | `microsoft/Mage-Flow-Turbo` | fixed 4 steps |
| Qwen-Image (`qwen-image`) | image | `mlx-community/Qwen-Image-2.1-4bit` | edits with up to 10 images, transparency |
| MOSS-Image (`moss-image`) | image | `mlx-community/MOSS-Image-SFT-bf16` | |
| LTX (`ltx`, `ltx-2.5`) | video with audio | `dgrauet/ltx-2.3-mlx-q4`, `ddalcu/LTX-2.5-MLX-Serve-8bit` | |
| MiniMax-H3 (`minimax-h3`, `minimax-h3-ref2va`, `fasth3-omni`) | video with audio | `ddalcu/MiniMax-H3-MLX-Serve-4bit` | MiniMax H3 Community Licence |

Build the proposal like this:

1. Start from what MLX-Serve already has (the detection output's
   `MLX-Serve` section, or `GET /v1/models`): every model with an `image` or
   `video` capability whose family is in the table can be offered at no
   download cost. Chat models are not served by this worker.
2. Offer models to download. This file gives no sizes, because they change
   with each quantization: look each candidate's size up before proposing it
   (the Files tab of `https://huggingface.co/<id>`, or the sum of the sizes
   in `curl -s "https://huggingface.co/api/models/<id>?blobs=true"`). If you
   can't look it up, say the size is unknown; don't estimate it.
3. Fit to memory. MLX-Serve loads a model into unified memory and refuses a
   load that doesn't fit what is free, keeping part of the RAM for macOS (an
   eighth, between 2 and 8 GB). So a model's size on disk must be clearly
   below `ram_gb`, and other apps take their share. Recommend models at up
   to about half of `ram_gb`; mark larger ones "may not fit". These are rules
   of thumb, so say so. The MLX-Serve app itself suggests models that fit
   the Mac; prefer its advice when the user has it open.
4. Recommend one image model (a FLUX.2 klein 4-bit or Krea 2 Turbo is a
   reasonable default) and, if memory and disk allow, one video model. More
   models cost disk only: MLX-Serve runs one generation at a time, and
   Campfire runs the workers one at a time in a single group.
5. Tell the user each model has its own license on its Hugging Face page
   (some are non-commercial; MiniMax-H3 has the MiniMax H3 Community
   Licence), and that they are responsible for complying.

Use the model id exactly as MLX-Serve lists it after the download, not as
written above.

### Snippet

Worker keys are yours to choose: `mlx-<short model name>`, lowercase with
dashes.

```yaml
workers:
  mlx-krea-2:
    source: command
    dir: /Users/<user>/campfire/worker-mlx-serve
    command: [uv, run, --frozen, campfire-cli, serve, -w, MlxServeWorker]
    meta_command: [uv, run, --frozen, campfire-cli, meta, -w, MlxServeWorker]
    env:
      PYTHONUNBUFFERED: "1"
      MLX_SERVE_MODEL: krea/Krea-2-Turbo
      # MLX_SERVE_PROFILE: krea-2          # only for an id the worker cannot place by name
      # MLX_SERVE_URL: http://127.0.0.1:11234
      # MLX_SERVE_API_KEY: ...             # for a server that requires a key
      # MLX_SERVE_PRELOAD: "1"             # load the model when the worker starts

  # The same again for each other model: only the key and MLX_SERVE_MODEL differ.
  mlx-minimax-h3:
    source: command
    dir: /Users/<user>/campfire/worker-mlx-serve
    command: [uv, run, --frozen, campfire-cli, serve, -w, MlxServeWorker]
    meta_command: [uv, run, --frozen, campfire-cli, meta, -w, MlxServeWorker]
    env:
      PYTHONUNBUFFERED: "1"
      MLX_SERVE_MODEL: ddalcu/MiniMax-H3-MLX-Serve-4bit

worker_groups:
  # MLX-Serve runs one generation at a time, so the workers share one slot.
  mlx:
    available_resource: 1.0
    idle_seconds: 1800
    workers:
      mlx-krea-2: {}
      mlx-minimax-h3: {}
```

`dir` must be an absolute path (`~` is not expanded). Command workers
inherit Campfire's environment, so `PATH` must contain `uv` and `ffmpeg`
when Campfire starts; under launchd set `PATH` explicitly (see
`macos-setup.md`). For FLUX.2 models, `MLX_SERVE_LORA_DIR` (an absolute
folder of `.safetensors` files) offers LoRAs.

When a worker starts, its `warm_up` checks that MLX-Serve is up and lists
the model as the right kind; if not, it fails and its log
(`<data_dir>/workers/<instance>.log`) names the models MLX-Serve does have.
With `prewarm: true` each worker boots once at startup, which runs that
check; it downloads nothing, since the models are already in MLX-Serve.

### Alternative: minimax-h3-metal

Only on request. A host process (`source: command`) that runs the `h3` binary from
https://github.com/antirez/h3.c with the original BF16 weights streamed from
the SSD. Prerequisites on the Mac:

- `uv` (`brew install uv` or https://docs.astral.sh/uv/), `ffmpeg` and
  `ffprobe` on `PATH` (`brew install ffmpeg`), `git`.
- `h3.c` (public, https://github.com/antirez/h3.c) cloned, built, and its
  MiniMax-H3 weights downloaded, following **h3.c's own README** (read it;
  don't guess the build or download commands). Note the absolute paths of
  the built `h3` binary and the weights directory.
- `worker-minimax-h3-metal/` from the `campfire-workers` checkout (see
  `distribution.md`), copied to `~/campfire/worker-minimax-h3-metal`.

```yaml
workers:
  minimax-h3-metal:
    source: command
    dir: /Users/<user>/campfire/worker-minimax-h3-metal
    command: [uv, run, --frozen, campfire-cli, serve, -w, H3Worker]
    meta_command: [uv, run, --frozen, campfire-cli, meta, -w, H3Worker]
    env:
      PYTHONUNBUFFERED: "1"
      H3_BIN: /Users/<user>/campfire/h3.c/h3
      H3_MODEL_DIR: /Users/<user>/campfire/h3.c/MiniMax-H3

worker_groups:
  metal:
    available_resource: 1.0
    idle_seconds: 1800
    workers:
      minimax-h3-metal: {}
```

Absolute paths only (`~` is not expanded). Command workers inherit
Campfire's environment, so `PATH` must contain `uv` and `ffmpeg` when
Campfire starts; under launchd set `PATH` explicitly (see
`macos-setup.md`). The worker's `warm_up` checks the binary, the weights and
ffmpeg and runs `h3 --info`; its log is in
`<data_dir>/workers/<instance>.log`.
