# Troubleshooting

Check the Campfire log first (`docker compose logs campfire`, or
`~/campfire/campfire.log` / the foreground terminal on macOS), then the
worker's log (`docker logs campfire-<group>-<worker>-0`, or
`<data_dir>/workers/<instance>.log` on macOS). The dashboard's Status page
(Docker setups) and `GET /x/campfire/groups` say why each worker is or isn't
running.

## GPU and Docker

| Symptom | Cause and fix |
|---|---|
| `docker run --gpus all … nvidia-smi` fails with `could not select device driver "" with capabilities: [[gpu]]` | Linux: NVIDIA Container Toolkit missing or not configured: install it, `sudo nvidia-ctk runtime configure --runtime=docker`, restart Docker. Windows: Docker Desktop not on the WSL2 engine, or an outdated Windows NVIDIA driver |
| `permission denied … /var/run/docker.sock` | User not in the `docker` group: `sudo usermod -aG docker $USER`, then log out and in |
| Podman: worker has no GPU | Podman ignores `gpus`; add `devices: [nvidia.com/gpu=all]` to the group's `docker:` and generate the CDI spec (`nvidia-ctk cdi generate`; `--mode=wsl` under WSL) |
| Worker fails with a CUDA driver / `cudaErrorInsufficientDriver` / "driver too old" error | The worker's torch build needs a newer driver (≥ 580 for ltx25, minimax-h3, minimax-h3-sana). Update the NVIDIA driver |
| `pull access denied for ghcr.io/nura-studios/nura-campfire` | Rare (the image is public): retry, check the machine reaches ghcr.io, or `docker logout ghcr.io` if stale credentials are stored |
| Campfire tries to pull `worker-…:latest` / "image not found" | The worker image wasn't built, was built under another tag, or was built by a buildx builder without `--load`. Rebuild with `--load` and the exact tag in `campfire.yaml`; keep `pull_policy: never`. Worker images are never published, so a pull can't work |
| A worker build fails | Read the end of the build log. Common causes: the disk is full (`docker system df`; `docker builder prune` frees the cache), a network timeout downloading PyTorch/CUDA layers (retry), or a prerequisite listed in the worker's `README.md`. On Windows, build from the WSL filesystem, not `/mnt/c` |

## Campfire and Showcraft

| Symptom | Cause and fix |
|---|---|
| Registration rejected (401/403 in the log) | Wrong or revoked Showcraft key. Fix `CAMPFIRE_SHOWCRAFT_API_KEY` (or `showcraft.api_key`) and restart: a rejected registration isn't retried |
| No registration at all | `private-link` must be on (it is by default) and the machine needs outbound internet. Look for the `tc…` address in the log; corporate firewalls blocking UDP slow the link (it falls back to a relay) |
| Server listed in Showcraft but no models | The workers' deployment records weren't read: look for errors about the image, `WORKER-META.json` or the worker contract version. A worker listed in no `worker_groups` entry is ignored (one warning at startup) |
| Two machines overwrite each other in Showcraft | Same `server.name` for the same Showcraft user: give each machine its own name |
| `config …: ` error at startup | YAML or validation error: the message names the field. Common ones: a worker key in a group that isn't under `workers:`, `image`/`volumes` on a `source: command` worker, relative `~` paths |

## Workers

| Symptom | Cause and fix |
|---|---|
| Worker replaced repeatedly during the first boot | The weight download outlasts `docker.boot_timeout_seconds` (default 1200). Raise it (3600+) and restart, or pre-download by running the worker image once with the `hf-cache` volume |
| 401/403 from Hugging Face in the worker log | Gated model: the token's account hasn't accepted the license on the model page, or `HF_TOKEN` is missing/wrong in the worker's `env:` |
| CUDA out of memory | Another process (a game, a desktop app, another worker) holds VRAM, or the settings are too big for the card: `QWEN_CPU_OFFLOAD: "1"`, `LTX25_PROFILE: fp8`, smaller output sizes. Workers that each need the whole card must have `required_resource: 1.0` |
| Host RAM exhaustion / the machine swaps or the container is OOM-killed | Streaming profiles (ltx25 fp8/bf16, minimax-h3 bf16, minimax-h3-sana) pin tens of GB of host RAM. On Windows, WSL2 gets half the RAM by default: raise it in `%UserProfile%\.wslconfig` (`[wsl2]` `memory=…`) and `wsl --shutdown` |
| Disk full | Weights live in the `hf-cache` volume (inside Docker Desktop's disk image on Windows). `docker system df -v` shows usage; remove unused worker images or move Docker's data to a bigger disk |
| macOS: worker fails at `warm_up` | `H3_BIN` / `H3_MODEL_DIR` wrong (must be absolute), `ffmpeg`/`ffprobe` or `uv` not on the `PATH` Campfire was started with (set it in the launchd plist) |
| macOS: `Couldn't open file …` / the meta command fails | The meta command runs `uv run --frozen campfire-cli meta -w H3Worker` in the worker dir: run it by hand there to see the error |
