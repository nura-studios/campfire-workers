---
name: campfire-setup
description: Install and configure a Campfire server on the user's own machine and connect it to Showcraft, so Showcraft can run AI models (image and video generation) on the user's local GPU. Use when the user asks to set up, install, configure or connect Campfire, run Showcraft models locally, or "use my GPU with Showcraft". Detects the OS, GPU and VRAM, proposes which Campfire workers fit the hardware, asks the user to choose, then installs Campfire (published Docker image on Linux/Windows, native binary on macOS), sets up the chosen sample workers from the sources shipped with the skill (Docker images on Linux/Windows; on macOS, models served by MLX-Serve), and starts everything. Not for writing new workers.
---

# Set up Campfire and connect it to Showcraft

Campfire is a small server that runs AI models ("workers") on the user's own
hardware and registers itself with Showcraft, so the models show up in
Showcraft's model pickers and jobs run locally. This skill installs Campfire,
configures a set of workers that fit the machine, and connects it to the
user's Showcraft account.

Two install modes:

| Machine | Campfire runs as | Workers run as |
|---|---|---|
| Linux with an NVIDIA GPU | Docker container `ghcr.io/nura-studios/nura-campfire:latest` | Docker containers, from images the user builds locally |
| Windows with an NVIDIA GPU | the same Docker container, under Docker Desktop (WSL2 backend) | the same |
| macOS, Apple Silicon | native `campfire` binary, downloaded from the `nura-studios/campfire-workers` GitHub releases | host processes (`source: command`), no Docker; the models run in MLX-Serve, which the user installs |

Campfire itself is prebuilt: a published Docker image, or on macOS a
binary you download from the releases of the public
`nura-studios/campfire-workers` GitHub repository
(https://github.com/nura-studios/campfire-workers). Never build it from
source. The workers are
samples whose images are not published, because the model weights carry
their own licenses. Their sources are the `worker-*` directories of that
same repository, which this skill is part of, and the user builds them on
their machine. Never pull a worker image from a registry. On macOS the worker forwards jobs to MLX-Serve, a public
third-party app that downloads and runs the models. `references/distribution.md` says where every artifact
comes from. This skill doesn't write new workers.

## How to work

- Run commands yourself when you have a shell on the user's machine. When
  you do not (for example, a chat with no terminal), give the user one step
  at a time as copy-pasteable commands, ask them to paste back the output,
  and continue from it. Never pretend a command ran.
- Explain what you are about to do before anything slow, large or
  system-wide: installing packages, building worker images (10-40 min and
  10-20 GB each), downloading weights (17-150 GB per worker; on macOS, a
  few GB to tens of GB per MLX-Serve model). Get a yes
  before installing system packages or drivers, or using `sudo`.
- Secrets (the Showcraft API key, a Hugging Face token) are the user's.
  Ask for them, write them only into the local config files below, set
  those files to owner-only permissions, and never echo them back in full or
  send them anywhere else.
- Keep everything in one directory, `~/campfire` by default (on Windows,
  inside the WSL2 distro: `~/campfire`). Ask before using another location,
  and before overwriting an existing `campfire.yaml` (back it up first).
- If a step fails, read `references/troubleshooting.md` before improvising.

## Step 1: Inspect the machine

Run the detection script that matches the OS and read its output:

- macOS / Linux / WSL: `bash scripts/detect_hardware.sh`
- Windows PowerShell: `powershell -ExecutionPolicy Bypass -File scripts\detect_hardware.ps1`

(Paths are relative to this skill's directory. If you can't run the script,
run the equivalent commands it contains by hand.)

From the output, note: OS and CPU architecture; each GPU's name, VRAM,
compute capability and driver version; system RAM; free disk space; whether
Docker is installed and can reach the GPU. On a Mac: the macOS version, the
unified memory (`ram_gb`), and whether MLX-Serve is installed, running, and
which image and video models it already has.

Stop and tell the user when the machine can't run Campfire workers usefully:

- Linux/Windows with no NVIDIA GPU, or an Intel Mac: none of the available
  workers will run. Campfire itself can still be installed, but say so
  plainly and ask whether to continue.
- An NVIDIA GPU with less than 24 GB of VRAM: no current worker fits well
  (see `references/workers.md`). Say so and ask.
- An Apple Silicon Mac on macOS older than 26.2: MLX-Serve needs 26.2. Say
  so; the user can update macOS, or use `minimax-h3-metal` instead.

## Step 2: Propose workers and let the user choose

Read `references/workers.md`. It lists every worker with its VRAM, GPU
generation, host RAM, disk, driver and Hugging Face requirements, plus the
rules for picking settings. Build a proposal from the detected hardware:

1. Filter to the workers this machine can run (platform, VRAM, compute
   capability, RAM, driver).
2. For each one that fits, pick the settings for this hardware (offload
   flags, profiles) using the rules in that file.
3. Add up the disk each choice needs (weights + image) and compare with
   free space.
   On a Mac the choice is between MLX-Serve models rather than workers:
   follow "Choosing models" in that file, starting from the models
   MLX-Serve already has.
4. Find the worker sources in a checkout of `campfire-workers` (see
   `references/distribution.md`) and leave out any worker whose source isn't
   there. Read each remaining worker's `README.md`: it overrides
   `references/workers.md` where they disagree.

Then ask the user, as a single multi-select question if your interface
supports one (otherwise a numbered list), which workers (on a Mac, which models) to set up. Show for
each: what it does (image / video), why it fits or what it costs (speed,
quality trade-off), its download size, and whether it needs a Hugging Face
token or has a restrictive license. Mark your recommendation. Mention that
several workers can share one GPU: Campfire starts the one Showcraft asks
for and stops idle ones, so picking more costs disk, not VRAM.

## Step 3: Gather what the setup needs

Ask for, in one go where possible:

1. **Showcraft API key** (required). In Showcraft, the user creates a
   Local Models API key; it starts with `nu_live_`. If they can't find it,
   tell them to look in their Showcraft account / API keys settings.
2. **Server name** (optional): how this machine is listed in Showcraft.
   Default: the machine's short hostname, lowercased, letters, digits and
   dashes only. Each Campfire a user runs needs a distinct name.
3. **Hugging Face token** (only if a chosen worker is gated: Ideogram 4,
   LTX-2.5). The user must first accept the model's license on its Hugging
   Face page with the same account, then create a read token at
   https://huggingface.co/settings/tokens. For ungated workers a token is
   optional but avoids download rate limits; offer it. Not asked for on
   macOS: MLX-Serve does its own downloads.
4. Whether to **prewarm** (download weights and boot each worker once right
   after Campfire starts) or download lazily on the first job. Recommend
   prewarm: the first Showcraft job otherwise waits for a large download.
   (On macOS the models are downloaded during setup either way; prewarm
   only checks each worker against MLX-Serve when Campfire starts.)
5. Whether Campfire should **start automatically** after a reboot.

Remind the user of license terms for what they picked (listed in
`references/workers.md`): they are responsible for complying.

## Step 4: Install and configure

Read `references/distribution.md` first, then follow the reference for the
platform, step by step:

- Linux or Windows: `references/docker-setup.md`
- macOS: `references/macos-setup.md`

Both build `campfire.yaml` from a template in `assets/` plus the worker
snippets in `references/workers.md`. The structure is always:

- `server.name`: the chosen name.
- `showcraft.api_key`: from the environment (`CAMPFIRE_SHOWCRAFT_API_KEY`)
  on Docker, or in the file on macOS.
- `workers:` one entry per chosen worker (on macOS, one per MLX-Serve
  model).
- `worker_groups:` one group per GPU (`gpu0`, `gpu1`, …), listing the
  workers allowed on that GPU with their `required_resource`. A worker that
  needs the whole card gets `1.0`; a worker listed in no group never runs.
  On macOS: a single group, `mlx`, holding every MLX-Serve worker.

Validate the YAML (parse it) before starting Campfire.

## Step 5: Start and verify

1. Start Campfire (per the platform reference) and read its log.
2. Confirm in the log, or at `GET /x/campfire/networking`, that:
   - the private link is up (a `tc…` address is logged), and
   - the Showcraft registration succeeded. A rejected registration (bad API
     key) is logged once and not retried: fix the key and restart.
3. Confirm each chosen worker's deployment record was read (no
   "unknown image"/contract errors) with `GET /x/campfire/deployments` or
   `GET /x/campfire/groups`.
4. If prewarm is on, follow the first boot of each worker (`docker logs -f
   campfire-gpu0-<worker>-0`, or the worker log on macOS) until it reports
   ready. This can take a long time on the first run (downloads); tell the
   user roughly how long and that they don't need to wait for it.
5. Tell the user to open Showcraft and look for their models under the
   server name. On Linux/Windows the Campfire dashboard is at
   http://localhost:3001.

The API calls need the Campfire API key as a bearer token: it is in
`<data_dir>/api_key` (`docker exec campfire cat /data/api_key` on Docker).
Campfire listens on port 8080; on Docker that port is only inside the
container, so use `docker exec campfire wget -qO- --header "Authorization:
Bearer $(docker exec campfire cat /data/api_key)" http://127.0.0.1:8080/x/campfire/networking`
or the dashboard.

## Step 6: Hand off

Finish with a short summary for the user:

- where everything lives (the `~/campfire` directory and what's in it),
- which workers are configured, on which GPU, with which settings,
- how to start, stop and see logs (on macOS: that MLX-Serve must be
  running for jobs to work),
- how to update Campfire and the workers (see the platform reference),
- how to add a worker later (re-run this skill, or add a `workers:` entry
  and a group slot, then restart),
- anything left to do (a pending first download, a license to accept).

Do not print the Showcraft key, the Hugging Face token or the Campfire API
key in the summary.
