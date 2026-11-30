# Where the Campfire artifacts come from

This file is the only place that says where artifacts live. Update it here
when the distribution changes.

- **Campfire itself is prebuilt.** It is a published Docker image on
  Linux/Windows and, on macOS, a binary downloaded from the releases of the
  public `nura-studios/campfire-workers` repository on GitHub. Never build
  Campfire from source and never look for its source.
- **Workers are samples that the user builds.** Their sources ship with
  the skill download. Worker images are not published, because each model's
  weights have their own license: the user builds the image on their own
  machine, and the worker downloads the weights itself on first boot. Never
  try to pull a worker image from a registry, and never clone a repository
  to get worker sources.

If something below can't be found, stop and tell the user what is missing
and where you looked. Don't guess other locations or search online: the
only download locations are the ones this file names.

## Finding the skill download

The worker sources come with the skill download. (The Campfire binary does
not: see the next section.) Look for them, in this order:

1. inside this skill's directory and its parent directory, including
   subdirectories such as `workers/`, `dist/` or `bin/`,
2. in `~/Downloads` (on Windows also the Windows Downloads folder, which is
   `/mnt/c/Users/<name>/Downloads` from WSL),
3. otherwise ask the user where they saved the download.

Archives (`.zip`, `.tar.gz`) may need unpacking first. Confirm with the user
before using what you found, especially if there are several versions;
prefer the newest.

## Campfire

| Platform | Artifact |
|---|---|
| Linux, Windows | Docker image `ghcr.io/nura-studios/nura-campfire:latest` (public: `docker pull`) |
| macOS | the release asset `campfire_<version>_darwin_arm64.tar.gz`, which unpacks to `campfire_<version>_darwin_arm64/campfire` |

### The binary releases

The binaries are assets of the latest release at
https://github.com/nura-studios/campfire-workers/releases/latest (public; no login
needed). Release tags look like `release/v0.1.1`, and each release has:

| Asset | For |
|---|---|
| `campfire_<version>_darwin_arm64.tar.gz` | macOS, Apple Silicon |
| `campfire_<version>_linux_amd64.tar.gz` | Linux x86-64 |
| `campfire_<version>_linux_arm64.tar.gz` | Linux arm64 |
| `campfire_<version>_windows_amd64.zip` | Windows x86-64 |
| `SHA256SUMS` | checksums of all of the above |

Only the macOS setup uses a binary; Linux and Windows use the Docker image,
except for a `worker-localai` or `worker-swarmui` setup, which uses the binary
on every platform.
Download the binary yourself, as `macos-setup.md` step 3 shows, and always
check it against `SHA256SUMS`. The asset names carry the version, so read
the asset URLs from the GitHub API
(`https://api.github.com/repos/nura-studios/campfire-workers/releases/latest`)
instead of building them by hand.

If the download fails (no network, GitHub rate limit), ask the user to
download the archive and `SHA256SUMS` from the releases page in a browser,
then use those files. If the user has already downloaded an archive (for
example in `~/Downloads`), you may use it, but prefer the latest release
when it is newer.

## Worker sources

Each worker is a directory named after it, from the skill download:

| Worker (`workers:` key) | Source directory | Built as |
|---|---|---|
| `qwen-image-21` | `worker-qwen-image-21/` | Docker image `worker-qwen-image-21:latest` |
| `ideogram-4` | `worker-ideogram-4/` | Docker image `worker-ideogram-4:latest` |
| `ltx25` | `worker-ltx25/` | Docker image `worker-ltx25:latest` |
| `minimax-h3` | `worker-minimax-h3/` | Docker image `worker-minimax-h3:latest` |
| `minimax-h3-sana` | `worker-minimax-h3-sana/` | Docker image `worker-minimax-h3-sana:latest` |
| `mlx-<model>` (one entry per model) | `worker-mlx-serve/` | no image: a host process on macOS (`uv sync`) |
| `minimax-h3-metal` | `worker-minimax-h3-metal/` | no image: a host process on macOS (`uv sync`) |
| `localai-<model>` (one entry per model) | `worker-localai/` | no image: a host process on macOS, Linux and Windows (`uv sync`) |
| `swarm-<model>` (one entry per model) | `worker-swarmui/` | no image: a host process on Windows, Linux and macOS (`uv sync`) |

A Docker worker's directory has a `Dockerfile`, `pyproject.toml` and
`src/`; a macOS worker's has `pyproject.toml`, `uv.lock` and `src/`. Each
has a `README.md`. Read it before setting the worker up: it is the source of
truth for build prerequisites, environment variables and memory needs, and
it overrides `workers.md` if they disagree.

Copy the chosen worker directories to `~/campfire/workers-src/` (macOS:
`~/campfire/worker-mlx-serve`), so the setup doesn't depend on the download
folder staying where it is.

## Third-party software on macOS

These are public projects, not part of the skill download:

- **MLX-Serve** (https://github.com/ddalcu/mlx-serve), which runs the models
  for `worker-mlx-serve`: installed with Homebrew or its DMG, as
  `macos-setup.md` describes. It downloads the model weights itself, from
  Hugging Face, into `~/.mlx-serve/models`.
- **h3.c** (https://github.com/antirez/h3.c), the engine the
  `minimax-h3-metal` worker drives: fetched with `git`.
