# Docker setup (Linux and Windows)

Campfire runs as the container `ghcr.io/nura-studios/nura-campfire:latest`
and starts each worker as its own container, through the Docker socket.
Workers are Docker images the user builds from the worker sources in the
`campfire-workers` repository (`distribution.md`).

Layout this creates:

```
~/campfire/
  docker-compose.yaml     from assets/docker-compose.yaml
  campfire.yaml           from assets/campfire.docker.yaml (may hold HF_TOKEN: chmod 600)
  .env                    CAMPFIRE_SHOWCRAFT_API_KEY, CAMPFIRE_WORKERS (chmod 600)
  workers/                deployments dir (empty; required by the server, unused here)
  workers-src/            the chosen worker sources, copied from the checkout
```

## 1. Prerequisites

### Windows: use WSL2

Do all of the following inside a WSL2 Linux distro (Ubuntu), with Docker
Desktop's WSL integration enabled for it. That keeps every command, path
and file identical to Linux.

1. NVIDIA driver installed on **Windows** (the normal Game Ready / Studio
   driver; nothing CUDA-related goes inside WSL). `nvidia-smi` in
   PowerShell must list the GPU.
2. WSL2 with a distro: `wsl --install -d Ubuntu` in an admin PowerShell
   (reboot if asked), then open Ubuntu once to create the user.
3. Docker Desktop with "Use the WSL 2 based engine" on and, under
   Resources → WSL integration, the Ubuntu distro enabled. Docker Desktop
   passes the GPU through to containers; no NVIDIA Container Toolkit
   needed.
4. Docker Desktop's disk image must have room for the images and weights
   (Settings → Resources → Advanced → disk image location/size). Move it to
   a big drive if `C:` is small.
Then continue from step 2 below in the Ubuntu shell. If you have no shell
on the machine, give the user these steps to do by hand and ask them to
confirm each.

### Linux

1. NVIDIA driver (`nvidia-smi` works). The video workers need driver ≥ 580.
2. Docker Engine with the compose plugin (https://docs.docker.com/engine/install/),
   and the user in the `docker` group (or use `sudo docker`).
3. NVIDIA Container Toolkit
   (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
   then `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
Ask before installing any of these; they need `sudo`. Follow the linked
official instructions for the distro rather than guessing package names.

Podman with its Docker-compatible socket also works: point the compose file's
socket mount at the Podman socket, and add `devices: [nvidia.com/gpu=all]`
to each group's `docker:` (after `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`).

### Check GPU access from containers

```bash
docker run --rm --gpus all ubuntu nvidia-smi -L
```

This must list the GPU(s). If it doesn't, stop and fix it (see
`troubleshooting.md`); nothing else will work.

## 2. Get Campfire and build the workers

Campfire is a published image:

```bash
mkdir -p ~/campfire/workers ~/campfire/workers-src && cd ~/campfire
docker pull ghcr.io/nura-studios/nura-campfire:latest
```

The workers are not published: build each chosen one from its source
directory in the `campfire-workers` checkout (`distribution.md` says where to find it).
Copy the chosen directories to `~/campfire/workers-src/` first, without
their `.venv` (see "Copying a worker" in `distribution.md`; on Windows,
into the WSL filesystem: builds from `/mnt/c/...` are much slower). Read
each worker's `README.md` for anything its build needs beyond Docker.

```bash
cd ~/campfire/workers-src
docker buildx build --load -t worker-qwen-image-21:latest worker-qwen-image-21
# ... one per chosen worker: worker-<name>/ → worker-<name>:latest
```

`--load` matters: without it, a buildx builder using the `docker-container`
driver keeps the image to itself and Campfire can't find it.

Builds are long: roughly 10-40 minutes each, longer for `ltx25` and
`minimax-h3-sana`, which compile CUDA code. Most of the time goes to
downloading the CUDA/PyTorch layers. Run them one after another, in the
background if you can, and keep the user posted. If a build fails, show the
user the end of the log and check `troubleshooting.md`. Never substitute a
worker image from a registry.

## 3. Write the configuration

1. Copy `assets/docker-compose.yaml` to `~/campfire/docker-compose.yaml`
   and replace `__RESTART__` with `unless-stopped` if the user wants
   Campfire to start with Docker, else `"no"`.
2. Write `~/campfire/.env`:

   ```
   CAMPFIRE_SHOWCRAFT_API_KEY=nu_live_...
   CAMPFIRE_WORKERS=/home/<user>/campfire/workers
   ```

   `CAMPFIRE_WORKERS` must be an absolute path. Then `chmod 600 .env`.
3. Write `~/campfire/campfire.yaml` from `assets/campfire.docker.yaml`:
   - `__SERVER_NAME__`: the chosen name.
   - `__BOOT_TIMEOUT__`: `1200` by default; `3600` or more if a worker
     downloads ≥ 50 GB on first boot or `minimax-h3-sana` is chosen.
   - `__WORKERS__` / `__WORKER_GROUPS__`: the snippets from `workers.md` for
     the chosen workers, indented under the keys, with `prewarm: true` on
     each group entry if the user chose prewarm. One group per GPU,
     `gpus: device=<index>` (or `all` with a single GPU).
   - The Hugging Face token, if any, goes in each worker's `env:` as
     `HF_TOKEN` (the file is not variable-expanded). Then
     `chmod 600 campfire.yaml`.
4. Validate: `docker compose config -q` (compose file) and parse
   `campfire.yaml` as YAML (for example
   `python3 -c 'import sys,yaml; yaml.safe_load(open(sys.argv[1]))' campfire.yaml`).

## 4. Start

```bash
cd ~/campfire
docker compose up -d
docker compose logs -f campfire     # Ctrl-C to stop following
```

What to look for in the log:

- the private link address (`tc…`) once the link is up,
- the Showcraft registration succeeding (or an error naming the reason),
- each worker's deployment record read from its image,
- with prewarm, worker containers `campfire-gpu0-<worker>-0` starting:
  `docker logs -f campfire-gpu0-<worker>-0` shows the weight download.

The dashboard is at http://localhost:3001 (Status page: workers, groups,
networking). The API key for operator endpoints:
`docker exec campfire cat /data/api_key`.

## Day-to-day commands (for the hand-off)

| Task | Command (in `~/campfire`) |
|---|---|
| Start / stop | `docker compose up -d` / `docker compose down` (stops the workers too) |
| Log | `docker compose logs -f campfire`; a worker: `docker logs -f campfire-gpu0-<worker>-0` |
| Apply a `campfire.yaml` change | `docker compose restart campfire` |
| Update Campfire | `docker compose pull && docker compose up -d` |
| Update a worker | `git pull` the `campfire-workers` checkout and copy the worker's directory over the one in `workers-src/`, then rebuild with the same tag (`docker buildx build --load -t worker-<name>:latest worker-<name>`); Campfire picks the new image up within seconds and rolls the worker onto it, no restart |
| Disk used by weights | `docker system df -v` (the `hf-cache` volume) |

On Windows, Docker Desktop must be running for Campfire to run; with
`restart: unless-stopped` Campfire comes back whenever Docker Desktop starts
(enable "Start Docker Desktop when you sign in" for a full auto-start).
