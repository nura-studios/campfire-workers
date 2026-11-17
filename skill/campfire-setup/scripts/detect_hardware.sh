#!/usr/bin/env bash
# Report what Campfire setup needs to know about this machine: OS, CPU,
# RAM, disk, GPUs (VRAM, compute capability, driver) and Docker.
# Read-only: it changes nothing. Works on macOS, Linux and WSL2.
# Usage: bash detect_hardware.sh [install-dir]   (default: $HOME/campfire)

set -u
dir="${1:-$HOME/campfire}"

section() { printf '\n== %s\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

section "System"
os=$(uname -s)
echo "os: $os"
echo "arch: $(uname -m)"
echo "hostname: $(hostname -s 2>/dev/null || hostname)"
if [ "$os" = "Linux" ]; then
  [ -r /etc/os-release ] && . /etc/os-release && echo "distro: ${PRETTY_NAME:-unknown}"
  if grep -qi microsoft /proc/version 2>/dev/null; then echo "wsl: yes"; else echo "wsl: no"; fi
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //')"
  echo "cpu_cores: $(nproc 2>/dev/null)"
  awk '/MemTotal/ {printf "ram_gb: %.1f\n", $2/1048576} /MemAvailable/ {printf "ram_available_gb: %.1f\n", $2/1048576}' /proc/meminfo
elif [ "$os" = "Darwin" ]; then
  echo "macos: $(sw_vers -productVersion 2>/dev/null)"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
  echo "cpu_cores: $(sysctl -n hw.ncpu 2>/dev/null)"
  mem=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
  awk -v m="$mem" 'BEGIN {printf "ram_gb: %.1f (unified memory on Apple Silicon)\n", m/1073741824}'
fi

section "Disk"
probe="$dir"; while [ ! -d "$probe" ]; do probe=$(dirname "$probe"); done
df -Pk "$probe" | awk -v d="$dir" 'NR==2 {printf "install_dir: %s\nfree_gb: %.0f\n", d, $4/1048576}'
if have docker && docker info >/dev/null 2>&1; then
  root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)
  if [ -n "$root" ] && [ -d "$root" ]; then
    df -Pk "$root" 2>/dev/null | awk -v r="$root" 'NR==2 {printf "docker_root: %s\ndocker_free_gb: %.0f\n", r, $4/1048576}'
  else
    echo "docker_root: $root (inside the Docker VM; check its disk size in Docker Desktop settings)"
  fi
fi
[ -e "$dir/campfire.yaml" ] && echo "existing_config: $dir/campfire.yaml"

section "GPU"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader 2>/dev/null \
    | awk -F', ' '{printf "gpu%s: %s | vram %s | compute_cap %s | driver %s\n", $1, $2, $3, $4, $5}' \
    || nvidia-smi -L
  nvidia-smi 2>/dev/null | grep -m1 -o 'CUDA Version: [0-9.]*' | sed 's/^/max_/'
elif [ "$os" = "Darwin" ]; then
  system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model|Total Number of Cores|Metal/ {gsub(/^ +/, "", $1); print $1 ": " $2}'
  echo "nvidia: none (Apple Silicon uses unified memory: see ram_gb)"
else
  echo "nvidia-smi: not found"
  have lspci && lspci 2>/dev/null | grep -i -E 'vga|3d|display'
fi

section "Tools"
for t in docker git uv ffmpeg ffprobe curl; do
  if have "$t"; then echo "$t: $(command -v "$t")"; else echo "$t: missing"; fi
done

if [ "$os" = "Darwin" ]; then
  section "MLX-Serve"
  app=/Applications/MLX-Serve.app
  if [ -d "$app" ]; then echo "app: $app"; else echo "app: not installed"; fi
  if have mlx-serve; then echo "cli: $(command -v mlx-serve)"
  elif [ -x "$app/Contents/MacOS/mlx-serve" ]; then echo "cli: $app/Contents/MacOS/mlx-serve (not on PATH)"
  else echo "cli: missing"; fi
  url="${MLX_SERVE_URL:-http://127.0.0.1:11234}"
  if models=$(curl -fsS -m 5 "$url/v1/models" 2>/dev/null); then
    echo "server: running at $url"
    # One line per image/video model: id, capabilities, size on disk.
    printf '%s' "$models" | /usr/bin/python3 -c '
import json, sys
found = False
for m in json.load(sys.stdin).get("data") or []:
    caps = [c for c in (m.get("capabilities") or []) if c in ("image", "video")]
    if caps:
        found = True
        print("model: %s | %s | %.1f GB" % (m.get("id"), ",".join(caps), (m.get("bytes_on_disk") or 0) / 2**30))
if not found:
    print("models: no image or video model downloaded")
' 2>/dev/null || echo "models: could not parse $url/v1/models"
  else
    echo "server: not answering at $url"
  fi
fi

section "Docker"
if have docker; then
  echo "client: $(docker version --format '{{.Client.Version}}' 2>/dev/null)"
  if docker info >/dev/null 2>&1; then
    echo "daemon: reachable"
    docker version --format 'server: {{.Server.Version}} ({{.Server.Os}}/{{.Server.Arch}})' 2>/dev/null
    docker info 2>/dev/null | grep -i -E 'Operating System|Runtimes|Default Runtime|podman' | sed 's/^ *//'
    docker compose version 2>/dev/null || echo "compose: missing"
    if [ "$os" = "Linux" ] && have nvidia-smi; then
      echo "gpu_in_docker: run 'docker run --rm --gpus all ubuntu nvidia-smi -L' to check (pulls ubuntu)"
    fi
  else
    echo "daemon: NOT reachable (not running, or this user lacks permission: try 'docker info')"
  fi
else
  echo "docker: not installed"
fi
