#!/usr/bin/env bash
# Build the ltx-kernels wheel (nvfp4_cpp + friends) for consumer Blackwell
# (sm_120a) INSIDE Ubuntu 22.04 / CUDA 13.2, so the extension links against
# glibc 2.35 and loads on that and any newer system, the worker image included.
#
# Building on a newer host (e.g. Ubuntu 24.04, glibc 2.39) yields a .so that
# needs GLIBC_2.38 and fails to import on older systems with the misleading
# "ltx_kernels.nvfp4 requires the 'nvfp4_cpp' extension" error.
#
# No GPU needed: nvcc targets come from TORCH_CUDA_ARCH_LIST (default 12.0 =
# RTX 50xx). The LTX-2 rev and the torch pin come from pyproject.toml / uv.lock,
# so the wheel always matches the stack the worker installs.
#
# Usage: scripts/build_kernels_wheel.sh            (from anywhere)
#   TORCH_CUDA_ARCH_LIST="12.0 10.0"  to add datacenter Blackwell
#   BUILD_IMAGE=...                   to override the base image
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
REV=$(grep -o 'rev = "[0-9a-f]*"' "$HERE/pyproject.toml" | head -1 | cut -d'"' -f2)
IMAGE=${BUILD_IMAGE:-nvidia/cuda:13.2.1-runtime-ubuntu22.04}
ARCH=${TORCH_CUDA_ARCH_LIST:-12.0}

echo "building ltx-kernels @ $REV for arch(s) $ARCH in $IMAGE"
# Only the worker directory is mounted: the build reads pyproject.toml and
# uv.lock for the pins and writes wheels/; it never syncs the project itself.
docker run --rm \
  -v "$HERE":/worker \
  -v ltx25-kernels-uv-cache:/root/.cache/uv \
  -e TORCH_CUDA_ARCH_LIST="$ARCH" -e LTX_REV="$REV" \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  "$IMAGE" bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -qqy --no-install-recommends build-essential git curl ca-certificates binutils cuda-driver-dev-13-2 >/dev/null
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH=/root/.local/bin:$PATH UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/tmp/venv
    git clone -q https://github.com/Lightricks/LTX-2.git /tmp/LTX-2
    git -C /tmp/LTX-2 checkout -q "$LTX_REV"

    cd /worker
    # Build env independent of the project lock (which itself requires the
    # wheel being built): the locked torch build + the pip CUDA 13.2 toolchain.
    TORCH_VER=$(awk '"'"'/^name = "torch"$/{f=1} f&&/^version = /{gsub(/"/,"",$3); print $3; exit}'"'"' uv.lock 2>/dev/null || true)
    TORCH_VER=${TORCH_VER:-$(grep -o "torch==[0-9.]*" pyproject.toml | head -1 | cut -d= -f3)}
    case "$TORCH_VER" in *+cu132) ;; *) TORCH_VER="${TORCH_VER%%+*}+cu132" ;; esac
    echo "torch pin: $TORCH_VER"
    uv venv -q --python 3.12 /tmp/venv
    uv pip install -q --python /tmp/venv/bin/python \
        --index https://download.pytorch.org/whl/cu132 \
        "torch==$TORCH_VER" setuptools wheel \
        "cuda-toolkit[nvcc,cccl]==13.2.*" "nvidia-cuda-nvcc==13.2.*" "nvidia-cuda-cccl==13.2.*"
    mkdir -p wheels && rm -f wheels/ltx_kernels-*.whl
    uv build --wheel --no-build-isolation --python /tmp/venv/bin/python -o wheels /tmp/LTX-2/packages/ltx-kernels
    rm -f wheels/.gitignore

    # (cuda-driver-dev provides the libcuda.so link stub blockwise_cpp needs.)
    # Verify: glibc requirement and a clean import in this very image.
    uv pip install --python /tmp/venv/bin/python --no-deps --reinstall wheels/ltx_kernels-*.whl >/dev/null
    SO=$(ls /tmp/venv/lib/python3.12/site-packages/nvfp4_cpp*.so)
    echo "max GLIBC required: $(objdump -T "$SO" | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1) (image has $(ldd --version | head -1 | grep -o "[0-9.]*$"))"
    /tmp/venv/bin/python -c "import torch, nvfp4_cpp; print(\"nvfp4_cpp imports OK on\", open(\"/etc/os-release\").read().split(chr(10))[0])"
    chown -R "$HOST_UID:$HOST_GID" wheels
  '
ls -la "$HERE/wheels/"
