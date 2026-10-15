# syntax=docker/dockerfile:1
#
# LTX-2.5 as a Campfire worker image: code, dependencies and the NVFP4
# kernels baked in, weights NOT. The ~49 GB of weights download on first boot
# into HF_HOME, which campfire.yaml mounts from a shared volume, so every
# container (and every rebuild of this image) reuses one copy.
#
# Build from this directory:
#
#   docker build -t ltx25:latest .
#
# Needs a host NVIDIA driver >= 580 (torch cu132) and, for the default nvfp4
# profile, a consumer Blackwell GPU (sm_120a: RTX 50xx).

# The pins the kernels are compiled against. They must match pyproject.toml
# (the LTX-2 rev) and the torch build uv installs; the final stage checks both
# and fails the build if they drift.
ARG LTX_REV=2d6e71c88be37b55a2dd698c2dff447edfbe5898
ARG TORCH_VERSION=2.13.0+cu132

# ---------------------------------------------------------------- kernels
# ltx-kernels (nvfp4_cpp: CUDA quantize + cuBLASLt FP4 GEMM) is a source-only
# extension. Build it the way scripts/build_kernels_wheel.sh does: in Ubuntu
# 22.04 with CUDA 13.2, whose glibc (2.35) is older than the final image's, so
# the .so loads there. Cached until a pin or the arch list changes.
FROM nvidia/cuda:13.2.1-runtime-ubuntu22.04 AS kernels
ARG LTX_REV
ARG TORCH_VERSION
ARG TORCH_CUDA_ARCH_LIST=12.0
ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends \
        build-essential git ca-certificates binutils cuda-driver-dev-13-2 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN git clone -q https://github.com/Lightricks/LTX-2.git /LTX-2 && \
    git -C /LTX-2 checkout -q "$LTX_REV"
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv -q --python 3.12 /venv && \
    uv pip install -q --python /venv/bin/python \
        --index https://download.pytorch.org/whl/cu132 \
        "torch==$TORCH_VERSION" setuptools wheel \
        "cuda-toolkit[nvcc,cccl]==13.2.*" "nvidia-cuda-nvcc==13.2.*" "nvidia-cuda-cccl==13.2.*"
RUN uv build --wheel --no-build-isolation --python /venv/bin/python \
        -o /kernels /LTX-2/packages/ltx-kernels && \
    printf '%s\n%s\n' "$LTX_REV" "$TORCH_VERSION" > /kernels/PINS

# ------------------------------------------------------------------ final
# torch's cu132 wheels bundle the CUDA runtime, so the base needs no CUDA
# toolkit; the host's NVIDIA driver comes in through --gpus / CDI.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# The local-wheels flat index in pyproject.toml.
COPY --from=wheels . /wheels/

# git: ltx-pipelines and ltx-core are git dependencies (pinned by rev).
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# All dependencies (torch, ltx-pipelines, the kernels: several GB, plus
# nura-campfire) in their own layer, rebuilt only when pyproject.toml, the
# lockfile or the kernel wheel changes; the worker's code is not needed for
# it. The kernel wheel goes where pyproject.toml's path source expects it. A
# locally built wheel is not byte-identical to this one, so a uv.lock from
# the host is not used: uv resolves and writes one here.
COPY pyproject.toml ./
COPY --from=kernels /kernels/ ./wheels/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project \
        --refresh-package nura-campfire --refresh-package ltx-kernels

# The kernels link the torch C++ ABI they were built against.
RUN set -e; \
    want_rev=$(sed -n 1p wheels/PINS); want_torch=$(sed -n 2p wheels/PINS); \
    rev=$(grep -o 'rev = "[0-9a-f]*"' pyproject.toml | head -1 | cut -d'"' -f2); \
    torch=$(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("torch"))'); \
    if [ "$rev" != "$want_rev" ] || [ "$torch" != "$want_torch" ]; then \
        echo "kernel pins (LTX-2 $want_rev, torch $want_torch) do not match the worker (LTX-2 $rev, torch $torch): update LTX_REV / TORCH_VERSION in the Dockerfile" >&2; \
        exit 1; \
    fi

# The worker: a small layer on top.
COPY README.md test_t2v.json test_i2v.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# The deployment record Campfire reads out of the image.
RUN uv run --no-sync campfire-cli meta -o /campfire/WORKER-META.json

ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/root/.cache/huggingface
# Campfire sets the listen port (7860) and the worker class to serve. HF_TOKEN
# (gated repo) and LTX25_PROFILE come from the worker's env in campfire.yaml.
EXPOSE 7860
CMD ["campfire-cli", "serve"]
