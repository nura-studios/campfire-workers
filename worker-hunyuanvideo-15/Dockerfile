# syntax=docker/dockerfile:1
#
# HunyuanVideo 1.5 as a Campfire worker image: code, dependencies, the
# SageAttention kernels and pinned ComfyUI + ComfyUI-GGUF checkouts baked in,
# weights NOT. They are downloaded
# on first boot into HF_HOME, which campfire.yaml mounts from a shared volume,
# so every container (and every rebuild of this image) reuses one copy.
#
# Build from this directory:
#
#   docker buildx build --load -t worker-hunyuanvideo-15:latest .
#
# Needs a host NVIDIA driver >= 580 (torch cu132). torch's cu132 wheels bundle
# the CUDA runtime, so the base needs no CUDA toolkit; the driver comes in
# through --gpus / CDI.

# The commits the engine was validated at. They must match COMFY_REV and
# GGUF_REV in src/hunyuanvideo15/comfy_env.py; the final stage checks and
# fails the build if they drift.
ARG COMFY_REV=2472a20bd291451acc303917059ab14dfc380478
ARG GGUF_REV=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
# torch as pyproject.toml pins it, and the SageAttention commit to build
# against it (the one worker-minimax-h3-sana uses).
ARG TORCH_VERSION=2.13.0+cu132
ARG SAGE_REV=eb615cf6cf4d221338033340ee2de1c37fbdba4a

# ------------------------------------------------------------------- sage
# SageAttention 2.2 is a source-only CUDA extension. Build it for sm_120 in
# Ubuntu 22.04 with the CUDA 13.2 toolkit (torch's cu132), whose glibc (2.35)
# is older than the final image's, so the .so loads there. Cached until a pin
# changes. `scripts/build_sage_wheel.sh` runs just this stage for local dev.
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04 AS sage-build
ARG TORCH_VERSION
ARG SAGE_REV
ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    TORCH_CUDA_ARCH_LIST=12.0 \
    MAX_JOBS=8
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
RUN git init -q /sage && \
    git -C /sage remote add origin https://github.com/thu-ml/SageAttention.git && \
    git -C /sage fetch -q --depth 1 origin "$SAGE_REV" && \
    git -C /sage checkout -q FETCH_HEAD
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv -q --python 3.12 /venv && \
    uv pip install -q --python /venv/bin/python \
        --index https://download.pytorch.org/whl/cu132 \
        "torch==$TORCH_VERSION" setuptools wheel packaging
RUN uv build --wheel --no-build-isolation --python /venv/bin/python -o /wheels /sage && \
    printf '%s\n' "$TORCH_VERSION" > /wheels/PINS

FROM scratch AS sage
COPY --from=sage-build /wheels/ /

# ---------------------------------------------------------------- comfyui
# Neither is pip-installable: fetch the pinned commits and keep what a headless
# engine imports. Cached until a rev changes.
FROM debian:bookworm-slim AS comfyui
ARG COMFY_REV
ARG GGUF_REV
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/*
RUN git init -q /comfyui && \
    git -C /comfyui remote add origin https://github.com/comfyanonymous/ComfyUI.git && \
    git -C /comfyui fetch -q --depth 1 origin "$COMFY_REV" && \
    git -C /comfyui checkout -q FETCH_HEAD && \
    rm -rf /comfyui/.git /comfyui/tests /comfyui/tests-unit /comfyui/custom_nodes && \
    mkdir /comfyui/custom_nodes && \
    echo "$COMFY_REV" > /comfyui/.comfy_rev
RUN g=/comfyui/custom_nodes/ComfyUI-GGUF && \
    git init -q $g && \
    git -C $g remote add origin https://github.com/city96/ComfyUI-GGUF.git && \
    git -C $g fetch -q --depth 1 origin "$GGUF_REV" && \
    git -C $g checkout -q FETCH_HEAD && \
    rm -rf $g/.git $g/tools && \
    echo "$GGUF_REV" > $g/.comfy_rev

# ------------------------------------------------------------------ final
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# A C compiler for Triton, which builds its CUDA launcher stub on first use.
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# All dependencies (torch, ComfyUI's runtime packages, gguf: several GB,
# SageAttention, plus nura-campfire) in their own layer, rebuilt only when
# pyproject.toml or the wheel changes. uv.lock from the host is not used (it
# pins a locally built SageAttention wheel by hash): uv resolves one here.
COPY pyproject.toml ./
COPY --from=sage / ./wheels/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project --refresh-package sageattention

COPY --from=comfyui /comfyui /opt/comfyui

# The worker: a small layer on top.
COPY README.md test_t2v.json test_i2v.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# The baked checkouts must be the ones the engine pins.
RUN set -e; \
    check() { \
        want=$(.venv/bin/python -c "from hunyuanvideo15.comfy_env import $1; print($1)"); \
        have=$(cat "$2/.comfy_rev"); \
        if [ "$want" != "$have" ]; then \
            echo "$2 in the image is $have, comfy_env.py pins $want: update $1 in the Dockerfile" >&2; \
            exit 1; \
        fi; \
    }; \
    check COMFY_REV /opt/comfyui; \
    check GGUF_REV /opt/comfyui/custom_nodes/ComfyUI-GGUF; \
    torch=$(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("torch"))'); \
    if [ "$torch" != "$(cat wheels/PINS)" ]; then \
        echo "SageAttention was built against torch $(cat wheels/PINS), the worker resolves $torch: update TORCH_VERSION" >&2; \
        exit 1; \
    fi

# The deployment record Campfire reads out of the image. Importing the worker
# module imports neither torch nor ComfyUI (warm_up does), so this is quick.
RUN uv run --no-sync campfire-cli meta -o /campfire/WORKER-META.json

# cudaMallocAsync, the allocator ComfyUI picks on cu130+ torch, set before
# anything imports torch (the server does, before warm_up).
ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/root/.cache/huggingface \
    HYV15_COMFY_ROOT=/opt/comfyui \
    PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
# Campfire sets the listen port (7860) and the worker class to serve.
# HYV15_QUANT, HYV15_RESOLUTION and the other HYV15_* knobs come from the
# worker's env in campfire.yaml.
EXPOSE 7860
CMD ["campfire-cli", "serve"]
