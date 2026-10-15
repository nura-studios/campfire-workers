# syntax=docker/dockerfile:1
#
# MiniMax-H3 as a Campfire worker image: code, dependencies and a pinned
# ComfyUI checkout baked in, weights NOT. They are downloaded on first boot
# into HF_HOME, which campfire.yaml mounts from a shared volume, so every
# container (and every rebuild of this image) reuses one copy.
#
# Build from this directory:
#
#   docker build -t minimax-h3:latest .
#
# Needs a host NVIDIA driver >= 580 (torch cu132). torch's cu132 wheels bundle
# the CUDA runtime, so the base needs no CUDA toolkit; the driver comes in
# through --gpus / CDI.

# The ComfyUI commit the engine was validated at. It must match COMFY_REV in
# src/minimaxh3/comfy_env.py; the final stage checks and fails the build if
# they drift.
ARG COMFY_REV=2472a20bd291451acc303917059ab14dfc380478

# ---------------------------------------------------------------- comfyui
# ComfyUI is not pip-installable (flat layout, no build backend): fetch the
# pinned commit and keep only what a headless engine imports. Cached until the
# rev changes.
FROM debian:bookworm-slim AS comfyui
ARG COMFY_REV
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

# ------------------------------------------------------------------ final
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# A C compiler for Triton, which builds its CUDA launcher stub on first use
# (the NVFP4-AWQ text encoder's kernels go through it).
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/*

# The local-wheels flat index in pyproject.toml.
COPY --from=wheels . /wheels/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# All dependencies (torch, ComfyUI's runtime packages, comfy-kitchen: several
# GB, plus nura-campfire) in their own layer, rebuilt only when pyproject.toml
# or the lockfile changes; the worker's code is not needed for it. With no
# uv.lock checked in, uv resolves and writes one here.
COPY pyproject.toml uv.lock* ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project --refresh-package nura-campfire

COPY --from=comfyui /comfyui /opt/comfyui

# The worker: a small layer on top.
COPY README.md test_t2v.json test_i2v.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# The baked ComfyUI must be the one the engine pins.
RUN set -e; \
    want=$(.venv/bin/python -c 'from minimaxh3.comfy_env import COMFY_REV; print(COMFY_REV)'); \
    have=$(cat /opt/comfyui/.comfy_rev); \
    if [ "$want" != "$have" ]; then \
        echo "ComfyUI in the image is $have, comfy_env.py pins $want: update COMFY_REV in the Dockerfile" >&2; \
        exit 1; \
    fi

# The deployment record Campfire reads out of the image. Importing the worker
# module imports neither torch nor ComfyUI (warm_up does), so this is quick.
RUN uv run --no-sync campfire-cli meta -o /campfire/WORKER-META.json

# cudaMallocAsync, the allocator ComfyUI picks on cu130+ torch, set before
# anything imports torch (the server does, before warm_up).
ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/root/.cache/huggingface \
    MINIMAX_H3_COMFY_ROOT=/opt/comfyui \
    PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
# Campfire sets the listen port (7860) and the worker class to serve.
# MINIMAX_H3_PROFILE and the other MINIMAX_H3_* knobs come from the worker's
# env in campfire.yaml.
EXPOSE 7860
CMD ["campfire-cli", "serve"]
