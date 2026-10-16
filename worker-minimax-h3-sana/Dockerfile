# syntax=docker/dockerfile:1
#
# MiniMax-H3 on NVIDIA Sana's Sol-H3 one-stage runtime, as a Campfire worker
# image: code, dependencies, the SageAttention kernels and pinned Sana and
# ComfyUI checkouts baked in, weights NOT. On first boot the worker downloads
# the original MiniMax-H3 DiT and the HyperFlow LoRA, merges and quantises them
# into an FP8 checkpoint and builds the AdaLN table, all into HF_HOME, which
# campfire.yaml mounts from a shared volume; later boots reuse them.
#
# Build from this directory:
#
#   docker buildx build --load -t worker-minimax-h3-sana:latest .
#
# Needs a host NVIDIA driver >= 580 (torch cu130) and an SM120 GPU (RTX 5090
# class): Sol-H3's kernels and recipe target it.

# The pins. SANA_REV and COMFY_REV must match src/solh3/sana.py, TORCH_VERSION
# the torch pyproject.toml resolves; the final stage checks all three and
# fails the build if they drift.
ARG SANA_REV=396a5300acef00676f94b5125b67effad3a7de96
ARG COMFY_REV=b1693ecba9f5b65f8c80ab36b195ab963ec92413
ARG TORCH_VERSION=2.12.0+cu130
ARG SAGE_REV=eb615cf6cf4d221338033340ee2de1c37fbdba4a

# ------------------------------------------------------------------- sage
# SageAttention 2.2 is a source-only CUDA extension. Build it for sm_120 in
# Ubuntu 22.04 with the CUDA 13.0 toolkit (torch's cu130), whose glibc (2.35)
# is older than the final image's, so the .so loads there. Cached until a pin
# changes. `scripts/build_sage_wheel.sh` runs just this stage for local dev.
FROM nvidia/cuda:13.0.2-devel-ubuntu22.04 AS sage-build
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
        --index https://download.pytorch.org/whl/cu130 \
        "torch==$TORCH_VERSION" setuptools wheel packaging
RUN uv build --wheel --no-build-isolation --python /venv/bin/python -o /wheels /sage && \
    printf '%s\n' "$TORCH_VERSION" > /wheels/PINS

FROM scratch AS sage
COPY --from=sage-build /wheels/ /

# ---------------------------------------------------------------- sources
# Sana (the Sol-H3 runtime, HyperFlow blocks) and ComfyUI (the NVFP4 Qwen
# loader) are not pip-installable: fetch the pinned commits and keep only what
# the worker imports. Cached until a rev changes.
FROM debian:bookworm-slim AS sources
ARG SANA_REV
ARG COMFY_REV
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/*
RUN git init -q /sana-src && \
    git -C /sana-src remote add origin https://github.com/NVlabs/Sana.git && \
    git -C /sana-src fetch -q --depth 1 origin "$SANA_REV" && \
    git -C /sana-src checkout -q FETCH_HEAD && \
    mkdir -p /sana/models/minimax_h3 && \
    mv /sana-src/models/minimax_h3/HyperFlow /sana-src/models/minimax_h3/Sol-H3-ComfyUI \
       /sana/models/minimax_h3/ && \
    mv /sana-src/LICENSE* /sana/ 2>/dev/null; \
    rm -rf /sana-src /sana/models/minimax_h3/Sol-H3-ComfyUI/web \
           /sana/models/minimax_h3/Sol-H3-ComfyUI/docs && \
    echo "$SANA_REV" > /sana/.sana_rev
RUN git init -q /comfyui && \
    git -C /comfyui remote add origin https://github.com/Comfy-Org/ComfyUI.git && \
    git -C /comfyui fetch -q --depth 1 origin "$COMFY_REV" && \
    git -C /comfyui checkout -q FETCH_HEAD && \
    rm -rf /comfyui/.git /comfyui/tests /comfyui/tests-unit /comfyui/custom_nodes && \
    mkdir /comfyui/custom_nodes && \
    echo "$COMFY_REV" > /comfyui/.comfy_rev

# ------------------------------------------------------------------ final
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# A C compiler for Triton (its CUDA launcher stub, the Sol-Attn fallback) and
# torch.compile's inductor; git for the sol-attn source dependency.
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends gcc g++ libc6-dev git && \
    rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# All dependencies (torch, diffusers, the kernels: several GB, plus
# nura-campfire) in their own layer, rebuilt only when pyproject.toml or the
# kernel wheel changes. The wheel goes where pyproject.toml's path source
# expects it. A locally built wheel is not byte-identical to this one, so a
# uv.lock from the host is not used: uv resolves and writes one here.
COPY pyproject.toml ./
COPY --from=sage / ./wheels/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project --refresh-package sageattention

COPY --from=sources /sana /opt/sana
COPY --from=sources /comfyui /opt/comfyui

# The worker: a small layer on top.
COPY README.md test_t2v.json test_i2v.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# The kernels link the torch C++ ABI they were built against, and the baked
# sources must be the ones the code pins.
RUN set -e; \
    want=$(.venv/bin/python -c 'from solh3.sana import SANA_REV, COMFY_REV; print(SANA_REV, COMFY_REV)'); \
    have="$(cat /opt/sana/.sana_rev) $(cat /opt/comfyui/.comfy_rev)"; \
    if [ "$want" != "$have" ]; then \
        echo "baked Sana/ComfyUI are $have, src/solh3/sana.py pins $want: update the Dockerfile ARGs" >&2; \
        exit 1; \
    fi; \
    torch=$(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("torch"))'); \
    if [ "$torch" != "$(cat wheels/PINS)" ]; then \
        echo "SageAttention was built against torch $(cat wheels/PINS), the worker resolves $torch: update TORCH_VERSION" >&2; \
        exit 1; \
    fi

# The deployment record Campfire reads out of the image. Importing the worker
# module imports neither torch nor diffusers (warm_up does), so this is quick.
RUN uv run --no-sync campfire-cli meta -o /campfire/WORKER-META.json

ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/root/.cache/huggingface \
    SOLH3_SANA_ROOT=/opt/sana \
    SOLH3_COMFY_ROOT=/opt/comfyui \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCHINDUCTOR_CACHE_DIR=/root/.cache/huggingface/sol-h3/inductor \
    TRITON_CACHE_DIR=/root/.cache/huggingface/sol-h3/triton \
    CUTE_DSL_CACHE_DIR=/root/.cache/huggingface/sol-h3/cute-dsl \
    QUACK_CACHE_DIR=/root/.cache/huggingface/sol-h3/quack
# The JIT caches (inductor, Triton, CuTe DSL for Sol-Attn, QuACK for Sol-H3-VAE)
# live on the HF volume so later boots reuse them.
# Campfire sets the listen port (7860) and the worker class to serve.
EXPOSE 7860
CMD ["campfire-cli", "serve"]
