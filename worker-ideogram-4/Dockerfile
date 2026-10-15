# syntax=docker/dockerfile:1
#
# Ideogram 4 (nf4) as a Campfire worker image: code and
# dependencies baked in, weights NOT. They are downloaded on first boot into
# HF_HOME, which campfire.yaml mounts from a shared volume, so every container
# (and every rebuild of this image) reuses one copy.
#
# Build from this directory:
#
#   docker build -t ideogram-4:latest .
#
# torch's cu128 wheels bundle the CUDA runtime, so the base needs no CUDA
# toolkit; the host's NVIDIA driver comes in through --gpus / CDI.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# A C compiler for Triton/Inductor: outlines' token-mask kernel (magic prompt)
# is torch.compile'd on first use, and falls back to slow eager mode without it.
RUN apt-get update -qq && \
    apt-get install -qqy --no-install-recommends gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/*

# The local-wheels flat index in pyproject.toml.
COPY --from=wheels . /wheels/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# All dependencies (torch, diffusers, transformers, bitsandbytes: several GB,
# plus nura-campfire) in their own layer, rebuilt only when pyproject.toml or the
# lockfile changes; the worker's code is not needed for it. With no uv.lock
# checked in, uv resolves and writes one here.
COPY pyproject.toml uv.lock* ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project --refresh-package nura-campfire

# The worker: a small layer on top.
COPY README.md test.json test_caption.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# The deployment record Campfire reads out of the image. Importing the worker
# module does not import torch (warm_up does), so this is quick.
RUN uv run --no-sync campfire-cli meta -o /campfire/WORKER-META.json

ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/root/.cache/huggingface
# Campfire sets the listen port (7860) and the worker class to serve.
EXPOSE 7860
CMD ["campfire-cli", "serve"]
