#!/bin/sh
# Build the SageAttention 2.2 wheel (sm_120, against the pinned torch) into
# wheels/, for `uv sync` outside Docker. Runs the Dockerfile's `sage` stage, so
# the wheel is the one the image builds.
set -e
cd "$(dirname "$0")/.."
docker buildx build --target sage --output type=local,dest=wheels .
ls -l wheels
