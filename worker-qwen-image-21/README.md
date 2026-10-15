# worker-qwen-image-21

A Campfire worker for
[Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1), built on the
`nura-campfire` SDK.
One pipeline serves text-to-image and image editing with up to 10 reference
images, native 2K output, and RGBA (transparent) results.

> **Model weights.** This repository contains no weights. On first launch the
> worker downloads [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)
> (about 31 GB) from Hugging Face. Those weights are distributed under their
> own license and terms, separate from this code; you are responsible for
> reviewing them and complying with their legal requirements, including any
> use restrictions, in your deployment.

```
worker-qwen-image-21/
  pyproject.toml            nura-campfire, diffusers 0.41, cu128 torch
  Dockerfile                the whole worker as one image (no weights)
  src/qwen_image_21/worker.py
  test.json                 a request for the __main__ smoke test
```

## Request

`POST /infer` with a `QwenImage21Job` (catalog model `qwen-image-2.1`):

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | The generation prompt, or the edit instruction |
| `references` | `[]` | 0-10 image URLs (or data URLs). Empty = text-to-image |
| `width`, `height` | derived | Both or neither; multiples of 32 |
| `resolution` | `1024` | Side length when width/height are omitted (2048 is native) |
| `steps` | `40` | Denoising steps |
| `cfg_scale` | `1.0` | True CFG; 1.0 = off, as Qwen recommends |
| `negative_prompt` | – | Only with `cfg_scale > 1` |
| `seed` | random | |
| `transparent` | `false` | RGBA output with a transparent background |
| `output_format` | `png` | `png`, `webp` or `jpeg` |

The result is the encoded image (`image/png` etc.). Progress is reported per
step; a cancel interrupts the sampler.

## Memory

bf16 weights are roughly 30 GB (7B DiT + Qwen3-VL 8B encoder). By default the
whole pipeline lives on the GPU (48 GB+). Set `QWEN_CPU_OFFLOAD=1` to use
`enable_model_cpu_offload()` on a 24-32 GB card. `QWEN_IMAGE_MODEL` overrides
the weights (id or path); `QWEN_SKIP_WARMUP_RUN=1` skips the start-up
generation.

## Run locally

```bash
uv sync
uv run campfire-cli serve                       # http://127.0.0.1:7860
curl -s -X POST localhost:7860/infer -d @test.json -o out.png
uv run python src/qwen_image_21/worker.py       # same, without the server
```

## Deploy to Campfire

The worker ships as one Docker image with its code and dependencies baked in,
so nothing is installed at boot. Build from this directory:

```bash
docker build -t qwen-image-21:latest .
```

The dependencies (torch, diffusers, transformers, nura-campfire) are their own
layer, so a code change rebuilds in seconds. Weights are
not in the image: the first boot downloads them (about 31 GB) into
`HF_HOME=/root/.cache/huggingface`, so mount a shared volume there and every
container and every rebuild reuses the one copy. Then list it in
`campfire.yaml`:

```yaml
workers:
  qwen-image-21:
    image: qwen-image-21:latest       # or a registry tag you pushed
    env:
      HF_TOKEN: hf_xxx
      # QWEN_CPU_OFFLOAD: "1"          # on a 24-32 GB card
    volumes:
      - hf-cache:/root/.cache/huggingface   # shared weights; never in the image

worker_groups:
  gpu0:
    docker: {gpus: all}               # podman: devices: [nvidia.com/gpu=all]
    workers:
      qwen-image-21: {}
```

Rebuilding the tag redeploys: Campfire sees the new image ID within seconds
and rolls the container over. Set `docker.boot_timeout_seconds` above the
first download's duration on a cold cache.
