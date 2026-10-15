# worker-ideogram-4

A Campfire worker for [Ideogram 4](https://github.com/ideogram-oss/ideogram4)
(the nf4 checkpoint), built on the `nura-campfire` SDK. It does design-focused
text-to-image: typography, layout from bounding boxes, and color-palette
control, up to 2048 px on a side.

> **Model weights.** This repository contains no weights. On first launch the
> worker downloads
> [`ideogram-ai/ideogram-4-nf4-diffusers`](https://huggingface.co/ideogram-ai/ideogram-4-nf4-diffusers)
> (about 16 GB) from Hugging Face. The repository is gated: accept its license
> on the model page and give the worker an `HF_TOKEN` of that account. The
> weights are distributed under the **Ideogram 4 Non-Commercial** license,
> separate from this code; you are responsible for reviewing it and complying
> with its terms, including its use restrictions, in your deployment.

```
worker-ideogram-4/
  pyproject.toml            nura-campfire, diffusers 0.41, bitsandbytes, cu128 torch
  Dockerfile                the whole worker as one image (no weights)
  src/ideogram_4/worker.py
  test.json                 a plain-prompt request (magic prompt on)
  test_caption.json         a JSON-caption request (magic prompt off)
```

## Prompts and magic prompt

Ideogram 4 is trained only on structured JSON captions (a high-level
description, a style block, and a list of positioned text and object
elements; see Ideogram's
[prompting guide](https://github.com/ideogram-oss/ideogram4/blob/main/docs/prompting.md)).
`magic_prompt` picks how a request gets one:

- **on** (default): `prompt` is plain text, and the worker expands it into a
  caption for the requested aspect ratio. The expansion runs on the GPU, on
  the pipeline's own Qwen3-VL encoder with a small LM head grafted on,
  schema-constrained by `outlines`.
- **off**: `prompt` must already be a JSON caption. A prompt that is not a
  JSON object is rejected when the request is validated.

Either way the caption's keys are put into Ideogram's canonical order before
encoding. The caption used is logged.

## Request

`POST /infer` with an `Ideogram4Job` (catalog model `ideogram-4`):

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | Plain text, or a JSON caption with `magic_prompt` off |
| `magic_prompt` | `true` | Expand `prompt` into a JSON caption first |
| `width`, `height` | `1024` | 256-2048, multiples of 16, aspect ratio at most 6:1 |
| `preset` | `quality_48` | `quality_48`, `default_20` or `turbo_12` (Ideogram's sampler presets) |
| `seed` | random | Also seeds the magic prompt |
| `output_format` | `png` | `png`, `webp` or `jpeg` |

The presets are Ideogram's: guidance 7 for all but the last 3 / 2 / 1 steps,
which "polish" at guidance 3, with a resolution-aware logit-normal schedule.
The result is the encoded image (`image/png` etc.). Progress is reported per
step; a cancel interrupts the sampler.

## Memory

Everything lives on the GPU: two 9.3B transformers (conditional and
unconditional branch, about 5.2 GB each in nf4), the Qwen3-VL 8B encoder
(5.5 GB in nf4), the VAE, and the magic-prompt caption head (1.2 GB): about 17 GB of
weights. nf4 needs CUDA (bitsandbytes), and the worker refuses to start
without a GPU.

Activations grow with resolution. On a 32 GB RTX 5090 (`nvidia-smi`, so
including the allocator's cache): 19 GB loaded and idle, 28 GB after a
1024x1536 job, and 2048x2048 fills the card. Times there, as measured: magic
prompt about 25 s; 1024x1536 at `default_20` about 55 s of sampling;
2048x2048 at `quality_48` about 9.5 minutes. 24 GB cards are limited to
smaller sizes.

| var | default | meaning |
|---|---|---|
| `HF_TOKEN` | – | Hugging Face token with access to the gated weights |
| `IDEOGRAM_MODEL` | `ideogram-ai/ideogram-4-nf4-diffusers` | weights (id or path) |
| `IDEOGRAM_WARMUP_RUN` | `0` | `1` runs a small generation at start-up, before reporting ready |

## Run locally

```bash
uv sync
HF_TOKEN=hf_xxx uv run campfire-cli serve       # http://127.0.0.1:7860
curl -s -X POST localhost:7860/infer -d @test.json -o out.png
curl -s -X POST localhost:7860/infer -d @test_caption.json -o out.png
uv run python src/ideogram_4/worker.py          # same, without the server
```

A plain `/infer` waits at most 60 s for the result and answers 504 after
that, which a magic-prompt or 2K request exceeds. Under Campfire the worker
is asynchronous (jobs report through a callback), so the limit only applies
to these direct calls; use `test_caption.json` or a small `turbo_12` request
to try it this way.

## Deploy to Campfire

The worker ships as one Docker image with its code and dependencies baked in,
so nothing is installed at boot. Build from this directory:

```bash
docker build -t ideogram-4:latest .
```

The dependencies (torch, diffusers, transformers, bitsandbytes,
nura-campfire) are their own layer, so a code change rebuilds in seconds.
Weights are not in the image: the first boot downloads them (about 17 GB)
into `HF_HOME=/root/.cache/huggingface`, so mount a shared volume there and
every container and every rebuild reuses the one copy. Then list it in
`campfire.yaml`:

```yaml
workers:
  ideogram-4:
    image: ideogram-4:latest          # or a registry tag you pushed
    env:
      HF_TOKEN: hf_xxx                # an account that accepted the license
    volumes:
      - hf-cache:/root/.cache/huggingface   # shared weights; never in the image

worker_groups:
  gpu0:
    docker: {gpus: all}               # podman: devices: [nvidia.com/gpu=all]
    workers:
      ideogram-4: {}
```

Rebuilding the tag redeploys: Campfire sees the new image ID within seconds
and rolls the container over. Set `docker.boot_timeout_seconds` above the
first download's duration on a cold cache.
