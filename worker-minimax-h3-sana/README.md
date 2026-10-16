# worker-minimax-h3-sana

A Campfire worker for [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
on NVIDIA's **Sol-H3 one stage** runtime from
[NVlabs/Sana `sol-engine`](https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/Sol-H3-ComfyUI),
built on the `nura-campfire` SDK. Text-, keyframe- and reference-image-to-video,
5-second clips with the stereo soundtrack H3 generates in the same pass, about
**80 s per 1344x768 clip on an RTX 5090** (vs. several minutes for 20 steps
in [worker-minimax-h3](../worker-minimax-h3/README.md)).

> **Model weights.** This repository contains no weights. On first launch the
> worker downloads them from Hugging Face —
> [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) (the
> 66 GB `transformer` and the 66 GB `transformer_ref`, streamed and converted,
> plus 11 GB of VAEs and configs),
> [`videorebirth/hyperflow`](https://huggingface.co/videorebirth/hyperflow)
> (2.8 GB),
> [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3)'s
> NVFP4 text encoder (15.7 GB) and
> [`Efficient-Large-Model/Sol-H3-VAE`](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE)
> (6.5 GB) — and derives merged FP8 checkpoints from them. Those weights are
> distributed under their own licenses and terms, separate from this code; you
> are responsible for reviewing them and complying with their legal
> requirements, including any use restrictions, in your deployment. MiniMax's
> H3 Community Licence in particular restricts where the model may be deployed
> and reaches the model's outputs; read it before deploying.

```
worker-minimax-h3-sana/
  pyproject.toml          nura-campfire, torch 2.12 cu130, diffusers 0.40, sol-attn, SageAttention,
                          FlashAttention-4 + QuACK (Sol-H3-VAE), ComfyUI's runtime deps (Qwen)
  Dockerfile              the whole worker as one image: SageAttention built for sm_120, Sana and
                          ComfyUI baked in at pinned commits (no weights)
  scripts/build_sage_wheel.sh   the SageAttention wheel for local `uv sync` (runs the Dockerfile stage)
  src/solh3/sana.py       the pinned Sana / ComfyUI checkouts and their import paths
  src/solh3/prepare.py    first boot: downloads, the merged FP8 DiT, the exact AdaLN table
                          (python -m solh3.prepare runs it ahead of time)
  src/solh3/engine.py     SolH3Engine: Sana's HyperFlow engine + Qwen session behind a request API,
                          host/GPU memory fitting. No Campfire imports (python -m solh3.engine)
  src/solh3/worker.py     SolH3Worker: request schema, file staging, progress, catalog binding
                          (minimax/minimax-h3-sol)
  src/solh3/qwen_overlay/ a torchaudio stand-in for the Qwen process (see Dependencies)
  test_t2v.json, test_i2v.json   requests for the __main__ smoke test
```

## What runs

Sana's `sol_h3_engine/hyperflow_worker.py` (the engine behind Sol-H3 Studio's
"one stage" profile), configured as that profile is:

| Part | What | Where it lives |
|---|---|---|
| DiT | MiniMax-H3 `transformer/` with Video Rebirth's **HyperFlow 8-step LoRA** merged in; the 300 block linears **FP8 W8A8** (per-tensor e4m3), token refiner BF16 | 21 GB in pinned host RAM, streamed to the card one block at a time (diffusers group offload); top-level params resident |
| AdaLN | each block's `adaln_proj` (26 GB BF16) replaced by an **exact table** of its outputs for the 16 (timestep, endpoint) pair sets the 8-step schedule produces | 387 MB, with the blocks |
| Reference DiT | MiniMax-H3's separate `transformer_ref` (Ref2VA), converted the same way; its table holds the 8 fl2va pair sets, which image-reference requests share | 21 GB on disk; **swapped** with the main DiT on demand (only one fits in host RAM) |
| Attention | **Sol-Attn** sparse attention (steps 3-8, blocks 2-49, tau 1.0, diag threshold); **SageAttention 2++** for the dense rest | — |
| Compile | regional `torch.compile` of each block kind; attention stays an opaque op | `TORCHINDUCTOR_CACHE_DIR` |
| Text | Qwen3-VL-32B **NVFP4-AWQ** on ComfyUI's loader, in its own process | parked in host RAM between requests, 15.7 GB |
| Video decode | **Sol-H3-VAE**, a distilled 24-layer noncausal decoder (38 dB vs. the H3 VAE decoder on generated 768p) | pinned host RAM, on the card only to decode |
| Audio | the original H3 audio VAE | pinned host RAM |

Every request is 8 DiT forwards over 124 latent-grid frames, written as the
first 121 (5.04 s at 24 fps), H.264 + AAC stereo at 32 kHz.

HyperFlow is distilled, Sol-Attn is approximate and the weights are FP8, so
output differs from the 50-step BF16 model: same composition and subject,
different realisation (Sana's validation compares them visually, no metric
equivalence). For the undistilled model, use worker-minimax-h3.

## Request

`POST /infer` with a `SolH3Job` (catalog model `minimax/minimax-h3-sol`):

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | The shots and the audio (dialogue, effects, music) in one block |
| `first_frame` | – | Keyframe image URL (or data URL) the clip starts from; stretched onto the canvas |
| `last_frame` | – | Keyframe the clip ends on; cover-cropped when there is a first frame, stretched when alone |
| `reference_images` | `[]` | Up to 9 images (subjects, objects, scenes) the prompt refers to as `<Picture 1>`, `<Picture 2>`, … Not combined with keyframes |
| `resolution` | `768p` | `768p` (1344x768 at 16:9) or `480p` (864x480), at the keyframe's aspect ratio when there is one |
| `width`, `height` | derived | Both or neither, multiples of 32, at most 1344x768 worth of pixels; override `resolution` |
| `seed` | `42` | |

A reference request runs `transformer_ref`. The engine keeps one FP8 DiT in host
RAM and swaps on the first request of the other kind (~20 s with the checkpoint
in the page cache, about a minute from disk, each way), so a mixed queue pays
it per switch; consecutive requests of one kind do not. Qwen sees each
reference at the canvas's pixel budget; the canvas is the preset at 16:9
unless `width`/`height` are given.

There is no step count, clip length, or guidance: HyperFlow's grid is 8 steps,
the schedule and the AdaLN table cover 5-second clips, and guidance is
distilled into the weights. Sol-H3 validated 16:9 at 768p and 480p; other
aspect ratios use the model's own canvas rule and compile once per new shape.

## Performance (RTX 5090, WSL2, 47 GB host RAM)

Text-to-video, 1344x768, 121 frames + audio, model loaded:

| Phase | Time |
|---|---:|
| Qwen NVFP4 encode (onload / encode / park) | 3-6 s |
| 8 DiT steps | ~60 s |
| Sol-H3-VAE decode | 11 s |
| audio decode + MP4 | 2 s |
| **request → MP4** | **~75-80 s** |

Warm, other requests: first-frame 640x480 31 s; reference 864x480 36 s (+20 s
when it swaps the DiT in).

Sana reports 59-67 s for the same profile on a native-Linux 5090 host with
90 GB of RAM (`Sol-H3-ComfyUI/docs/validation.md`), and 989 s for the
original 50-step BF16 model. Boot: ~50 s to load, then a warm-up request that
compiles the DiT blocks and the decoder's kernels (~4 min the first time;
the JIT caches on the volume make later boots faster, see
[Prepare the volume](#prepare-the-volume-before-campfire-launches-it)).

## Memory

Sol-H3 was validated on a 90 GB host. This worker fits it in **~46 GB of host
RAM** and a 32 GB card (`engine.py`, `_lean_host_memory`):

- **Exactly sized pinned memory.** `Tensor.pin_memory()` rounds every block to
  a power of two (a 70 MB FP8 weight takes 128 MB): the DiT, VAEs and decoder
  (27.5 GB) took 42.5 GB of locked RAM. Each offload group / module is packed
  into one buffer page-locked with `cudaHostRegister` instead.
- **No double copy at load.** diffusers' group offload keeps the pageable
  original of every DiT tensor beside its pinned copy until the first forward;
  the module is pointed at the pinned copy right away.
- **No H3 VAE decoder** when Sol-H3-VAE decodes (9.7 GB fp32 that never runs).
- **Decoder weights off the card while decoding.** The fast decoder builds its
  own bf16 weights; its 6.5 GB fp32 module goes back to host RAM before the
  ~27 GB decode, which otherwise overruns a card a display shares.

Resident: ~29 GB pinned + the 15.7 GB parked Qwen (pageable; a little of it
pages to swap on a 47 GB host). 64 GB of host RAM is comfortable.

## Knobs (`env:` in campfire.yaml)

| Variable | Default | |
|---|---|---|
| `SOLH3_FAST_VAE` | `1` | `0`: decode with the original H3 VAE (~10 s slower, +3 GB host RAM) |
| `SOLH3_SOL_ATTN` | `1` | `0`: dense attention everywhere |
| `SOLH3_DENSE_ATTN` | `sage2pp` | `native` (SDPA) for the dense share |
| `SOLH3_COMPILE` | `1` | regional `torch.compile` |
| `SOLH3_DIT_ONLOAD` | `0` | `1`: whole DiT on the card while denoising instead of block streaming |
| `SOLH3_WARMUP` | `1` | `0`: skip the warm-up request (the first job then compiles) |
| `SOLH3_REFERENCE` | `1` | `0`: no reference images; skips `transformer_ref` (66 GB download, 21 GB on disk, 11 min of first boot) |
| `SOLH3_DATA_DIR` | `$HF_HOME/sol-h3` | where the FP8 DiT, links and caches go |

## First boot

`prepare.py` builds the FP8 HyperFlow DiT once, into `$HF_HOME/sol-h3/` (the
recipe of Sana's `convert_fp8.py` + `build_adaln_table.py`, reworked to
stream): the 14 BF16 shards are downloaded one at a time to a temporary
directory (the HF cache's copy is used if there is one), merged with the LoRA
on the GPU (`W + B @ A` in fp32), quantised, and deleted; `adaln_proj` is set
aside and replaced by the table, computed with the official module one call
per forward's batch (block 0's replay is checked bit for bit). The pair sets
come from HyperFlow's own planning functions and the real schedulers; the
engine refuses any forward whose pair set is not in the table. The same runs
for `transformer_ref`. About 25 min and ~150 GB of downloads at 120 MB/s
(13 min / 85 GB without reference mode); the result is 2 x 21 GB.

## Dependencies

- torch 2.12.0+cu130, Triton 3.7, Transformers 5.12.1, Diffusers 0.40 — the
  stack Sol-H3 validated. Driver ≥ 580 (CUDA 13), an SM120 card (Sana's Qwen
  session checks for one).
- `sol-attn` from the same Sana commit (`SANA_REV` in `sana.py`, the
  Dockerfile and `pyproject.toml`; the build checks the first two match).
- SageAttention 2.2 is source-only: the Dockerfile's `sage` stage builds it
  for sm_120 with CUDA 13.0; `scripts/build_sage_wheel.sh` runs that stage for
  local work.
- Sol-H3-VAE's SM120-guarded FlashAttention-4 kernel is a copy of
  `flash_fwd.py` at the FA4 source rev Sana pins (`14c3779`), so FA4 comes from
  that commit with its CuTe DSL (`nvidia-cutlass-dsl[cu13]==4.6.0.dev0` — the
  cu13 libs matter, FA4 picks its NVVM API by the DSL's CUDA version) and
  QuACK 0.5.3. FA4 4.0.0b19 from PyPI fails to compile it.
- ComfyUI v0.30.0 (Sana's validated rev) for the NVFP4 Qwen loader, in its own
  process, with `comfy-kitchen==0.2.26` / `comfy-aimdo==0.4.11`. Its
  `comfy.sd` imports torchaudio for unrelated models and torch 2.12 has no
  torchaudio build: the Qwen process gets a stand-in (`qwen_overlay/`) that
  raises if anything uses it.

## Run locally

```bash
scripts/build_sage_wheel.sh          # once: the SageAttention wheel into wheels/
uv sync
uv run python -m solh3.prepare       # optional: first-boot preparation ahead of time

uv run python -m solh3.engine --prompt "a corgi surfing at sunset, waves crashing, gulls" --output t2v.mp4
uv run python -m solh3.engine --prompt "the camera pushes in" --first-frame frame.png --resolution 480p
uv run python -m solh3.engine --prompt "The woman from <Picture 1> walks into <Picture 2>" --reference a.png --reference b.png

uv run python -m solh3.worker test_t2v.json
uv run python -m solh3.worker test_i2v.json frame.png   # inlines the image as the first keyframe

uv run campfire-cli serve                               # http://127.0.0.1:7860
curl -s -X POST localhost:7860/infer -d @test_t2v.json -o out.mp4
```

A bare `POST /infer` (no callback headers) waits at most 60 s — the SDK's
`SYNC_TIMEOUT_SEC` — and then answers 504 while the job runs on to
completion in the worker. A clip takes longer than that, so use the
`__main__` runs above for local results; Campfire itself queues jobs and
takes the result by callback, which has no such limit.

Outside Docker the Sana and ComfyUI checkouts are fetched into
`~/.cache/sol-h3/`; `SOLH3_SANA_ROOT` / `SOLH3_COMFY_ROOT` point at existing
ones.

## Deploy to Campfire

```bash
docker buildx build --load -t worker-minimax-h3-sana:latest .
```

```yaml
docker:
  boot_timeout_seconds: 3600              # the first boot downloads ~150 GB and builds two FP8 DiTs

workers:
  minimax-h3-sana:
    image: worker-minimax-h3-sana:latest
    pull_policy: never
    volumes:
      - hf-cache:/root/.cache/huggingface # weights, the FP8 DiT and compile caches

worker_groups:
  gpu0:
    workers:
      minimax-h3-sana:
        required_resource: 1.0            # the whole 32 GB card
```

The worker needs the whole card and ~46 GB of host RAM while loaded; give it
its own resource unit rather than sharing a GPU.

### Prepare the volume before Campfire launches it

The first boot downloads ~150 GB, builds the two FP8 DiTs (~25 min) and compiles
the DiT blocks, which is long for a boot timeout and for whoever sent the
first job. Run the image once by hand against the **same volume** Campfire
mounts (`hf-cache` above), with Campfire's worker stopped so the card and
host RAM are free:

```bash
# Downloads + the FP8 DiTs and AdaLN tables only (needs the GPU for the merge;
# add --no-reference if the worker runs with SOLH3_REFERENCE=0):
docker run --rm --device nvidia.com/gpu=all \
  -v hf-cache:/root/.cache/huggingface \
  worker-minimax-h3-sana:latest python -m solh3.prepare

# ...or all of it: prepare, load, and one 768p clip, which also fills the
# torch.compile cache (TORCHINDUCTOR_CACHE_DIR is on the volume):
docker run --rm --device nvidia.com/gpu=all \
  -v hf-cache:/root/.cache/huggingface -e SOLH3_WARMUP=0 \
  worker-minimax-h3-sana:latest \
  python -m solh3.engine --prompt "A calm lake at dawn. overall_soundscape: soft wind." --output /tmp/warm.mp4
```

(Docker with the NVIDIA runtime: `--gpus all` instead of `--device`.) Both
are idempotent: a prepared volume is detected (`sol-h3/hyperflow-fp8-*/PREPARED`)
and skipped. The image points every JIT cache at the volume
(`sol-h3/{inductor,triton,cute-dsl,quack}`), so Campfire's boots then take
~1 min to load plus a warm-up request that mostly reuses compiled code. The
one exception is Sol-H3-VAE's SM120-guarded FlashAttention-4 kernel: Sana's
guard deliberately compiles it into an in-memory cache, so each boot's
warm-up compiles it again. `SOLH3_WARMUP=0` in campfire.yaml moves the
warm-up's cost to the first job instead.
A new `RECIPE`, Sana rev or LoRA pin in `prepare.py` builds into a new
`hyperflow-fp8-<hash>` directory; delete the old one by hand.
