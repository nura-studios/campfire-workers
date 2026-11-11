# h3-campfire

MiniMax-H3 video + audio generation on Apple Silicon, as a Campfire worker
(`minimax-h3`, class `H3Worker`). Each job runs the native `h3` binary always with `--ssd-streaming`
(original BF16 DiT streamed from SSD, ~2 GiB resident instead of ~36 GiB).

Uses [h3.c](https://github.com/antirez/h3.c) and expects it to be built with weights downloaded, and paths specified in environment variables in campfire.yaml:

| | default | override |
|---|---|---|
| binary | `../h3` | `H3_BIN` |
| weights | `../MiniMax-H3` | `H3_MODEL_DIR` |

The catalog function `generate_minimax_h3` binds the model
`nura/minimax-h3-metal` ("MiniMax H3 (Metal)", type `video`), so Campfire lists
it under `GET /models` and clients can send `"model": "nura/minimax-h3-metal"`
instead of `worker_name`. It is deliberately not the cloud worker's
`nura/minimax-h3`: that binding takes a different job schema.

`ffmpeg` and `ffprobe` must be on `PATH`. `warm_up` checks all of this and runs
`h3 --info` before the worker reports ready.

## Running under Campfire (no Docker)

```bash
campfire -config campfire.yaml
```

[`campfire.yaml`](campfire.yaml) declares the worker as a `source: command`
process; state, the API key and worker logs go to `tmp/campfire/`.

## Job fields

Everything maps onto an `h3` flag; validation mirrors `h3_valid_params`, so a
bad job fails before any weights load.

| field | h3 flag | default / range |
|---|---|---|
| `prompt` | `-p` | required |
| `width`, `height` | `--width/--height` | 864x480; multiples of 32, ≤ 768·1344 px |
| `render_width`, `render_height` | `--render-width/--render-height` | same aspect, ≤ output |
| `frames` *or* `seconds` | `--frames` / `--seconds` | 56; aligned up to 17k+5, ≤ 362 |
| `steps` | `--steps` | 20 (2–200) |
| `reuse` | `--reuse` | 1 (1–3) |
| `layers` | `--layers` | 50 (35–50) |
| `core_reuse` | `--core-reuse` | 1 (1–6; not with `reuse` > 1) |
| `token_reduction` | `--token-reduction` | false |
| `seed` | `--seed` | random; returned in `X-H3-Seed` |
| `first_frame`, `last_frame` | `--first-frame/--last-frame` | URL, data URL or `FileUrl` |
| `references[]` | `--ref-image`, `--ref-video`, `--ref-silent-video`, `--ref-video-audio`, `--ref-audio` | ordered; `{kind, url, audio_url?}`; ≤ 9 images, 3 videos, 3 audio; not with frame anchors |
| `ref_image_size` | `--ref-image-size` | `match` / `max` |
| `debug_flags[]` | `--use-reference-rope`, `--use-slower-*` | kernel comparison switches |

Not exposed: `--use-int8-row-fc2` (incompatible with SSD streaming), and the
terminal/debug-output options (`--show`, `--zoom`, `--frames-dir`, `--info`,
`--profile`). There is deliberately no `profile` field: Showcraft treats any
field by that name as a speed/quality tier and fills it with `"quality"`.

Progress is parsed from h3's phase counters (text encoder, transformer load,
denoise steps, VAE) and reported through Campfire. Cancelling a job signals
h3's process group, ffmpeg children included.

## Tests

```bash
uv run pytest
```
