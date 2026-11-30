# localai-campfire

Image and video models on macOS, Linux and Windows, as a Campfire worker
(`LocalAIWorker`). The worker runs no model itself: it forwards each job to
[LocalAI](https://github.com/mudler/LocalAI), which must already be running
on this machine (default `http://127.0.0.1:8080`), with the model installed.

One project serves every model. `LOCALAI_MODEL` names the LocalAI model, and
the worker offers the options that model takes and no others: a FLUX.2 model
gets reference images, a Wan image-to-video model requires a first frame,
MiniMax-H3 gets neither guidance nor a negative prompt.

On all three platforms the worker is a host process (`source: command`), run
by the native Campfire binary. There is no Docker image.

## What you need

- **LocalAI 5.0 or later**, reachable from this machine, with its image or
  video backends working on your GPU:
  - macOS (Apple Silicon) and Linux: `curl -sSL https://localai.io/install.sh | sh`,
    or a release binary, then `local-ai run`.
  - Windows: the native LocalAI build only runs text models. For images and
    video, run LocalAI in Docker Desktop or WSL2 with its port published
    (`docker run -p 8080:8080 --gpus all localai/localai:latest-gpu-nvidia-cuda-12`).
    The worker and Campfire still run natively and reach it on `localhost`.
- **The model**, installed in LocalAI: `local-ai models install flux.2-klein-4b`
  (or from LocalAI's web UI). `local-ai models list` shows the gallery.
- **[`uv`](https://docs.astral.sh/uv/)**, which runs the worker.
- **The native Campfire binary** for your platform, from this repo's
  [releases](https://github.com/nura-studios/campfire-workers/releases/latest).

## Configuration

| env | |
|---|---|
| `LOCALAI_MODEL` | Required. The model's id in LocalAI (`curl -s localhost:8080/v1/models`), e.g. `flux.2-klein-4b`. For a gallery model it is the gallery name. Case-sensitive. |
| `LOCALAI_PROFILE` | The profile (table below), for a model id the worker cannot place by name. |
| `LOCALAI_URL` | Where LocalAI listens. Default `http://127.0.0.1:8080`. |
| `LOCALAI_API_KEY` | Bearer token, for a server started with `LOCALAI_API_KEY`. |
| `LOCALAI_PRELOAD` | `1` loads the model when the worker starts instead of on its first job. |
| `LOCALAI_TIMEOUT` | Seconds one request may take. Default 7200: the first job also installs the backend and loads the model. |

## Profiles

The profile is read off the model id. Each has its own catalog id
(`localai/<profile>`), because each has its own request schema.

| profile | matches ids like | takes, besides the common fields |
|---|---|---|
| `flux-kontext` | `flux.1-kontext-dev` | up to 4 reference images |
| `flux2` | `flux.2-klein-4b`, `flux.2-dev` | up to 4 reference images |
| `flux` | `flux.1-dev-ggml`, `flux.1-schnell`, `flux.3-image-klein` | |
| `qwen-image-edit` | `qwen-image-edit-2509` | negative prompt, up to 3 reference images |
| `qwen-image` | `qwen-image-2.1-q4_k-ggml` | negative prompt |
| `z-image-turbo` | `Z-Image-Turbo` | (9 steps by default) |
| `z-image` | `z-image-diffusers` | negative prompt |
| `sd3` | `sd-3.5-large-ggml` | negative prompt |
| `image` | none: set `LOCALAI_PROFILE=image` | negative prompt |
| `wan` | `wan-2.1-t2v-1.3b-ggml` | `cfg_scale`, negative prompt |
| `wan-i2v` | `wan-2.1-i2v-14b-480p-ggml` | the same, and a required first frame |
| `wan-flf2v` | `wan-2.1-flf2v-14b-720p-ggml` | the same, plus a last frame |
| `ltx` | `ltx-2.3-22b-distilled-ggml` | `cfg_scale`, negative prompt, first/last frame |
| `minimax-h3` | `minimax-h3-fl2va-pruned-q4-ggml` | first/last frame |
| `minimax-h3-ref2va` | `minimax-h3-ref2va-pruned-q4-ggml` | up to 9 reference images |
| `video` | none: set `LOCALAI_PROFILE=video` | `fps`, `cfg_scale`, negative prompt, first/last frame |

The common fields are `prompt`, `width`, `height`, `steps` and `seed`; videos
add `frames` or `seconds`, rounded up to a length the model decodes (4k+1 for
Wan, 8k+1 for LTX, 17k+5 for MiniMax-H3). The seed used comes back in the
`X-LocalAI-Seed` header.

`steps` and `cfg_scale` are sent only when a job sets them. Otherwise the
model's own configuration in LocalAI (its YAML) decides, so that is the
place to change a model's defaults. Image guidance, sampler and scheduler
can only be set there: LocalAI's image endpoint takes none of them per
request.

`image` and `video` serve any other model LocalAI lists with that
capability, such as your own YAML for the `mlx-video` backend on a Mac. The
`video` profile leaves size, length and frame rate to the backend unless a
job sets them.

The exact schema of a profile:

```bash
LOCALAI_MODEL=flux.2-klein-4b uv run campfire-cli meta -w LocalAIWorker | jq '.metadata.job_schema | fromjson'
```

Not exposed: image-to-image from a source image, inpainting, upscaling, and
reference videos or audio for MiniMax-H3. To add a model family, add a spec
to `IMAGE_SPECS` or `VIDEO_SPECS` in
[`profiles.py`](src/localai_campfire/profiles.py).

## Running under Campfire

```bash
cp campfire.example.yaml campfire.yaml     # then set the API key and models
campfire -config campfire.yaml
```

[`campfire.example.yaml`](campfire.example.yaml) declares one `source: command`
worker per model, all running this project with a different `LOCALAI_MODEL`.
Campfire passes that env to both `campfire-cli meta` and `campfire-cli serve`,
so the schema it publishes is the one the worker validates against. The
workers share one slot, so one generation runs at a time.

Two things to set up around it:

- **Ports.** LocalAI's default port is 8080. The example puts Campfire on
  8081; or keep Campfire where it is, start LocalAI with
  `LOCALAI_ADDRESS=:8085` and set `LOCALAI_URL` to match.
- **Memory.** LocalAI keeps a model loaded after its job, and a second model
  loads next to the first. Start it with `LOCALAI_MAX_ACTIVE_BACKENDS=1` to
  keep one at a time, and `LOCALAI_WATCHDOG_IDLE=true` to unload an idle
  one. Leave the busy watchdog off, or raise its timeout: it stops long
  video generations.

When a worker starts it checks that LocalAI is up, lists the model, and
agrees it is that kind of model; if not, it fails with what LocalAI does
have.

LocalAI reports no progress during a generation, so a job shows only how
long it has been running. Cancelling a job stops the model's backend in
LocalAI (`POST /backend/shutdown`), since closing the connection does not
stop a generation; the next job loads the model again.

## Tests

```bash
uv run pytest
```

They run against a fake LocalAI, so they need no model.
