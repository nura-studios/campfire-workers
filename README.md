# campfire-workers

GPU workers for Campfire, which runs models on your own GPUs and makes them
available in Showcraft. They are built on the
[`nura-campfire`](https://pypi.org/project/nura-campfire/) SDK.
Each worker is one Docker image with its code and dependencies baked in.
Model weights are not in the image: they download on first boot into a
shared Hugging Face cache volume.

| Worker | Model | Does |
|---|---|---|
| [worker-qwen-image-21](worker-qwen-image-21/README.md) | Qwen-Image-2.1 | Text-to-image, multi-reference editing, transparency |
| [worker-ideogram-4](worker-ideogram-4/README.md) | Ideogram 4 (nf4) | Design-focused text-to-image: typography, layout, palettes |
| [worker-ltx25](worker-ltx25/README.md) | LTX-2.5 | Text/image-to-video with audio, NVFP4 kernels for RTX 50xx |
| [worker-minimax-h3](worker-minimax-h3/README.md) | MiniMax-H3 | Text/keyframe-to-video with audio, on ComfyUI's engine |
| [worker-minimax-h3-sana](worker-minimax-h3-sana/README.md) | MiniMax-H3 (Sol-H3) | The same, ~80 s per clip on an RTX 5090: NVIDIA Sana's 8-step HyperFlow + FP8 + Sol-Attn runtime |

Each worker's README covers its request fields, memory needs, profiles and
deployment. This page walks through the simplest of them,
**worker-qwen-image-21**, as a template for building your own, and then
runs it under Campfire.

## Anatomy of a worker

```
worker-qwen-image-21/
  pyproject.toml                  dependencies: nura-campfire[gpu], diffusers, torch
  Dockerfile                      the whole worker as one image (no weights)
  src/qwen_image_21/worker.py     the request model and the worker class
  test.json                       a sample request
```

### pyproject.toml

A normal uv project. The SDK comes from PyPI; `[gpu]` adds VRAM reporting
to the worker's `/x/info`:

```toml
dependencies = [
    "nura-campfire[gpu]>=0.1.0",
    "diffusers==0.41.0",
    "torch",
    # ...
]
```

Pin the torch index your GPUs need (`cu128` here, for Blackwell) under
`[tool.uv.index]` / `[tool.uv.sources]`.

### worker.py

Two classes. The **job** is a pydantic model: the request body, its
validation, and the catalog entry that tells Showcraft about the model:

```python
from nura_campfire.catalog import CatalogJob, Display, ModelMeta

class QwenImage21Job(CatalogJob):
    __model__ = "qwen/qwen-image-2.1"          # the catalog model id
    __model_meta__ = ModelMeta(type="image", display=Display(name="Qwen Image 2.1", ...))

    prompt: str = Field(min_length=1, description="What to generate...")
    steps: int = Field(default=40, ge=1, le=100)
    seed: Optional[int] = None
    # ...
```

The **worker** loads the model once in `warm_up` and turns jobs into
outputs in `execute`:

```python
from nura_campfire import CampfireWorker, ImageOutput, OutputKind, campfire_function, campfire_worker

@campfire_worker(name="qwen-image-21", synchronous=False, max_batch_size=1, execution_timeout_sec=900)
class QwenImage21Worker(CampfireWorker[QwenImage21Job, OutputKind.IMAGE]):
    def warm_up(self, device: str) -> None:
        self._pipe = QwenImage21Pipeline.from_pretrained(...).to(device)

    def execute(self, job: QwenImage21Job) -> ImageOutput:
        return ImageOutput(self._generate(job), format="PNG")

    @campfire_function(model="qwen/qwen-image-2.1")
    def generate_qwen_image(self, job: QwenImage21Job) -> ImageOutput:
        """Generate an image from text, or edit the reference images."""
        return ImageOutput(self._generate(job), format="PNG")
```

Things worth copying from it:

- **Import heavy libraries inside `warm_up`**, not at module level. The
  image build imports the module to write the deployment record, and that
  should not load torch.
- **`synchronous=False`** for anything that takes more than a few seconds:
  Campfire queues the job and the worker posts the result back.
- **Progress and cancel**: report per step with `self._progress.report(...)`
  and check `self._job.cancelled()` (see the `callback_on_step_end` hook in
  `_generate`).
- **Inputs by URL**: reference images arrive as URLs and are fetched with
  `self._storage.download_images(...)`.
- **A `__main__` smoke test** that runs `test.json` without the server.

### Dockerfile

```dockerfile
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app

# Dependencies first, in their own layer: code changes don't rebuild it.
COPY pyproject.toml uv.lock* ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev --no-install-project

# Then the worker itself.
COPY README.md test.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev

# The deployment record Campfire reads out of the image without running it.
RUN uv run --no-sync campfire-cli meta -o /campfire/WORKER-META.json

ENV PATH="/app/.venv/bin:$PATH" HF_HOME=/root/.cache/huggingface
EXPOSE 7860
CMD ["campfire-cli", "serve"]
```

Campfire needs only two things from the image: `/campfire/WORKER-META.json`
and a `CMD` that serves the worker. It sets the port and the worker class
through the environment.

## Develop and test a worker

A worker is an HTTP server on its own, so you can test it without Campfire:

```bash
cd worker-qwen-image-21
uv sync
uv run campfire-cli serve                     # http://127.0.0.1:7860
curl -s -X POST localhost:7860/infer -d @test.json -o out.png
```

`POST /infer` takes the job as a flat JSON object, with the job model's
fields at the top level (see `test.json`, and each worker's README for
its fields). With no callback headers, the request waits for the job to
finish and the response body is the result itself: here a PNG. A body
that fails the job model's validation gets a 422 with the error, before
anything runs.

- To call one of the worker's `@campfire_function`s instead of `execute`,
  name it in an `X-Inferno-Function-Name` header (for example
  `generate_qwen_image`).
- `GET /x/info` describes the worker, including VRAM with the `[gpu]`
  extra. `GET /x/alive` is the health check.

`uv run python src/qwen_image_21/worker.py` runs `test.json` without the
server. It's the quickest loop while working on the model code.

Test the built image the same way before handing it to Campfire:

```bash
docker run --rm --gpus all -p 7860:7860 \
  -v hf-cache:/root/.cache/huggingface \
  worker-qwen-image-21:latest
```

(with Podman, `--device nvidia.com/gpu=all` in place of `--gpus all`).

## Run it under Campfire

1. **Build the worker image**:

   ```bash
   docker buildx build --load -t worker-qwen-image-21:latest worker-qwen-image-21
   ```

   `--load` puts the image in the engine's image store. Plain Docker Engine
   does that anyway, but a buildx builder with the `docker-container` driver
   (the usual setup with Podman) otherwise keeps the result to itself, and
   Campfire can't find the image.

2. **Configure.** Copy campfire.example.yaml to campfire.yaml.
   Add your Showcraft Local Models API key.

   The example already defines the `qwen-image-21` worker and runs
   it in the `gpu0` group. Add an `HF_TOKEN` if you have one,
   and set `QWEN_CPU_OFFLOAD: "0"` if you have >32GB VRAM.

3. **Start Campfire**:

   ```bash
   docker compose up -d
   ```

   Campfire registers itself with Showcraft, and the worker's models show
   up there. The dashboard is at http://localhost:3001. A worker starts
   when Showcraft sends it its first job (or at boot with `prewarm: true`). The first start
   downloads about 31 GB of weights into the `hf-cache` volume; later starts
   and rebuilds reuse them.

To redeploy a worker, rebuild the tag. Campfire notices the new image ID within
seconds and rolls the worker's containers onto it.

## Adding a worker

Copy `worker-qwen-image-21` and rename the package, the worker `name`, and
the job's `__model__`. Replace `warm_up` and `_generate` with your model's
code, and add a `workers:` entry and a worker-group slot in
`campfire.yaml`. For workers that need more than this, see:

- [worker-ideogram-4](worker-ideogram-4/README.md): a gated model
  (`HF_TOKEN`), 4-bit weights, and a system C compiler for `torch.compile`.
- [worker-ltx25](worker-ltx25/README.md): a multi-stage build that compiles
  CUDA kernels into a wheel, git dependencies, and profiles chosen by `env`.
- [worker-minimax-h3](worker-minimax-h3/README.md): a non-pip-installable
  engine (ComfyUI) baked in at a pinned commit, checked against the code at
  build time.
