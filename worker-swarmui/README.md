# swarmui-campfire

Image and video models on Windows, Linux and macOS, as a Campfire worker
(`SwarmUIWorker`). The worker runs no model itself: it forwards each job to
[SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI), which must already be
running on this machine (default `http://127.0.0.1:7801`), with the model in
its models folder.

One project serves every model. `SWARMUI_MODEL` names the SwarmUI model, and
the worker offers the options that model takes and no others, with the
settings its family needs: FLUX runs at CFG 1 with no negative prompt, a
FLUX.2 klein takes 8 steps and reference images, a Wan image-to-video model
requires a first frame.

On all three platforms the worker is a host process (`source: command`), run
by the native Campfire binary. There is no Docker image. SwarmUI runs
natively on Windows, which makes this the worker to use there.

## What you need

- **SwarmUI**, installed and running, with a working backend (its built-in
  ComfyUI): `install-windows.bat` from its release on Windows,
  `install-linux.sh` on Linux, the `launch-macos.sh` route on Apple Silicon.
  See SwarmUI's README. For a server with no browser window, launch it with
  `--launch_mode none`.
- **The models**, downloaded in SwarmUI (its Models tab, or files placed in
  its models folder). SwarmUI's `docs/Model Support.md` and
  `docs/Video Model Support.md` say which files each family needs.
- **[`uv`](https://docs.astral.sh/uv/)**, which runs the worker.
- **The native Campfire binary** for your platform, from this repo's
  [releases](https://github.com/nura-studios/campfire-workers/releases/latest).

## Configuration

| env | |
|---|---|
| `SWARMUI_MODEL` | Required. The model as SwarmUI's Models tab names it: the file's path under the models folder, e.g. `Flux/flux1-dev.safetensors`. `.safetensors` may be left off; other extensions may not. |
| `SWARMUI_PROFILE` | The profile (table below), for a file the worker cannot place by name. |
| `SWARMUI_URL` | Where SwarmUI listens. Default `http://127.0.0.1:7801`. SwarmUI moves to another port if 7801 is taken: check its log. |
| `SWARMUI_BASE_MODEL` | Image-to-video only: the image model SwarmUI requires on the request. It is not run. Default: the first image model SwarmUI lists. |
| `SWARMUI_SWAP_MODEL` | Wan 2.2 14B only: the low-noise file that takes over from `SWARMUI_MODEL` (the high-noise one) halfway. |
| `SWARMUI_AUTHORIZATION` | The `Authorization` header, for a server with one required in its network settings. Not needed from localhost. |
| `SWARMUI_PRELOAD` | `1` loads the model when the worker starts instead of on its first job. |
| `SWARMUI_STALL_TIMEOUT` | Seconds SwarmUI may stay silent mid-job. Default 1800. |

## Profiles

The profile is read off the model's file name, then checked against the
architecture SwarmUI detected for the file when the worker starts. Each has
its own catalog id (`swarmui/<profile>`), because each has its own request
schema.

| profile | matches files like | steps / CFG | also takes |
|---|---|---|---|
| `flux-kontext` | `flux1-kontext-dev` | 20 / 1 | up to 4 reference images |
| `flux2-klein` | `flux-2-klein-4b` | 8 / 1 | up to 6 reference images |
| `flux2` | `flux2-dev` | 20 / 1 | up to 6 reference images |
| `flux-schnell` | `flux1-schnell` | 4 / 1 | |
| `flux` | `flux1-dev` | 20 / 1 | |
| `qwen-image-edit` | `qwen_image_edit_2509` | 20 / 1 | up to 3 reference images |
| `qwen-image-2` | `qwen-image-2.1` | 20 / 1 | up to 10 reference images |
| `qwen-image` | `qwen_image_fp8` | 20 / 4 | `cfg_scale`, negative prompt; 1328 px default |
| `z-image-turbo` | `z_image_turbo` | 8 / 1 | |
| `z-image` | `z-image-base` | 20 / 4 | `cfg_scale`, negative prompt |
| `sd3` | `sd3.5_large` | 28 / 4.5 | `cfg_scale`, negative prompt |
| `sdxl` | `sd_xl_base_1.0` | 20 / 7 | `cfg_scale`, negative prompt |
| `chroma` | `chroma-unlocked` | 26 / 3.5 | `cfg_scale`, negative prompt |
| `image` | none: set `SWARMUI_PROFILE=image` | SwarmUI's | `cfg_scale`, negative prompt |
| `wan` | `wan2.1_t2v_1.3B` | 20 / 6 | `cfg_scale`, negative prompt |
| `wan-i2v` | `wan2.2_i2v_high_noise_14B` | 20 / 4 | the same, and a required first frame |
| `wan-flf2v` | `wan2.1_flf2v_720p_14B` | 20 / 4 | the same, plus a last frame |
| `wan-ti2v` | `wan2.2_ti2v_5B` | 20 / 3.5 | `cfg_scale`, negative prompt, optional first frame |
| `hunyuan-video` | `hunyuan_video_t2v_720p` | 20 / 1 | |
| `hunyuan-video-15` | `hunyuanvideo1.5_720p_t2v` | 20 / 6 | `cfg_scale`, negative prompt, optional first frame |
| `ltx` | `ltx-video-2b-v0.9.5` | 20 / 3 | `cfg_scale`, negative prompt, first/last frame |
| `ltx2` | `ltx-2-19b-dev` | 20 / 4 | the same; the clip has a soundtrack |
| `minimax-h3` | `minimax_h3_fl2va` | 20 / 1 | first/last frame; soundtrack |
| `minimax-h3-ref2va` | `minimax_h3_ref2va` | 20 / 1 | up to 9 reference images; soundtrack |
| `video` | none: set `SWARMUI_PROFILE=video` | SwarmUI's | `fps`, `cfg_scale`, negative prompt; text-to-video only |

Every profile takes `prompt`, `width`, `height`, `steps` and `seed`; videos
add `frames` or `seconds`, rounded up to a length the model decodes (4k+1
for Wan and HunyuanVideo, 8k+1 for LTX, 17k+5 for MiniMax-H3). Videos come
back as H.264 MP4. The seed used comes back in the `X-SwarmUI-Seed` header.

The steps and CFG in the table are the defaults the worker sends, because
SwarmUI's own (20 steps, CFG 7, 512x512) suit few of these models. They fit
the standard checkpoints; for a variant that wants others (a base FLUX.2
klein, a distilled LTX-2, a Wan with a speed LoRA merged in), use a job's
`steps` and `cfg_scale`, or the generic `image` / `video` profile. Sampler,
scheduler and sigma shift are left to SwarmUI's per-model defaults.

The exact schema of a profile:

```bash
SWARMUI_MODEL=Flux/flux1-dev.safetensors uv run campfire-cli meta -w SwarmUIWorker | jq '.metadata.job_schema | fromjson'
```

Not exposed: LoRAs, image-to-image from an init image, inpainting,
ControlNets, refiners and upscaling, and reference videos or audio for
MiniMax-H3. To add a model family, add a spec to `IMAGE_SPECS` or
`VIDEO_SPECS` in [`profiles.py`](src/swarmui_campfire/profiles.py).

### Image-to-video

SwarmUI runs image-to-video as a second stage after an image model, and
wants an image model named on every request. A job with a `first_frame`
therefore goes out with that image as the init image, the video model as
SwarmUI's `videomodel`, and `SWARMUI_BASE_MODEL` as the image model, which
SwarmUI skips. So SwarmUI needs at least one image model installed, any one,
for a video worker that takes a first frame.

## Running under Campfire

```bash
cp campfire.example.yaml campfire.yaml     # then set the API key and models
campfire -config campfire.yaml
```

[`campfire.example.yaml`](campfire.example.yaml) declares one `source: command`
worker per model, all running this project with a different `SWARMUI_MODEL`.
Campfire passes that env to both `campfire-cli meta` and `campfire-cli serve`,
so the schema it publishes is the one the worker validates against. The
workers share one slot, so one generation runs at a time; SwarmUI loads and
swaps the models itself, and unloads an idle one after ten minutes.

When a worker starts it checks that SwarmUI is up with a working backend,
lists the model, and agrees with SwarmUI's architecture for it; if not, it
fails with what SwarmUI does have, or the profile to set.

Jobs are sent with SwarmUI's `donotsave`, so results come straight back and
nothing lands in SwarmUI's output folder. Progress comes from SwarmUI's own
events. Cancelling a job calls SwarmUI's `InterruptAll` for the worker's
session, which stops that generation and nobody else's.

## Tests

```bash
uv run pytest
```

They run against a fake SwarmUI, so they need no model.
