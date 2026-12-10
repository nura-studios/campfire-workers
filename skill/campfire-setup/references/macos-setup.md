# macOS setup (native binary, Apple Silicon)

On a Mac, Campfire runs as a native binary and its workers run as host
processes (`source: command`). No Docker is needed.

The models run in [MLX-Serve](https://github.com/ddalcu/mlx-serve), a
separate app that owns the GPU and the model weights. Campfire's
`worker-mlx-serve` forwards each Showcraft job to it over HTTP on localhost.
One worker entry per MLX-Serve model, all running the same worker project
(see `workers.md`). So a Mac setup has three parts: MLX-Serve with the
chosen models downloaded, the worker project, and Campfire.

`minimax-h3-metal` (h3.c) is an alternative for MiniMax-H3 only; set it up
only if the user asks for it. Its steps are at the end of this file.

Layout this creates:

```
~/campfire/
  bin/campfire            the binary
  campfire.yaml           from assets/campfire.macos.yaml (holds the Showcraft key: chmod 600)
  data/                   state: sqlite, results, api_key, private link key, worker logs
  data/deployments/       empty; Campfire refuses to start without it (step 5)
  worker-mlx-serve/       the worker project, copied from the `campfire-workers` checkout
  campfire.log            when run under launchd
~/.mlx-serve/models/      MLX-Serve's own model folder (not under ~/campfire)
```

## 1. Prerequisites

Check with the detection output; install what's missing (ask first):

- Apple Silicon, and macOS 26.2 or later (MLX-Serve's requirement).
- Homebrew (https://brew.sh), then `brew install uv ffmpeg`. `ffmpeg` is
  needed for the video models: the worker encodes MLX-Serve's raw frames to
  MP4.

## 2. Install MLX-Serve and download the models

The detection output's `MLX-Serve` section says whether the app or the
`mlx-serve` command is already there, whether the server answers, and which
image and video models it has. Skip what is already done.

1. Install it, if missing. The app is the simplest for most users: it runs
   the server and has a model browser.

   ```bash
   brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve
   brew trust ddalcu/mlx-serve
   brew install --cask mlx-serve   # the app
   brew install mlx-serve          # or only the command-line server
   ```

   (Or the DMG:
   https://github.com/ddalcu/mlx-serve/releases/latest/download/MLX-Serve.dmg,
   dragged to Applications.) If these commands fail, read MLX-Serve's
   README for the current ones; don't guess.

   With the app, the `mlx-serve` command is inside the bundle:
   `/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve`. Use that path
   wherever this file says `mlx-serve` if the command isn't on `PATH`.

2. Start the server. With the app: `open -a MLX-Serve` (the user may have to
   click through its first-run screen). Command-line only:
   `mlx-serve serve --host 127.0.0.1`. It listens on port 11234:

   ```bash
   curl -s http://127.0.0.1:11234/v1/models | head -c 300
   ```

   If the user runs it on another port, or with `--api-key`, note the URL
   and key for `MLX_SERVE_URL` / `MLX_SERVE_API_KEY` in step 5.

3. Download each chosen model (check free disk first; `workers.md` says how
   to find a model's size):

   ```bash
   mlx-serve pull krea/Krea-2-Turbo      # any Hugging Face org/repo; resumable
   mlx-serve list
   curl -s -X POST http://127.0.0.1:11234/v1/models/rescan   # a running server picks up new models
   ```

   The user can also download models in the app. Either way, what counts is
   the model's id in the running server, exactly as listed:

   ```bash
   curl -s http://127.0.0.1:11234/v1/models | python3 -c '
   import json, sys
   for m in json.load(sys.stdin)["data"]:
       print(m["id"], m.get("capabilities"), "%.1f GB" % (m.get("bytes_on_disk", 0) / 2**30))'
   ```

   Each chosen model must appear there with `image` or `video` among its
   capabilities. That id is the worker's `MLX_SERVE_MODEL`.

## 3. Install the Campfire binary

The binary is prebuilt; never build it. Download the latest release from
the public `nura-studios/campfire-workers` repository on GitHub
(`distribution.md` lists the assets), check it, and install it to
`~/campfire/bin/campfire`:

```bash
dl=~/campfire/download && mkdir -p "$dl" ~/campfire/bin && cd "$dl"
# The asset names carry the version, so take the URLs from the latest release:
curl -fsSL https://api.github.com/repos/nura-studios/campfire-workers/releases/latest \
  | grep -o '"browser_download_url": *"[^"]*"' | cut -d'"' -f4 \
  | grep -E '(darwin_arm64\.tar\.gz|/SHA256SUMS)$' > urls.txt
cat urls.txt                              # expect exactly two lines
while read -r url; do curl -fL -O "$url"; done < urls.txt
src=$(ls campfire_*_darwin_arm64.tar.gz | sort -V | tail -1)
# Check it; stop on a mismatch:
grep "$src" SHA256SUMS | shasum -a 256 -c -
tmp=$(mktemp -d) && tar -xzf "$src" -C "$tmp"
cp "$(find "$tmp" -type f -name campfire -perm -u+x | head -1)" ~/campfire/bin/campfire
chmod +x ~/campfire/bin/campfire
xattr -d com.apple.quarantine ~/campfire/bin/campfire 2>/dev/null || true
~/campfire/bin/campfire -version
```

Tell the user which version you installed.

If the download fails, ask the user to download
`campfire_<version>_darwin_arm64.tar.gz` and `SHA256SUMS` in a browser from
https://github.com/nura-studios/campfire-workers/releases/latest, then
continue from the `src=` line in the folder they saved them to (usually
`~/Downloads`). Files downloaded in a browser are quarantined by
Gatekeeper, which the `xattr` line clears; if macOS still blocks the binary,
the user allows it under System Settings → Privacy & Security.

Don't take the binary from anywhere else.

## 4. Set up the worker

1. Find `worker-mlx-serve/` in the `campfire-workers` checkout (`distribution.md`) and
   copy it to `~/campfire/worker-mlx-serve` without the checkout's own
   `.venv` (see "Copying a worker" in `distribution.md`), so that
   `~/campfire/worker-mlx-serve/pyproject.toml` exists. Read its `README.md`.

   ```bash
   rsync -a --exclude .venv --exclude __pycache__ --exclude .pytest_cache <checkout>/worker-mlx-serve/ ~/campfire/worker-mlx-serve/
   ```
2. Install its Python environment once, so the first job doesn't wait for
   it: `cd ~/campfire/worker-mlx-serve && uv sync --frozen`
3. For each chosen model, check that the worker can place it (prints a JSON
   deployment record; needs no running server):

   ```bash
   MLX_SERVE_MODEL=krea/Krea-2-Turbo uv run --frozen campfire-cli meta -w MlxServeWorker | head -c 300
   ```

   An error "cannot tell what kind of model … is" means the id doesn't name
   its family: add `MLX_SERVE_PROFILE` with the matching profile from the
   worker's README.

## 5. Write the configuration

Write `~/campfire/campfire.yaml` from `assets/campfire.macos.yaml`:

- `__SERVER_NAME__`: the chosen name.
- `__SHOWCRAFT_API_KEY__`: the user's `nu_live_…` key. (Alternatively leave
  `showcraft.api_key` out and set `CAMPFIRE_SHOWCRAFT_API_KEY` in the
  environment Campfire starts with.)
- `__WORKERS__` / `__WORKER_GROUPS__`: the MLX-Serve snippet from
  `workers.md`, one worker entry per model, with the absolute path for
  `dir` and the exact model ids from step 2. All of them go in the one
  `mlx` group. Add `prewarm: true` to the group entries if the user chose
  prewarm.

Then `chmod 600 ~/campfire/campfire.yaml` and validate it parses as YAML.

Create the deployments folder the config names. Command workers don't use
it, but Campfire stops at startup with `read deployments dir: … no such
file or directory` when it is missing:

```bash
mkdir -p ~/campfire/data/deployments
```

## 6. Start

MLX-Serve must be running first. Then, in the foreground, to see it work:

```bash
cd ~/campfire && ./bin/campfire -config campfire.yaml
```

Watch for the private link address, the Showcraft registration, and each
worker's deployment record being read (the meta command runs at startup).
The worker log is `~/campfire/data/workers/<instance>.log`; a worker that
booted says `ready: <model> as <profile> (image|video) at http://127.0.0.1:11234`.
Check the networking state from another terminal:

```bash
curl -s -H "Authorization: Bearer $(cat ~/campfire/data/api_key)" \
  http://127.0.0.1:8080/x/campfire/networking
```

Stop it with Ctrl-C (it stops its workers too; MLX-Serve keeps running).

### Run in the background / at login (launchd)

If the user wants Campfire always running, write
`~/Library/LaunchAgents/ai.nurastudios.campfire.plist` (replace `<user>`
with the account name, and make `PATH` include where `uv` and `ffmpeg` live:
`/opt/homebrew/bin` for Homebrew on Apple Silicon):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>ai.nurastudios.campfire</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/<user>/campfire/bin/campfire</string>
    <string>-config</string>
    <string>/Users/<user>/campfire/campfire.yaml</string>
  </array>
  <key>WorkingDirectory</key><string>/Users/<user>/campfire</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HOME</key><string>/Users/<user></string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/Users/<user>/campfire/campfire.log</string>
  <key>StandardErrorPath</key><string>/Users/<user>/campfire/campfire.log</string>
</dict>
</plist>
```

```bash
plutil -lint ~/Library/LaunchAgents/ai.nurastudios.campfire.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.nurastudios.campfire.plist
tail -f ~/campfire/campfire.log
```

MLX-Serve has to come up at login too, or the workers fail to boot with
"MLX-Serve is not reachable":

- The app: the user adds MLX-Serve under System Settings → General → Login
  Items.
- Command-line only: a second LaunchAgent,
  `~/Library/LaunchAgents/ai.nurastudios.mlx-serve.plist`, the same shape as
  the one above with `ProgramArguments` set to the absolute path of
  `mlx-serve` (`command -v mlx-serve`), `serve`, `--host`, `127.0.0.1`, and
  its own log file.

## Day-to-day commands (for the hand-off)

| Task | Command |
|---|---|
| Start / stop (launchd) | `launchctl kickstart gui/$(id -u)/ai.nurastudios.campfire` / `launchctl bootout gui/$(id -u)/ai.nurastudios.campfire` |
| Restart after a config change | `launchctl kickstart -k gui/$(id -u)/ai.nurastudios.campfire` |
| Log | `tail -f ~/campfire/campfire.log`; worker: `~/campfire/data/workers/*.log`; MLX-Serve: `~/.mlx-serve/logs/` |
| Models MLX-Serve has | `mlx-serve list`, or `curl -s http://127.0.0.1:11234/v1/models` |
| Add a model | `mlx-serve pull <org/repo>` (or the app), then a new `workers:` entry and a line in the `mlx` group, then restart Campfire |
| Update Campfire | download the latest release and install it over `bin/campfire` (step 3), then restart |
| Update the worker | `git pull` the `campfire-workers` checkout, copy `worker-mlx-serve/` over `~/campfire/worker-mlx-serve` without `.venv` (the `rsync` line in step 4) and run `uv sync --frozen` in it, then restart Campfire |
| Update MLX-Serve | the app updates itself; `brew upgrade mlx-serve` for the command-line server |

Without launchd: start it in the foreground as above (or in a `tmux`
session), Ctrl-C to stop.

The Mac must stay awake for jobs to run; suggest `caffeinate -s` or the
Energy settings if the user wants it reachable while idle.

Tell the user that MLX-Serve, as the app starts it, listens on every
network interface (`0.0.0.0:11234`) without a key by default. Campfire only
needs it on localhost. On a shared network the user may want to restrict
it: the command-line server takes `--host 127.0.0.1` and `--api-key`
(requests from localhost need no key unless `--api-key-strict` is set; then
give the workers the key as `MLX_SERVE_API_KEY`). For the app, point the
user to MLX-Serve's documentation rather than guessing its settings.

## Alternative: minimax-h3-metal

Only when the user asks for the h3.c worker (see `workers.md`). Steps 3, 5
and 6 above are the same; instead of steps 2 and 4:

1. Xcode command line tools (`xcode-select --install`), for `git` and the
   compiler h3.c needs.
2. Find `worker-minimax-h3-metal/` in the `campfire-workers` checkout
   (`distribution.md`) and copy it to `~/campfire/worker-minimax-h3-metal`
   without `.venv`, as in step 4 (`rsync -a --exclude .venv --exclude
   __pycache__ …`), so that
   `~/campfire/worker-minimax-h3-metal/pyproject.toml` exists.
3. Clone https://github.com/antirez/h3.c (public) into `~/campfire/h3.c`,
   then read its README and follow it to build `h3` and download the
   MiniMax-H3 weights. The weights are large; tell the user the size h3.c's
   README gives and check free disk first. The MiniMax H3 Community Licence
   applies.
4. `cd ~/campfire/worker-minimax-h3-metal && uv sync --frozen`, then check
   the meta command prints a JSON deployment record:
   `uv run --frozen campfire-cli meta -w H3Worker | head -c 300`
5. In `campfire.yaml`, use the `minimax-h3-metal` snippet from `workers.md`,
   with absolute paths for `dir`, `H3_BIN` and `H3_MODEL_DIR`.
