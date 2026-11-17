# macOS setup (native binary, Apple Silicon)

On a Mac, Campfire runs as a native binary and its workers run as host
processes (`source: command`), so they can use Metal. No Docker is needed.
The only macOS worker today is `minimax-h3-metal` (see `workers.md`).

Layout this creates:

```
~/campfire/
  bin/campfire            the binary
  campfire.yaml           from assets/campfire.macos.yaml (holds the Showcraft key: chmod 600)
  data/                   state: sqlite, results, api_key, private link key, worker logs
  worker-minimax-h3-metal/  the Metal worker package from the skill download
  h3.c/                   the h3 engine and its weights (for minimax-h3-metal)
  campfire.log            when run under launchd
```

## 1. Prerequisites

Check with the detection output; install what's missing (ask first):

- Xcode command line tools (`xcode-select --install`), which bring `git` and
  the compiler h3.c needs.
- Homebrew (https://brew.sh) is the easiest way to get the rest:
  `brew install uv ffmpeg`.

## 2. Install the Campfire binary

The binary comes with the skill download; never build it. Find it as
`distribution.md` describes (an archive like
`campfire_<version>_darwin_arm64.tar.gz`, or a bare `campfire` executable)
and install it to `~/campfire/bin/campfire`:

```bash
src=/path/to/campfire_<version>_darwin_arm64.tar.gz     # what you found
mkdir -p ~/campfire/bin
# If a SHA256SUMS file sits next to it, check it first; stop on a mismatch:
(cd "$(dirname "$src")" && grep "$(basename "$src")" SHA256SUMS | shasum -a 256 -c -)
tmp=$(mktemp -d) && tar -xzf "$src" -C "$tmp"
cp "$(find "$tmp" -type f -name campfire -perm -u+x | head -1)" ~/campfire/bin/campfire
chmod +x ~/campfire/bin/campfire
xattr -d com.apple.quarantine ~/campfire/bin/campfire 2>/dev/null || true
~/campfire/bin/campfire -version
```

(For a bare executable, copy it to `~/campfire/bin/campfire` and do the
last three lines.) Files downloaded in a browser are quarantined by
Gatekeeper, which the `xattr` line clears; if macOS still blocks the binary,
the user allows it under System Settings → Privacy & Security.

If you can't find the binary, ask the user where they saved the skill
download. Don't look for it online.

## 3. Set up the worker

For `minimax-h3-metal`:

1. Find the Metal worker package from the skill download (`distribution.md`)
   and copy or unpack it to `~/campfire/worker-minimax-h3-metal`, so that
   `~/campfire/worker-minimax-h3-metal/pyproject.toml` exists.
2. Clone https://github.com/antirez/h3.c (public) into `~/campfire/h3.c`,
   then read its README and follow it to build `h3` and download the
   MiniMax-H3 weights. The weights are large; tell the user the size h3.c's
   README gives and check free disk first. The MiniMax H3 Community Licence
   applies.
3. Install the worker's Python environment once, so the first job doesn't
   wait for it:
   `cd ~/campfire/worker-minimax-h3-metal && uv sync --frozen`
4. Check the meta command works (prints a JSON deployment record):
   `uv run --frozen campfire-cli meta -w H3Worker | head -c 300`

## 4. Write the configuration

Write `~/campfire/campfire.yaml` from `assets/campfire.macos.yaml`:

- `__SERVER_NAME__`: the chosen name.
- `__SHOWCRAFT_API_KEY__`: the user's `nu_live_…` key. (Alternatively leave
  `showcraft.api_key` out and set `CAMPFIRE_SHOWCRAFT_API_KEY` in the
  environment Campfire starts with.)
- `__WORKERS__` / `__WORKER_GROUPS__`: the `minimax-h3-metal` snippet from
  `workers.md`, with absolute paths for `dir`, `H3_BIN` and `H3_MODEL_DIR`.
  Add `prewarm: true` to its group entry if the user chose prewarm.

Then `chmod 600 ~/campfire/campfire.yaml` and validate it parses as YAML.

## 5. Start

First, in the foreground, to see it work:

```bash
cd ~/campfire && ./bin/campfire -config campfire.yaml
```

Watch for the private link address, the Showcraft registration, and the
worker's deployment record being read (the meta command runs at startup).
The worker log is `~/campfire/data/workers/<instance>.log`. Check the
networking state from another terminal:

```bash
curl -s -H "Authorization: Bearer $(cat ~/campfire/data/api_key)" \
  http://127.0.0.1:8080/x/campfire/networking
```

Stop it with Ctrl-C (it stops its workers too).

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

## Day-to-day commands (for the hand-off)

| Task | Command |
|---|---|
| Start / stop (launchd) | `launchctl kickstart gui/$(id -u)/ai.nurastudios.campfire` / `launchctl bootout gui/$(id -u)/ai.nurastudios.campfire` |
| Restart after a config change | `launchctl kickstart -k gui/$(id -u)/ai.nurastudios.campfire` |
| Log | `tail -f ~/campfire/campfire.log`; worker: `~/campfire/data/workers/*.log` |
| Update Campfire | install a newer binary over `bin/campfire` (step 2), then restart |
| Update the worker | replace `~/campfire/worker-minimax-h3-metal` with the newer package and run `uv sync --frozen` in it, then restart Campfire |

Without launchd: start it in the foreground as above (or in a `tmux`
session), Ctrl-C to stop.

The Mac must stay awake for jobs to run; suggest `caffeinate -s` or the
Energy settings if the user wants it reachable while idle.
