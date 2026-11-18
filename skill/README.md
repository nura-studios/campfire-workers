# Campfire setup skill

[`campfire-setup/`](campfire-setup/SKILL.md) is an agent skill that installs
Campfire on a machine, picks workers that fit its GPU, and connects it to
Showcraft. Once it's installed, ask your agent:

> Using this skill please set up campfire for me on this machine and connect it to showcraft

The agent checks the machine (OS, GPU, VRAM, RAM, disk, Docker), proposes
workers that fit, asks which ones you want, asks for your
Showcraft API key (and a Hugging Face token if a worker needs one), then
installs everything:

- **Linux / Windows (NVIDIA GPU):** the published
  `ghcr.io/nura-studios/nura-campfire` Docker image, plus the chosen worker
  images, which it builds on the machine from the worker sources. On
  Windows the setup runs inside WSL2 with Docker Desktop.
- **macOS (Apple Silicon):** the native `campfire` binary, with
  `worker-mlx-serve` as a host process. The skill downloads the binary from
  this repo's [releases](https://github.com/nura-studios/campfire-workers/releases/latest);
  the worker comes with the skill download.
  The models themselves (FLUX.2 klein, Krea 2, Qwen-Image, LTX, MiniMax-H3
  and others) run in [MLX-Serve](https://github.com/ddalcu/mlx-serve), which
  the skill installs and downloads the chosen models into.

Worker images are not published (they are samples, and each model's weights
carry their own license), so the worker sources ship with the skill download
and the user's machine builds them. The skill never clones a repository.
[`references/distribution.md`](campfire-setup/references/distribution.md)
is the one place that says where each artifact comes from.

Everything goes into `~/campfire` unless you choose another directory.

The skill sets up Campfire itself. To write a new worker, see
[README_WORKERS.md](../README_WORKERS.md).

## Installing the skill

The skill is the `campfire-setup` directory: `SKILL.md` plus
`references/`, `scripts/` and `assets/`. It follows the shared Agent Skills
format, so the same directory works for Claude and for OpenAI's agents.

Works best in an agent that can run commands on the machine being set up
(Claude Code, Codex CLI). In a chat app without a terminal on your machine,
the agent walks you through each command and asks you to paste the output.

### Claude Code

```bash
mkdir -p ~/.claude/skills
cp -R skill/campfire-setup ~/.claude/skills/
```

(or `ln -s "$PWD/skill/campfire-setup" ~/.claude/skills/campfire-setup` to
pick up updates from `git pull`). Start a new Claude Code session on the
machine and ask as above.

### Claude apps (claude.ai, desktop)

Zip the directory and upload it under Settings → Capabilities → Skills:

```bash
cd skill && zip -r campfire-setup.zip campfire-setup
```

### OpenAI Codex CLI

```bash
mkdir -p ~/.codex/skills
cp -R skill/campfire-setup ~/.codex/skills/
```

Restart Codex; the skill is listed under `/skills`. (If your Codex version
reads skills from another directory, use that; the skill itself is the
same.) `agents/openai.yaml` holds its display name for Codex.

### ChatGPT

Upload `campfire-setup.zip` (made as above) where your ChatGPT plan lets you
add skills. ChatGPT can't run commands on your machine, so it guides you
through them step by step.

## What the skill contains

```
campfire-setup/
  SKILL.md                      the procedure the agent follows
  agents/openai.yaml            display metadata for Codex / ChatGPT
  scripts/detect_hardware.sh    read-only machine report (macOS, Linux, WSL)
  scripts/detect_hardware.ps1   the same for Windows PowerShell
  references/distribution.md    where the Campfire and worker artifacts come from
  references/workers.md         every worker's requirements and the rules for proposing them
  references/docker-setup.md    Linux and Windows (WSL2 + Docker Desktop) install
  references/macos-setup.md     macOS native install, MLX-Serve, launchd
  references/troubleshooting.md common failures and fixes
  assets/                       docker-compose.yaml and campfire.yaml templates
```

When a worker is added to this repo or its requirements change, update
`references/workers.md` so the skill can propose it, and
`references/distribution.md` once its source ships with the skill download.
