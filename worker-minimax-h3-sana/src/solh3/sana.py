"""The two source trees the worker runs from, at pinned commits.

* **NVlabs/Sana** (``sol-engine`` branch): the Sol-H3 one-stage runtime
  (``models/minimax_h3/Sol-H3-ComfyUI/sol_h3_engine``: the HyperFlow engine,
  the FP8 DiT, the AdaLN table, regional compile, and the NVFP4 Qwen session
  under ``runtimes/h3_fp8``) and the HyperFlow blocks
  (``models/minimax_h3/HyperFlow/hyperflow_h3``). The Sol-Attn kernel comes
  from the same commit as the ``sol-attn`` package (pyproject.toml).
* **ComfyUI** v0.30.0: the loader of the NVFP4-AWQ Qwen3-VL conditioner, the
  ComfyUI version Sol-H3 validated it with.

Neither is pip-installable. The Docker image bakes both at these revs
(``SOLH3_SANA_ROOT``, ``SOLH3_COMFY_ROOT``); without them, :func:`sana_root` /
:func:`comfy_root` fetch the commit once into ``~/.cache/sol-h3/`` (beside
``HF_HOME`` when it is set).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# sol-engine, 2026-10-17. Bump together with the Dockerfile's SANA_REV and the
# sol-attn rev in pyproject.toml (the image build checks the first).
SANA_REV = "396a5300acef00676f94b5125b67effad3a7de96"
SANA_REPO = "https://github.com/NVlabs/Sana.git"
# ComfyUI v0.30.0, what Sol-H3's NVFP4 Qwen session was validated on.
COMFY_REV = "b1693ecba9f5b65f8c80ab36b195ab963ec92413"
COMFY_REPO = "https://github.com/Comfy-Org/ComfyUI.git"

H3_DIR = Path("models/minimax_h3")


def _cache_base() -> Path:
    hf_home = os.environ.get("HF_HOME")
    return (Path(hf_home).expanduser().parent if hf_home else Path.home() / ".cache") / "sol-h3"


def _git(*argv: str, cwd: Path) -> None:
    subprocess.run(["git", *argv], cwd=str(cwd), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def _fetch(repo: str, rev: str, root: Path, stamp: str, keep: tuple[str, ...] = ()) -> Path:
    """A checkout of ``repo`` at ``rev`` in ``root``, fetched once and stamped."""
    if (root / stamp).is_file() and (root / stamp).read_text().strip() == rev:
        return root
    tmp = root.with_name(root.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    logger.info("Fetching %s %s into %s", repo, rev[:12], root)
    try:
        _git("init", "-q", cwd=tmp)
        _git("remote", "add", "origin", repo, cwd=tmp)
        _git("fetch", "-q", "--depth", "1", "origin", rev, cwd=tmp)
        _git("checkout", "-q", "FETCH_HEAD", cwd=tmp)
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"fetching {repo} {rev[:12]} failed: {e.stderr.strip()}") from e
    shutil.rmtree(tmp / ".git", ignore_errors=True)
    (tmp / stamp).write_text(rev + "\n")
    shutil.rmtree(root, ignore_errors=True)
    tmp.rename(root)
    return root


def _checked(root: Path, stamp: str, rev: str, what: str) -> Path:
    head = (root / stamp).read_text().strip() if (root / stamp).is_file() else None
    if head and head != rev:
        logger.warning("%s at %s is %s, the worker was validated at %s", what, root, head[:12], rev[:12])
    return root


def sana_root() -> Path:
    explicit = os.environ.get("SOLH3_SANA_ROOT")
    if explicit:
        root = Path(explicit).expanduser()
        if not (root / H3_DIR / "Sol-H3-ComfyUI").is_dir():
            raise FileNotFoundError(f"SOLH3_SANA_ROOT={root} has no {H3_DIR}/Sol-H3-ComfyUI")
        return _checked(root, ".sana_rev", SANA_REV, "Sana")
    return _fetch(SANA_REPO, SANA_REV, _cache_base() / "sana" / SANA_REV[:12], ".sana_rev")


def comfy_root() -> Path:
    explicit = os.environ.get("SOLH3_COMFY_ROOT")
    if explicit:
        root = Path(explicit).expanduser()
        if not (root / "comfy" / "sd.py").is_file():
            raise FileNotFoundError(f"SOLH3_COMFY_ROOT={root} is not a ComfyUI checkout")
        return _checked(root, ".comfy_rev", COMFY_REV, "ComfyUI")
    return _fetch(COMFY_REPO, COMFY_REV, _cache_base() / "comfyui" / COMFY_REV[:12], ".comfy_rev")


def engine_dir() -> Path:
    """``sol_h3_engine``: hyperflow_worker, hyperflow_fp8, hyperflow_adaln, hyperflow_compile."""
    return sana_root() / H3_DIR / "Sol-H3-ComfyUI" / "sol_h3_engine"


def qwen_runtime_dir() -> Path:
    """The Sol-H3 FP8 runtime package whose ``runtime.qwen`` session serves the NVFP4 conditioner."""
    return engine_dir() / "runtimes" / "h3_fp8"


def hyperflow_dir() -> Path:
    """The directory holding the ``hyperflow_h3`` package."""
    return sana_root() / H3_DIR / "HyperFlow"


def add_to_path() -> None:
    """Make ``hyperflow_h3`` and the engine's top-level modules importable (idempotent)."""
    for entry in (hyperflow_dir(), engine_dir()):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
