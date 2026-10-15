"""Headless ComfyUI: check the repo out at a pinned rev and import it as a library.

ComfyUI is the only loader for the Comfy-Org MiniMax-H3 checkpoints (its
``comfy_quant`` int8-convrot layout, the ``adaln_t_table`` pruned builds, the
NVFP4-AWQ text encoder) and brings the dynamic-VRAM weight streaming that lets
a 40 GB bf16 DiT run on a 32 GB card. It is not pip-installable -- flat layout,
no build backend -- so the Docker image bakes a checkout in at the pinned rev
(``MINIMAX_H3_COMFY_ROOT``); without one, this module fetches the repository
at warm-up next to the HF cache. Either way it is put on ``sys.path``, then
the parts of ``main.py`` a headless engine needs are replicated:

* ``comfy.options.enable_args_parsing(False)`` -- ComfyUI's CLI parser must not
  see the worker's ``sys.argv``; ``args`` is configured by hand below;
* ``import cuda_malloc`` before torch is imported -- selects the
  ``cudaMallocAsync`` allocator on cu130+ torch, as ComfyUI does (skipped
  when torch is already loaded or the allocator is already configured);
* the DynamicVRAM (``comfy_aimdo``) init sequence that swaps in
  ``ModelPatcherDynamic``: weights page into VRAM on demand through CUDA
  virtual-memory mappings instead of the legacy per-layer loader.
  ``MINIMAX_H3_DYNAMIC_VRAM`` = ``auto`` (default) | ``1`` | ``0``. ``auto``
  is on, except under WSL2 where the mappings fail under memory pressure
  ("VRAM Allocation failed" in model-vbar.c) and the legacy loader is used.
  Both loaders stream a DiT that does not fit: the legacy one keeps the
  layers that fit resident and casts the rest from RAM per step.

Everything is idempotent; :func:`bootstrap` is the single entry point.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

COMFY_REPO = os.environ.get("MINIMAX_H3_COMFY_REPO", "https://github.com/comfyanonymous/ComfyUI.git")
# v0.38.0 line, 2026-10-02. The MiniMax-H3 nodes, the int8-convrot layout and
# the ModelPatcherDynamic loader were validated at this rev; bump deliberately,
# together with the Dockerfile's COMFY_REV (the image build checks they match).
COMFY_REV = os.environ.get("MINIMAX_H3_COMFY_REV", "2472a20bd291451acc303917059ab14dfc380478")
REV_STAMP = ".comfy_rev"

_bootstrapped = False


def default_comfy_root() -> Path:
    """Where the checkout lives: ``MINIMAX_H3_COMFY_ROOT`` if set (the Docker
    image sets it), otherwise a ``comfyui/<rev>`` directory beside the HF cache
    (locally ``~/.cache``)."""
    explicit = os.environ.get("MINIMAX_H3_COMFY_ROOT")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.environ.get("HF_HOME")
    base = Path(hf_home).expanduser().parent if hf_home else Path.home() / ".cache"
    return base / "comfyui" / COMFY_REV[:12]


def _looks_like_comfy(root: Path) -> bool:
    return (root / "comfy").is_dir() and (root / "nodes.py").is_file() and (root / "comfy_extras").is_dir()


def checkout_rev(root: Path) -> str | None:
    """The rev a checkout is at: its stamp (a fetched or image-baked tree), else git."""
    stamp = root / REV_STAMP
    if stamp.is_file():
        return stamp.read_text().strip()
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), check=True,
                              capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _git(*argv: str, cwd: Path) -> None:
    subprocess.run(["git", *argv], cwd=str(cwd), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def ensure_checkout(root: Path | None = None, rev: str = COMFY_REV) -> Path:
    """Return a ComfyUI tree at ``rev``, fetching it if needed.

    An explicit ``MINIMAX_H3_COMFY_ROOT`` is used as-is (the image's baked
    tree or a developer checkout); a mismatching rev there is only logged. The default location is managed:
    the tree is fetched once, stamped, and reused across boots.
    """
    root = root or default_comfy_root()
    if os.environ.get("MINIMAX_H3_COMFY_ROOT"):
        if not _looks_like_comfy(root):
            raise FileNotFoundError(f"MINIMAX_H3_COMFY_ROOT={root} is not a ComfyUI checkout")
        head = checkout_rev(root)
        if head and head != rev:
            logger.warning("ComfyUI at %s is %s, worker was validated at %s", root, head[:12], rev[:12])
        return root

    stamp = root / REV_STAMP
    if _looks_like_comfy(root) and stamp.is_file() and stamp.read_text().strip() == rev:
        return root

    tmp = root.with_name(root.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    logger.info("Fetching ComfyUI %s into %s", rev[:12], root)
    try:
        _git("init", "-q", cwd=tmp)
        _git("remote", "add", "origin", COMFY_REPO, cwd=tmp)
        _git("fetch", "-q", "--depth", "1", "origin", rev, cwd=tmp)
        _git("checkout", "-q", "FETCH_HEAD", cwd=tmp)
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"fetching ComfyUI {rev[:12]} failed: {e.stderr.strip()}") from e
    # Not needed at runtime and the biggest part of the tree.
    shutil.rmtree(tmp / ".git", ignore_errors=True)
    for sub in ("tests", "tests-unit", "custom_nodes"):
        shutil.rmtree(tmp / sub, ignore_errors=True)
    (tmp / "custom_nodes").mkdir()
    (tmp / REV_STAMP).write_text(rev + "\n")
    shutil.rmtree(root, ignore_errors=True)
    tmp.rename(root)
    return root


def bootstrap(device: str = "cuda", reserve_vram_gb: float | None = None) -> Path:
    """Make ComfyUI importable and initialise its runtime for headless use.

    ``device`` is the torch device string the worker was given; ComfyUI reads
    ``torch.cuda.current_device()`` at import, so it is selected first.
    """
    global _bootstrapped
    root = ensure_checkout()
    if _bootstrapped:
        return root

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")

    import comfy.options
    comfy.options.enable_args_parsing(False)
    from comfy.cli_args import args
    # cuda_malloc selects the allocator by editing PYTORCH_CUDA_ALLOC_CONF,
    # which torch parses once, at import; changing it after that fails the
    # first CUDA allocation (an INTERNAL ASSERT in CUDAAllocatorConfig). The
    # host process may well have imported torch already (campfire-cli serve
    # does, to pick the device), and the Docker image sets the variable
    # itself, so leave the allocator alone in either case.
    if "torch" in sys.modules or "backend:" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        args.disable_cuda_malloc = True
    # Allocator selection reads the torch version from disk, no torch import.
    import cuda_malloc  # noqa: F401

    if reserve_vram_gb is not None:
        args.reserve_vram = reserve_vram_gb
    # Previews are a UI feature; the sampler callback below reports progress.
    args.preview_method = None

    import torch
    if device.startswith("cuda") and ":" in device:
        torch.cuda.set_device(int(device.split(":", 1)[1]))

    import comfy_aimdo.control
    dynamic = _dynamic_vram_wanted(args)
    if not dynamic:
        args.disable_dynamic_vram = True
    if dynamic:
        headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
        try:
            comfy_aimdo.control.init(simple_vram_headroom=headroom, nvml_pressure=not args.disable_nvml_pressure)
        except TypeError:
            comfy_aimdo.control.init(simple_vram_headroom=headroom)

    import comfy.model_management
    import comfy.memory_management
    import comfy.model_patcher
    import comfy.utils

    if dynamic and comfy.model_management.is_nvidia():
        ok = comfy_aimdo.control.init_devices(
            (d.index, int(args.vram_headroom * 1024 ** 3)) for d in comfy.model_management.get_all_torch_devices())
        if ok:
            comfy_aimdo.control.set_log_warning()
            comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
            comfy.memory_management.aimdo_enabled = True
            logger.info("ComfyUI DynamicVRAM enabled")
        else:
            logger.warning("comfy-aimdo failed to initialise; falling back to the legacy model loader "
                           "(bf16 profile needs >32 GB free VRAM without it)")

    comfy.utils.set_progress_bar_enabled(False)
    # Registers the base node module (folder_paths, latent_preview, ...) that
    # comfy_extras.nodes_minimax_h3 imports.
    import nodes  # noqa: F401

    _bootstrapped = True
    logger.info("ComfyUI %s ready from %s (torch %s, dynamic_vram=%s)",
                COMFY_REV[:12], root, torch.__version__, comfy.memory_management.aimdo_enabled)
    return root


def _is_wsl() -> bool:
    import platform
    release = platform.uname().release
    return release.endswith("-Microsoft") or release.endswith("microsoft-standard-WSL2")


def _dynamic_vram_wanted(args) -> bool:
    mode = os.environ.get("MINIMAX_H3_DYNAMIC_VRAM", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode != "auto":
        raise ValueError(f"MINIMAX_H3_DYNAMIC_VRAM={mode!r}; expected auto | 1 | 0")
    if _is_wsl():
        logger.info("WSL2 detected: ComfyUI DynamicVRAM off (CUDA VMM mappings fail under pressure here); "
                    "using the legacy loader. MINIMAX_H3_DYNAMIC_VRAM=1 forces it on")
        return False
    from comfy.cli_args import enables_dynamic_vram
    return bool(enables_dynamic_vram())


def is_dynamic_vram() -> bool:
    if not _bootstrapped:
        return False
    import comfy.memory_management
    return bool(comfy.memory_management.aimdo_enabled)
