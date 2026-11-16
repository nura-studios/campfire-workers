"""Headless ComfyUI + ComfyUI-GGUF: pinned checkouts imported as libraries.

ComfyUI has the HunyuanVideo 1.5 model code (DiT, the Qwen2.5-VL + ByT5
conditioner, the 16x VAE, SigLIP for i2v) and loads the Comfy-Org fp16
checkpoints. The GGUF DiTs (Q8_0 / Q6_K / Q4_K_M) need city96's ComfyUI-GGUF
custom node on top: its ``GGMLOps`` keep the weights quantised in VRAM and
dequantise them per layer in the forward. Neither is pip-installable, so the
Docker image bakes both in at pinned revs (``HYV15_COMFY_ROOT``, with
ComfyUI-GGUF under its ``custom_nodes/``); without them, this module fetches
the pinned revs at warm-up next to the HF cache. Then the parts of ComfyUI's
``main.py`` a headless engine needs are replicated:

* ``comfy.options.enable_args_parsing(False)`` -- ComfyUI's CLI parser must not
  see the worker's ``sys.argv``; ``args`` is configured by hand below;
* ``import cuda_malloc`` before torch is imported -- selects the
  ``cudaMallocAsync`` allocator on cu130+ torch, as ComfyUI does (skipped
  when torch is already loaded or the allocator is already configured);
* optionally, the DynamicVRAM (``comfy_aimdo``) init sequence. It is **off for
  the GGUF quants**: ComfyUI-GGUF's ``GGUFModelPatcher`` subclasses the legacy
  ``ModelPatcher`` and swaps itself in by class, which the dynamic patcher
  does not survive. The quantised DiTs fit the card resident anyway, so
  nothing is lost. ``HYV15_DYNAMIC_VRAM`` = ``auto`` (default) | ``1`` | ``0``.

Everything is idempotent; :func:`bootstrap` is the single entry point.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

COMFY_REPO = os.environ.get("HYV15_COMFY_REPO", "https://github.com/comfyanonymous/ComfyUI.git")
# v0.38.0 line, 2026-10-02: the rev worker-minimax-h3 runs, which has the
# HunyuanVideo 1.5 model code (added in v0.3.71). Bump deliberately, together
# with the Dockerfile's COMFY_REV (the image build checks they match).
COMFY_REV = os.environ.get("HYV15_COMFY_REV", "2472a20bd291451acc303917059ab14dfc380478")

GGUF_REPO = os.environ.get("HYV15_GGUF_NODE_REPO", "https://github.com/city96/ComfyUI-GGUF.git")
# 2026-01-12, the latest ComfyUI-GGUF commit. Its loader knows the "hyvid"
# arch the HunyuanVideo 1.5 GGUFs declare. Pinned with the Dockerfile's GGUF_REV.
GGUF_REV = os.environ.get("HYV15_GGUF_NODE_REV", "6ea2651e7df66d7585f6ffee804b20e92fb38b8a")
GGUF_DIRNAME = "ComfyUI-GGUF"
# The package name ComfyUI-GGUF is imported under (its directory has a dash).
GGUF_PACKAGE = "comfyui_gguf"

REV_STAMP = ".comfy_rev"

_bootstrapped = False
_dynamic = False


def default_comfy_root() -> Path:
    """Where the ComfyUI checkout lives: ``HYV15_COMFY_ROOT`` if set (the Docker
    image sets it), otherwise a ``comfyui/<rev>`` directory beside the HF cache
    (locally ``~/.cache``), shared with other workers pinned to the same rev."""
    explicit = os.environ.get("HYV15_COMFY_ROOT")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.environ.get("HF_HOME")
    base = Path(hf_home).expanduser().parent if hf_home else Path.home() / ".cache"
    return base / "comfyui" / COMFY_REV[:12]


def default_gguf_root() -> Path:
    """ComfyUI-GGUF: ``HYV15_GGUF_ROOT`` if set, else ``custom_nodes/ComfyUI-GGUF``
    in a baked ComfyUI tree, else a ``comfyui-gguf/<rev>`` directory next to the
    managed ComfyUI checkout."""
    explicit = os.environ.get("HYV15_GGUF_ROOT")
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get("HYV15_COMFY_ROOT"):
        return default_comfy_root() / "custom_nodes" / GGUF_DIRNAME
    return default_comfy_root().parent.parent / "comfyui-gguf" / GGUF_REV[:12]


def _looks_like_comfy(root: Path) -> bool:
    return (root / "comfy").is_dir() and (root / "nodes.py").is_file() and (root / "comfy_extras").is_dir()


def _looks_like_gguf(root: Path) -> bool:
    return (root / "nodes.py").is_file() and (root / "ops.py").is_file() and (root / "loader.py").is_file()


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


def _ensure(root: Path, repo: str, rev: str, explicit: bool, looks_ok, prune: tuple[str, ...]) -> Path:
    """Return a tree at ``rev``, fetching it into ``root`` if needed.

    An explicit root (the image's baked tree, a developer checkout) is used
    as-is; a mismatching rev there is only logged. A managed root is fetched
    once, stamped, and reused across boots.
    """
    if explicit:
        if not looks_ok(root):
            raise FileNotFoundError(f"{root} is not a {Path(repo).stem} checkout")
        head = checkout_rev(root)
        if head and head != rev:
            logger.warning("%s at %s is %s, worker was validated at %s", Path(repo).stem, root, head[:12], rev[:12])
        return root

    if looks_ok(root) and checkout_rev(root) == rev:
        return root
    if (root / ".git").exists():
        # Never replace somebody's git checkout, even at the managed path.
        raise RuntimeError(f"{root} is a git checkout at {checkout_rev(root)}, not {rev[:12]}; "
                           "check out the pinned rev there or point HYV15_COMFY_ROOT / HYV15_GGUF_ROOT elsewhere")

    tmp = root.with_name(root.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    logger.info("Fetching %s %s into %s", Path(repo).stem, rev[:12], root)
    try:
        _git("init", "-q", cwd=tmp)
        _git("remote", "add", "origin", repo, cwd=tmp)
        _git("fetch", "-q", "--depth", "1", "origin", rev, cwd=tmp)
        _git("checkout", "-q", "FETCH_HEAD", cwd=tmp)
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"fetching {repo}@{rev[:12]} failed: {e.stderr.strip()}") from e
    shutil.rmtree(tmp / ".git", ignore_errors=True)
    for sub in prune:
        shutil.rmtree(tmp / sub, ignore_errors=True)
    (tmp / REV_STAMP).write_text(rev + "\n")
    shutil.rmtree(root, ignore_errors=True)
    tmp.rename(root)
    return root


def ensure_checkouts() -> tuple[Path, Path]:
    comfy = _ensure(default_comfy_root(), COMFY_REPO, COMFY_REV, bool(os.environ.get("HYV15_COMFY_ROOT")),
                    _looks_like_comfy, ("tests", "tests-unit"))
    (comfy / "custom_nodes").mkdir(exist_ok=True)
    # Explicit (used as-is) when named, or when it lives in an explicit ComfyUI
    # tree, as in the image; otherwise managed beside the ComfyUI checkout.
    explicit = bool(os.environ.get("HYV15_GGUF_ROOT") or os.environ.get("HYV15_COMFY_ROOT"))
    gguf = _ensure(default_gguf_root(), GGUF_REPO, GGUF_REV, explicit, _looks_like_gguf, ("tools",))
    return comfy, gguf


def bootstrap(device: str = "cuda", reserve_vram_gb: float | None = None, dynamic_vram: str = "auto",
              need_gguf: bool = True, attention: str = "auto") -> Path:
    """Make ComfyUI (and ComfyUI-GGUF) importable and initialise the runtime.

    ``device`` is the torch device string the worker was given; ComfyUI reads
    ``torch.cuda.current_device()`` at import, so it is selected first.
    ``dynamic_vram`` is ``auto`` | ``1`` | ``0``; ``auto`` is off whenever
    the GGUF loader is needed, and under WSL2. ``attention`` is ``auto`` |
    ``sage`` | ``sdpa`` (:func:`_sage_wanted`).
    """
    global _bootstrapped, _dynamic
    root, gguf_root = ensure_checkouts()
    if _bootstrapped:
        # A later engine in the same process may need the GGUF loader the
        # first one did not.
        if need_gguf:
            if _dynamic:
                raise ValueError("ComfyUI was initialised with DynamicVRAM, which the GGUF loader does not support")
            _import_gguf(gguf_root)
        return root

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")

    import comfy.options
    comfy.options.enable_args_parsing(False)
    from comfy.cli_args import args
    # cuda_malloc selects the allocator by editing PYTORCH_CUDA_ALLOC_CONF,
    # which torch parses once, at import. The host process may have imported
    # torch already (campfire-cli serve does), and the Docker image sets the
    # variable itself: leave the allocator alone in either case.
    if "torch" in sys.modules or "backend:" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        args.disable_cuda_malloc = True
    import cuda_malloc  # noqa: F401

    if reserve_vram_gb is not None:
        args.reserve_vram = reserve_vram_gb
    args.preview_method = None
    # comfy.ldm.modules.attention picks its kernel once, at import.
    args.use_sage_attention = _sage_wanted(attention)

    import torch
    if device.startswith("cuda") and ":" in device:
        torch.cuda.set_device(int(device.split(":", 1)[1]))

    dynamic = _dynamic_vram_wanted(args, dynamic_vram, need_gguf)
    if dynamic and need_gguf:
        raise ValueError("HYV15_DYNAMIC_VRAM=1 does not work with the GGUF quants "
                         "(ComfyUI-GGUF's patcher is the legacy one); use it with HYV15_QUANT=F16 only")
    if not dynamic:
        args.disable_dynamic_vram = True
    import comfy_aimdo.control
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
            logger.warning("comfy-aimdo failed to initialise; using the legacy model loader")
    _dynamic = bool(comfy.memory_management.aimdo_enabled)

    comfy.utils.set_progress_bar_enabled(False)
    import nodes  # noqa: F401  (folder_paths, latent_preview, ... for comfy_extras)

    if need_gguf:
        _import_gguf(gguf_root)

    _bootstrapped = True
    logger.info("ComfyUI %s ready from %s (torch %s, dynamic_vram=%s, attention=%s, gguf=%s)",
                COMFY_REV[:12], root, torch.__version__, _dynamic, attention_backend(),
                gguf_root if need_gguf else "-")
    return root


def _sage_wanted(mode: str) -> bool:
    """Whether to run attention on SageAttention 2 (INT8 QK, FP8 PV): ``sage``
    requires it, ``sdpa`` never uses it, ``auto`` uses it when the package
    imports. ComfyUI falls back to SDPA per call wherever an attention mask is
    passed (padded text batches), since SageAttention 2.2 takes none."""
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "sage", "sdpa"):
        raise ValueError(f"HYV15_ATTENTION={mode!r}; expected auto | sage | sdpa")
    if mode == "sdpa":
        return False
    try:
        import sageattention  # noqa: F401  (loads the CUDA extension)
    except ImportError as e:
        if mode == "sage":
            raise RuntimeError(f"HYV15_ATTENTION=sage, but SageAttention does not import: {e}") from e
        logger.info("SageAttention not available (%s); attention runs on PyTorch SDPA", e)
        return False
    return True


def attention_backend() -> str:
    from comfy.cli_args import args
    return "sage" if args.use_sage_attention else "sdpa"


def _import_gguf(gguf_root: Path) -> None:
    """Import ComfyUI-GGUF as the ``comfyui_gguf`` package (its directory name
    has a dash, and its modules import each other relatively)."""
    if GGUF_PACKAGE in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(GGUF_PACKAGE, gguf_root / "__init__.py",
                                                  submodule_search_locations=[str(gguf_root)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[GGUF_PACKAGE] = mod
    spec.loader.exec_module(mod)


def _is_wsl() -> bool:
    import platform
    release = platform.uname().release
    return release.endswith("-Microsoft") or release.endswith("microsoft-standard-WSL2")


def _dynamic_vram_wanted(args, mode: str, need_gguf: bool) -> bool:
    mode = (mode or "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode != "auto":
        raise ValueError(f"HYV15_DYNAMIC_VRAM={mode!r}; expected auto | 1 | 0")
    if need_gguf:
        return False
    if _is_wsl():
        logger.info("WSL2 detected: ComfyUI DynamicVRAM off (CUDA VMM mappings fail under pressure here)")
        return False
    from comfy.cli_args import enables_dynamic_vram
    return bool(enables_dynamic_vram())


def is_dynamic_vram() -> bool:
    return _dynamic
