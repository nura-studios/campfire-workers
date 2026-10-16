"""First-boot preparation: weights, the merged FP8 HyperFlow DiT and its exact AdaLN table.

Sol-H3 one stage runs MiniMax-H3 with Video Rebirth's HyperFlow 8-step LoRA
merged into the DiT. Nobody publishes that checkpoint, so it is built here,
once, from the original weights, with the recipe of Sana's
``scripts/hyperflow/convert_fp8.py`` and ``build_adaln_table.py``:

* the 300 block linears HyperFlow adapts get ``W + B @ A`` (fp32, alpha ==
  rank) and are quantised per tensor to float8_e4m3fn with an fp32 scale; the
  12 token-refiner linears get the same merge and stay BF16; the time
  embedders keep their LoRA, which the engine merges at load; everything else
  is copied unchanged;
* each block's ``adaln_proj`` (26 GB of BF16 in all) is replaced by a table of
  its outputs for every (timestep, endpoint) pair set the 8-step schedule
  produces, computed with the official module, one call per forward's batch,
  so every row is bit-identical to the live projection.

Unlike Sana's scripts, which load the BF16 DiT and run the pipeline once to
record the pair sets, this streams the 66 GB BF16 checkpoint shard by shard
(downloaded to a temporary directory and deleted once converted, unless it is
already in the HF cache), sets ``adaln_proj`` aside, and derives the pair sets
from the schedulers with HyperFlow's own planning functions. Host RAM stays at
about one shard, disk at the FP8 checkpoint (~21 GB) plus one shard plus the
set-aside AdaLN weights. The engine's AdaLN routing refuses any forward whose
pair set is not in the table, so a mismatch fails loudly instead of running.

Reference-image requests run MiniMax-H3's separate ``transformer_ref``
partition, converted the same way into a second directory (the same LoRA;
its table covers the fl2va pair sets, which image-reference requests share).

``python -m solh3.prepare`` runs it ahead of the first boot.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

H3_REPO = "MiniMaxAI/MiniMax-H3"
# The base revision the HyperFlow adapter records in its header.
H3_REV = "83db0c0efe6ef9824e0e194be110346c0a9542ed"
H3_PATTERNS = [
    "modular_model_index.json", "model_index.json", "audio_scheduler/*", "audio_vae/*", "processor/*",
    "scheduler/*", "tokenizer/*", "text_encoder/*.json", "text_encoder/*.jinja", "text_encoder/*.model",
    "text_encoder/*.txt", "vae/*", "transformer/config.json", "transformer/*.index.json",
    "transformer_ref/config.json", "transformer_ref/*.index.json",
]
LORA_REPO = "videorebirth/hyperflow"
LORA_REV = "a83ec7ad08afdbb0438615cfcfcb89320667a093"
LORA_FILE = "minimax_h3_hyperflow_8step_v1.0.safetensors"
LORA_SHA256 = "9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447"
QWEN_REPO = "Comfy-Org/MiniMax-H3"
QWEN_REV = "0543966fbdce5ba05709a8f2031c94bdba629b4a"
QWEN_FILE = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
FAST_VAE_REPO = "Efficient-Large-Model/Sol-H3-VAE"
FAST_VAE_REV = "main"
FAST_VAE_FILE = "fast_h3_vae_noncausal_24l.safetensors"

# Bump when the conversion changes: it names the prepared directory.
RECIPE = "hf8-v1"
# The DiT partitions: text and keyframe requests run `transformer`, reference-image requests `transformer_ref`
# (the HyperFlow LoRA lists both as compatible), and the tasks each one's AdaLN table must cover.
PARTITIONS = {"transformer": ("t2va", "fl2va"), "transformer_ref": ("ref2va",)}
TARGETS = (".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight", ".attn.to_out.0.weight",
           ".ff.net.0.proj.weight", ".ff.net.2.weight")
DONE = "PREPARED"

Progress = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


@dataclass(frozen=True)
class Assets:
    h3_model: Path        # MiniMax-H3 snapshot: VAEs, schedulers, configs (no BF16 DiT, no BF16 Qwen)
    lora: Path            # HyperFlow 8-step LoRA
    qwen: Path            # NVFP4-AWQ Qwen3-VL conditioner
    fp8_dir: Path         # merged FP8 DiT without adaln_proj (`transformer`)
    adaln_table: Path
    fast_vae: Optional[Path]  # Sol-H3-VAE snapshot (code/ + weights), or None
    ref_fp8_dir: Optional[Path] = None   # the same for `transformer_ref`, or None without reference mode
    ref_adaln_table: Optional[Path] = None


def data_root() -> Path:
    explicit = os.environ.get("SOLH3_DATA_DIR")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.environ.get("HF_HOME")
    return (Path(hf_home).expanduser() if hf_home else Path.home() / ".cache" / "huggingface") / "sol-h3"


def fp8_dir(partition: str = "transformer") -> Path:
    tag = hashlib.sha256(f"{RECIPE}:{H3_REV}:{LORA_SHA256}".encode()).hexdigest()[:12]
    return data_root() / (f"hyperflow-fp8-{tag}" if partition == "transformer" else f"hyperflow-fp8-ref-{tag}")


def download(fast_vae: bool, progress: Progress = _noop) -> tuple[Path, Path, Path, Optional[Path]]:
    """Everything but the BF16 DiT, which :func:`convert` streams. Cached in HF_HOME."""
    from huggingface_hub import hf_hub_download, snapshot_download
    progress(0.0, "downloading MiniMax-H3 VAEs and configs")
    model = Path(snapshot_download(H3_REPO, revision=H3_REV, allow_patterns=H3_PATTERNS))
    progress(0.0, "downloading the HyperFlow LoRA")
    lora = Path(hf_hub_download(LORA_REPO, LORA_FILE, revision=LORA_REV))
    progress(0.0, "downloading the NVFP4 Qwen3-VL conditioner")
    qwen = _named(Path(hf_hub_download(QWEN_REPO, QWEN_FILE, revision=QWEN_REV)))
    vae = None
    if fast_vae:
        progress(0.0, "downloading Sol-H3-VAE")
        vae = Path(snapshot_download(FAST_VAE_REPO, revision=FAST_VAE_REV))
    return model, lora, qwen, vae


def _named(snapshot_file: Path) -> Path:
    """The file under its own name outside the HF cache. Sana's Qwen session resolves symlinks and then requires a
    ``.safetensors`` suffix, which a cache blob lacks; a hard link costs no space (a copy only across filesystems)."""
    blob = snapshot_file.resolve(strict=True)
    target = data_root() / "links" / snapshot_file.name
    if target.is_file() and target.stat().st_ino == blob.stat().st_ino:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        os.link(blob, target)
    except OSError:
        shutil.copyfile(blob, target)
    return target


def ensure(fast_vae: bool = True, reference: bool = True, progress: Progress = _noop) -> Assets:
    """Download what is missing and build the FP8 DiT(s) + AdaLN tables not built yet.

    ``reference`` adds `transformer_ref` (reference-image requests): another 66 GB streamed and 21 GB kept.
    """
    model, lora, qwen, vae = download(fast_vae, progress)
    partitions = ["transformer"] + (["transformer_ref"] if reference else [])
    for n, partition in enumerate(partitions):
        out = fp8_dir(partition)
        if not (out / DONE).is_file():
            share = 1 / len(partitions)
            convert(model, lora, out, partition, lambda p, m: progress(share * (n + p), m))
    main, ref = fp8_dir("transformer"), fp8_dir("transformer_ref")
    return Assets(h3_model=model, lora=lora, qwen=qwen, fp8_dir=main, adaln_table=main / "adaln_table.pt",
                  fast_vae=vae, ref_fp8_dir=ref if reference else None,
                  ref_adaln_table=ref / "adaln_table.pt" if reference else None)


# ---- the (timestep, endpoint) pair sets of every forward --------------------------------------------------------

def schedule_keys(model: Path, lora: Path, tasks: tuple[str, ...] = ("t2va", "fl2va")
                  ) -> list[tuple[tuple[float, float], ...]]:
    """Every forward's ordered pair set for ``tasks``, as the live pipeline computes it.

    This is ``HyperFlowSetTimestepsStep.__call__`` with stand-in index tensors: one row of each kind the packed
    sequence holds (generated video, text, generated audio and, for fl2va, a keyframe row). The pair set of a step
    depends on which kinds are present, not on how many rows of each, so resolution, clip length and prompt
    length do not change it. Same schedulers, same functions, same devices, hence the same float32 values.
    An image-reference ref2va request holds its reference rows at the keyframe noise level exactly as fl2va holds
    keyframes, so its pair sets are fl2va's (Sana's convert_ref.py builds that table from the fl2va keys too).
    """
    import torch
    from hyperflow_h3 import hyperflow_blocks, read_metadata
    from hyperflow_h3.blocks import HyperFlowSetTimestepsStep, configure_hyperflow_blocks
    from hyperflow_h3.schedule import build_row_time_pairs, endpoints_from_sigmas, shift_sigmas

    pipe = hyperflow_blocks("fl2va").init_pipeline(str(model), components_manager=None)
    pipe.load_components(names=["scheduler", "audio_scheduler"], pretrained_model_name_or_path=str(model),
                         local_files_only=True)
    configure_hyperflow_blocks(pipe.blocks, read_metadata(lora))
    steps = []

    def find(block):
        if isinstance(block, HyperFlowSetTimestepsStep):
            steps.append(block)
        for sub in (getattr(block, "sub_blocks", None) or {}).values():
            find(sub)
    find(pipe.blocks)
    if len(steps) != 1:
        raise RuntimeError(f"expected one HyperFlow set_timesteps block, found {len(steps)}")
    step = steps[0]
    device = torch.device("cuda")
    video_sigmas = shift_sigmas(step.sigmas, float(pipe.scheduler.shift))
    audio_sigmas = shift_sigmas(step.sigmas, float(pipe.audio_scheduler.shift))
    pipe.scheduler.set_timesteps(sigmas=video_sigmas, device=device)
    pipe.audio_scheduler.set_timesteps(sigmas=audio_sigmas, device=device)
    video_timesteps = pipe.scheduler.timesteps.cpu()
    audio_timesteps = pipe.audio_scheduler.timesteps.cpu()
    video_endpoints = endpoints_from_sigmas(video_sigmas)
    audio_endpoints = endpoints_from_sigmas(audio_sigmas)
    noise_aug = pipe.keyframe_noise_aug
    keys = []
    with_condition = sorted({0 if task == "t2va" else 1 for task in tasks})  # t2va: none; fl2va, ref2va: 1
    for condition_rows in with_condition:
        for i in range(step.num_steps):
            video_timestep = float(video_timesteps[i])
            timestep, endpoint, _ = build_row_time_pairs(
                video_indices=torch.arange(0, 3), audio_indices=torch.arange(3, 5),
                num_condition_video_rows=condition_rows, num_condition_audio_rows=0, num_text_tokens=1,
                video_timestep=video_timestep, video_endpoint=float(video_endpoints[i]),
                audio_timestep=float(audio_timesteps[i]), audio_endpoint=float(audio_endpoints[i]),
                condition_video_timestep=max(video_timestep, noise_aug), condition_audio_timestep=1.0)
            # route_rows' key: the forward's timesteps and endpoints, as they reach the transformer.
            timestep, endpoint = timestep.to(device), endpoint.to(device)
            key = tuple(zip(map(float, timestep.float().cpu().tolist()), map(float, endpoint.float().cpu().tolist())))
            if key not in keys:
                keys.append(key)
    return keys


# ---- conversion ---------------------------------------------------------------------------------------------------

def _shard_source(partition: str, shard: str, scratch: Path) -> tuple[Path, bool]:
    """(path, temporary): the HF cache's copy if there is one, else a download into ``scratch``."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    name = f"{partition}/{shard}"
    try:
        return Path(hf_hub_download(H3_REPO, name, revision=H3_REV, local_files_only=True)), False
    except LocalEntryNotFoundError:
        return Path(hf_hub_download(H3_REPO, name, revision=H3_REV, local_dir=scratch)), True


def convert(model: Path, lora_path: Path, out: Path, partition: str = "transformer",
            progress: Progress = _noop) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from . import sana
    sana.add_to_path()

    started = time.monotonic()
    with safe_open(str(lora_path), "pt") as f:
        meta = f.metadata()
    if int(meta["lora_alpha"]) != int(meta["lora_rank"]):
        raise ValueError("the merge assumes lora_alpha == lora_rank (scale 1)")
    progress(0.0, f"planning the HyperFlow schedule ({partition})")
    keys = schedule_keys(model, lora_path, PARTITIONS[partition])
    logger.info("HyperFlow schedule for %s: %d distinct forwards", partition, len(keys))

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    adaln_dir = out / "adaln-bf16"          # set aside for the table, deleted after it
    adaln_dir.mkdir()
    scratch = Path(tempfile.mkdtemp(prefix="h3-bf16-", dir=out))
    index = json.loads((model / partition / "diffusion_pytorch_model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    dev = torch.device("cuda")
    fp8_max = torch.finfo(torch.float8_e4m3fn).max  # 448
    lora = safe_open(str(lora_path), "pt")
    lora_keys = set(lora.keys())
    weight_map, adaln_map = {}, {}
    merged = refiner = 0
    max_err = 0.0

    def lora_delta(base: str) -> torch.Tensor:
        a_key, b_key = f"transformer.{base}.lora_A.weight", f"transformer.{base}.lora_B.weight"
        if a_key not in lora_keys or b_key not in lora_keys:
            raise KeyError(f"no HyperFlow LoRA for {base}")
        return lora.get_tensor(b_key).to(dev, torch.float32) @ lora.get_tensor(a_key).to(dev, torch.float32)

    # Download the next shard while this one converts.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_shard_source, partition, shards[0], scratch)
        for n, shard in enumerate(shards):
            src, temporary = pending.result()
            if n + 1 < len(shards):
                pending = pool.submit(_shard_source, partition, shards[n + 1], scratch)
            progress(n / len(shards), f"converting {partition} shard {n + 1}/{len(shards)} to FP8")
            tensors, adaln = {}, {}
            with safe_open(str(src), "pt") as f:
                for key in f.keys():
                    t = f.get_tensor(key)
                    if ".adaln_proj." in key:
                        adaln[key] = t
                        adaln_map[key] = shard
                        continue
                    weight_map[key] = shard
                    if key.startswith("token_refiner.") and key.endswith(TARGETS):
                        base = key[: -len(".weight")]
                        tensors[key] = (t.to(dev, torch.float32) + lora_delta(base)).to(t.dtype).cpu()
                        refiner += 1
                    elif key.startswith("transformer_blocks.") and key.endswith(TARGETS):
                        base = key[: -len(".weight")]
                        w = t.to(dev, torch.float32)
                        w += lora_delta(base)
                        scale = (w.abs().max().clamp(min=1e-12) / fp8_max).to(torch.float32)
                        q = (w / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                        max_err = max(max_err, float(((q.to(torch.float32) * scale) - w).norm() / w.norm()))
                        tensors[key] = q.cpu()
                        tensors[f"{base}.scale"] = scale.reshape(1).cpu()
                        weight_map[f"{base}.scale"] = shard
                        merged += 1
                    else:
                        tensors[key] = t
            save_file(tensors, str(out / shard), metadata={"format": "pt"})
            if adaln:
                save_file(adaln, str(adaln_dir / shard), metadata={"format": "pt"})
            del tensors, adaln
            if temporary:
                src.unlink()
            logger.info("shard %d/%d converted (%.0f s)", n + 1, len(shards), time.monotonic() - started)
    shutil.rmtree(scratch, ignore_errors=True)
    if merged != 300 or refiner != 12:
        raise RuntimeError(f"expected 300 block + 12 refiner merges, got {merged} + {refiner}")
    total = sum((out / s).stat().st_size for s in shards)
    (out / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    shutil.copy(model / partition / "config.json", out / "config.json")

    progress(0.97, "building the AdaLN table")
    report = build_table(out, adaln_dir, adaln_map, lora_path, keys)
    shutil.rmtree(adaln_dir)
    report.update(recipe=RECIPE, base=f"{H3_REPO}@{H3_REV}/{partition}", lora=f"{LORA_REPO}@{LORA_REV}/{LORA_FILE}",
                  merged=merged, refiner_merged=refiner, max_rel_quant_err=max_err, adaln_proj="dropped (table)",
                  seconds=round(time.monotonic() - started, 1),
                  method="W+B@A fp32, per-tensor e4m3 absmax/448; time embedders unmerged")
    (out / "hyperflow_fp8.json").write_text(json.dumps(report, indent=2))
    (out / DONE).write_text(json.dumps(report) + "\n")
    logger.info("FP8 HyperFlow DiT ready in %s: %s", out, json.dumps(report))


def build_table(fp8: Path, adaln_dir: Path, adaln_map: dict[str, str], lora_path: Path,
                keys: list[tuple[tuple[float, float], ...]]) -> dict:
    """``build_adaln_table.py``'s computation, for pair sets given up front.

    The time embedder is assembled the way the engine's ``build_fp8_transformer`` assembles it (BF16 weights from
    the FP8 checkpoint, TwoTimeEmbedder, LoRA merged on the CPU), then each block's official
    ``MiniMaxH3AdaLayerNormModulation`` is evaluated once per forward's batch on the GPU.
    """
    import torch
    from torch import nn
    from accelerate import init_empty_weights
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AdaLayerNormModulation
    from safetensors import safe_open
    from hyperflow_h3 import TwoTimeEmbedder, read_metadata

    config = MiniMaxH3Transformer3DModel.load_config(str(fp8))
    with init_empty_weights():
        dit = MiniMaxH3Transformer3DModel.from_config(config)
    weight_map = json.loads((fp8 / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for name, shard in weight_map.items():
        if name.startswith(("time_embedder.", "time_proj.")):
            with safe_open(str(fp8 / shard), "pt") as f:
                state[name] = f.get_tensor(name)
    if not any(k.startswith("time_embedder.") for k in state):
        raise RuntimeError("no time_embedder weights in the FP8 checkpoint")
    dit.load_state_dict(state, strict=False, assign=True)
    for name, t in list(dit.time_proj.named_buffers()):
        if t.is_meta:
            raise RuntimeError(f"time_proj buffer {name} is not materialised")
    metadata = read_metadata(lora_path)
    scale = metadata.lora_alpha / metadata.lora_rank
    wrapper = TwoTimeEmbedder.wrap(dit, metadata.gate)
    with safe_open(str(lora_path), "pt") as f, torch.no_grad():
        for prefix, module in (("time_embedder", wrapper.base), ("endpoint_time_embedder", wrapper.endpoint)):
            for lin in ("linear_1", "linear_2"):
                layer = getattr(module, lin)
                a = f.get_tensor(f"transformer.{prefix}.{lin}.lora_A.weight").float()
                b = f.get_tensor(f"transformer.{prefix}.{lin}.lora_B.weight").float()
                layer.weight.copy_((layer.weight.float() + scale * (b @ a)).to(layer.weight.dtype))

    dev = torch.device("cuda")
    embedder = dit.time_embedder
    for m in (embedder, dit.time_proj):
        m.to(dev)
    hidden = dit.transformer_blocks[0].adaln_proj.hidden_size
    handles, tables, exact = {}, [], True
    with torch.no_grad():
        tembs = []
        for key in keys:
            t = torch.tensor([p[0] for p in key], dtype=torch.float32, device=dev)
            r = torch.tensor([p[1] for p in key], dtype=torch.float32, device=dev)
            with embedder.endpoint_context(r):
                tembs.append(embedder(dit.time_proj(t).to(next(embedder.parameters()).dtype)))
        for i in range(len(dit.transformer_blocks)):
            module = MiniMaxH3AdaLayerNormModulation(tembs[0].shape[-1], hidden)
            for leaf in ("weight", "bias"):
                name = f"transformer_blocks.{i}.adaln_proj.linear.{leaf}"
                shard = adaln_map[name]
                if shard not in handles:
                    handles[shard] = safe_open(str(adaln_dir / shard), "pt")
                getattr(module.linear, leaf).data = handles[shard].get_tensor(name).to(dev)
            rows = []
            for temb in tembs:  # one official call per forward's batch: the live kernel and rounding
                out_i = torch.cat(module(temb), dim=-1).reshape(temb.shape[0], -1)
                rows.append(out_i)
                if i == 0:
                    again = nn.functional.linear(nn.functional.silu(temb).to(module.linear.weight.dtype),
                                                 module.linear.weight, module.linear.bias)
                    exact &= torch.equal(again, out_i)
            tables.append(torch.cat(rows).cpu())
    torch.save({"keys": [list(map(list, k)) for k in keys], "tables": tables}, fp8 / "adaln_table.pt")
    return {"forwards": len(keys), "rows": int(tables[0].shape[0]), "blocks": len(tables),
            "table_mbytes": round(sum(x.numel() * x.element_size() for x in tables) / 1e6, 1),
            "block0_replay_exact": bool(exact)}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--no-fast-vae", action="store_true", help="skip the Sol-H3-VAE download")
    parser.add_argument("--no-reference", action="store_true",
                        help="skip transformer_ref (reference-image requests; SOLH3_REFERENCE=0 in the worker)")
    parser.add_argument("--force", action="store_true", help="rebuild the FP8 DiTs even if they are prepared")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.force:
        for partition in PARTITIONS:
            shutil.rmtree(fp8_dir(partition), ignore_errors=True)
    assets = ensure(fast_vae=not args.no_fast_vae, reference=not args.no_reference,
                    progress=lambda p, m: logger.info("[%3.0f%%] %s", 100 * p, m))
    print(json.dumps({k: str(v) for k, v in assets.__dict__.items()}, indent=2))


if __name__ == "__main__":
    main()
