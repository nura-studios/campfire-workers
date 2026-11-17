import json

import pytest
from pydantic import ValidationError

from mlx_serve_campfire.profiles import (
    SPECS, ProfileError, build_profile, from_env, lora_files, profile_key,
)
from mlx_serve_campfire.runtime import build_worker


def job(key, **fields):
    return build_profile(key).job(prompt="a fox", **fields)


def fields(key, loras=None):
    return set(build_profile(key, loras).job.model_json_schema()["properties"])


@pytest.mark.parametrize("model_id, key", [
    ("aitrader/flux2-klein-base-9b-mlx-4bit", "flux2-base"),
    ("mflux/flux2-klein-9b-base-q4", "flux2-base"),
    ("mlx-community/flux2-klein-4b-4bit", "flux2"),
    ("krea/Krea-2-Turbo", "krea-2"),
    ("microsoft/Mage-Flow-Turbo", "mage-flow"),
    ("someone/Mage-Flow-Edit-8bit", "mage-flow-edit"),
    ("mlx-community/Qwen-Image-2.1-4bit", "qwen-image"),
    ("mlx-community/MOSS-Image-SFT-bf16", "moss-image"),
    ("ddalcu/LTX-2.5-MLX-Serve-8bit", "ltx-2.5"),
    ("dgrauet/ltx-2.3-mlx-q4", "ltx"),
    ("ddalcu/FastH3-Omni-MLX-Serve-8bit", "fasth3-omni"),
    ("ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit", "minimax-h3-ref2va"),
    ("ddalcu/MiniMax-H3-MLX-Serve-4bit", "minimax-h3"),
    ("ddalcu/Qwen3.8-27B-MLX-Serve-8bit", None),       # a chat model
])
def test_profile_from_model_id(model_id, key):
    assert profile_key(model_id) == key


def test_from_env():
    profile, model = from_env({"MLX_SERVE_MODEL": "krea/Krea-2-Turbo"})
    assert (profile.key, model, profile.kind) == ("krea-2", "krea/Krea-2-Turbo", "image")
    profile, _ = from_env({"MLX_SERVE_MODEL": "me/my-finetune", "MLX_SERVE_PROFILE": "ltx"})
    assert (profile.key, profile.endpoint) == ("ltx", "/v1/video/generations")
    for env in ({}, {"MLX_SERVE_MODEL": "me/my-finetune"},
                {"MLX_SERVE_MODEL": "krea/Krea-2-Turbo", "MLX_SERVE_PROFILE": "nope"}):
        with pytest.raises(ProfileError):
            from_env(env)


def test_each_model_gets_only_its_own_fields():
    flux, mage, qwen = fields("flux2"), fields("mage-flow"), fields("qwen-image")
    assert {"quality", "steps", "references", "mode", "strength", "cond_weights"} <= flux
    assert not {"guidance_scale", "negative_prompt", "transparent"} & flux
    assert {"guidance_scale", "negative_prompt"} <= fields("flux2-base")
    assert mage == {"prompt", "width", "height", "seed"}
    assert fields("mage-flow-edit") == mage | {"references"}
    assert {"transparent", "ref_resolution", "guidance_scale"} <= qwen
    assert "mode" not in fields("krea-2") and "references" not in fields("moss-image")
    assert "decoder" in fields("ltx-2.5") and "decoder" not in fields("ltx")
    assert {"turbo", "chain_windows", "last_frame", "best"} <= fields("minimax-h3")
    assert not {"turbo", "chain_windows", "last_frame"} & fields("minimax-h3-ref2va")
    assert {"reference_images", "reference_videos", "reference_audio"} <= fields("minimax-h3-ref2va")
    assert "reference_videos" in fields("fasth3-omni") and "reference_videos" not in fields("minimax-h3")
    assert not {"quality", "steps", "best"} & fields("fasth3-omni")


def test_unknown_fields_of_another_model_are_rejected_or_ignored():
    # Mage-Flow has no steps to set: the request always carries its fixed 4.
    assert job("mage-flow", steps=30, quality="super").to_body(1)["steps"] == 4


def test_image_quality_is_steps():
    assert [job("flux2", quality=q).to_body(1)["steps"] for q in ("fast", "good", "quality", "super")] == [4, 8, 12, 20]
    assert job("flux2-base").to_body(1)["steps"] == 30
    assert job("qwen-image").to_body(1)["steps"] == 40
    assert job("krea-2", quality="super", steps=9).to_body(1)["steps"] == 9


def test_image_body():
    assert job("krea-2", width=1344, height=768).to_body(7) == {
        "prompt": "a fox", "seed": 7, "steps": 8, "size": "1344x768"}
    edit = job("flux2", references=["data:,a", "data:,b"]).to_body(1)
    assert edit["mode"] == "edit" and "strength" not in edit
    vary = job("flux2", references=["data:,a"], mode="variation", strength=0.4).to_body(1)
    assert vary["strength"] == 0.4 and "mode" not in vary
    assert job("krea-2", references=["data:,a"]).to_body(1)["strength"] == 0.6
    assert job("mage-flow-edit", references=["data:,a"]).to_body(1)["mode"] == "edit"
    # Guidance is sent only when it differs from the model's default.
    assert "guidance_scale" not in job("moss-image").to_body(1)
    assert job("moss-image", guidance_scale=5).to_body(1)["guidance_scale"] == 5
    assert job("moss-image").to_body(1)["negative_prompt"].startswith("nsfw")
    assert job("qwen-image", transparent=True).to_body(1)["transparent"] is True
    assert job("flux2", cond_gain=1.5, cond_weights=[1, 0.5, 2]).to_body(1)["cond_weights"] == [1, 0.5, 2]


@pytest.mark.parametrize("key, bad", [
    ("flux2", {"width": 1000}),                                   # not a multiple of 32
    ("flux2", {"width": 2048}),                                   # FLUX.2 tops out at 1536
    ("flux2", {"references": ["data:,a"] * 5}),
    ("flux2", {"references": ["data:,a", "data:,b"], "mode": "variation"}),
    ("flux2", {"cond_weights": [1, 2]}),
    ("krea-2", {"references": ["data:,a", "data:,b"]}),
    ("qwen-image", {"guidance_scale": 0.5}),
    ("ltx", {"frames": 97, "seconds": 2}),
    ("ltx", {"frames": 200}),
    ("ltx", {"quality": "quality", "width": 800}),                # two-stage needs multiples of 64
    ("ltx", {"audio": "data:,a", "width": 800}),
    ("minimax-h3", {"turbo": True, "steps": 20}),
    ("minimax-h3", {"chain_windows": 7}),
    ("minimax-h3-ref2va", {"reference_audio": ["data:,a"]}),
    ("minimax-h3-ref2va", {"reference_images": ["data:,a"], "first_frame": "data:,b"}),
    ("minimax-h3-ref2va", {"reference_images": ["data:,a"] * 10}),
    ("minimax-h3-ref2va", {"reference_videos": [{"url": "data:,a"}] * 4}),
    ("minimax-h3-ref2va", {"reference_videos": [{"url": "data:,a"}], "first_frame": "data:,b"}),
    ("minimax-h3-ref2va", {"reference_images": ["data:,a"] * 9, "reference_videos": [{"url": "data:,a"}] * 2,
                           "reference_audio": ["data:,a"] * 2}),                      # 13 in all
])
def test_rejected(key, bad):
    with pytest.raises(ValidationError):
        job(key, **bad)


def test_loras_are_named_never_paths(tmp_path):
    (tmp_path / "ink.safetensors").touch()
    (tmp_path / "notes.txt").touch()
    loras = lora_files({"MLX_SERVE_LORA_DIR": str(tmp_path)})
    assert list(loras) == ["ink"]
    assert "loras" in fields("flux2", loras)
    assert "loras" not in fields("flux2") and "loras" not in fields("mage-flow", loras)
    Job = build_profile("flux2", loras).job
    body = Job(prompt="x", loras=[{"name": "ink", "scale": 0.8}]).to_body(1)
    assert body["lora_paths"] == [str((tmp_path / "ink.safetensors").resolve())] and body["lora_scales"] == [0.8]
    with pytest.raises(ValidationError):
        Job(prompt="x", loras=[{"name": "/etc/passwd"}])


def test_video_frames_snap_to_the_models_ladder():
    assert job("ltx").to_body(1)["num_frames"] == 97
    assert job("ltx", frames=50).to_body(1)["num_frames"] == 57          # 8k+9
    assert job("ltx", seconds=2).to_body(1)["num_frames"] == 49
    assert job("minimax-h3").to_body(1)["num_frames"] == 124
    assert job("minimax-h3", frames=23).to_body(1)["num_frames"] == 39   # 17k+5


def test_ltx_quality_picks_pipeline_and_guidance():
    assert job("ltx").to_body(1) == {
        "prompt": "a fox", "width": 768, "height": 512, "num_frames": 97, "seed": 1,
        "steps": 8, "pipeline": "one_stage", "cfg_scale": 1.0, "stg_scale": 0.0}
    q = job("ltx", quality="quality", refine_steps=4).to_body(1)
    assert (q["pipeline"], q["steps"], q["cfg_scale"], q["stg_scale"], q["stage2_steps"]) == ("two_stage", 30, 3.0, 1.0, 4)
    assert job("ltx", quality="super").to_body(1)["pipeline"] == "two_stage_hq"
    assert "stage2_steps" not in job("ltx", refine_steps=4).to_body(1)
    # Audio-to-video on a one-stage preset runs two-stage, on the server's own guidance.
    a = job("ltx", audio="data:,a").to_body(1)
    assert a["pipeline"] == "two_stage" and "cfg_scale" not in a and "cfg_audio_scale" not in a
    assert job("ltx", audio="data:,a", quality="quality").to_body(1)["cfg_audio_scale"] == 7.0
    assert job("ltx-2.5", decoder="diffusion").to_body(1)["decoder"] == "diffusion"


def test_h3_options():
    assert job("minimax-h3").to_body(1)["steps"] == 30
    turbo = job("minimax-h3", turbo=True).to_body(1)
    assert turbo["turbo"] is True and "steps" not in turbo
    assert job("minimax-h3", turbo=True, steps=6).to_body(1)["steps"] == 6
    body = job("minimax-h3", best=True, chain_windows=3).to_body(1)
    assert body["fast"] is False and body["chain_windows"] == 3
    assert "chain_windows" not in job("minimax-h3").to_body(1)
    assert job("fasth3-omni").to_body(1)["steps"] == 8
    ref = job("minimax-h3-ref2va", reference_images=["data:,a"], ref_image_size="max").to_body(1)
    assert ref["ref_image_size"] == "max"


@pytest.mark.parametrize("key", list(SPECS))
def test_worker_publishes_the_profiles_schema(key):
    profile = build_profile(key)
    worker = build_worker(profile, "org/model")
    assert worker.__name__ == "MlxServeWorker" and worker.__campfire_worker__
    meta = worker.__campfire_metadata__
    fn = meta["functions"]["generate"]
    assert fn["model"] == f"mlx-serve/{key}" == profile.catalog_id
    assert fn["output_kind"] == ("Image" if profile.kind == "image" else "Video")
    assert json.loads(fn["schema"]) == json.loads(meta["job_schema"])
    assert set(json.loads(meta["job_schema"])["properties"]) == set(profile.job.model_json_schema()["properties"])
    assert meta["variant_template"] == "${MLX_SERVE_MODEL:-}"
