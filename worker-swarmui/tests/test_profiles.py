import pytest
from pydantic import ValidationError

from swarmui_campfire.profiles import SPECS, ProfileError, build_profile, from_env, profile_key, serves
from swarmui_campfire.runtime import build_worker


def job(key, **fields):
    return build_profile(key).job(prompt="a fox", **fields)


def fields(key):
    return set(build_profile(key).job.model_json_schema()["properties"])


@pytest.mark.parametrize("model, key, architecture", [
    ("Flux/flux1-kontext-dev.safetensors", "flux-kontext", "Flux.1-dev/kontext"),
    ("flux-2-klein-4b.safetensors", "flux2-klein", "flux.2-klein-4b"),
    ("flux2-dev-Q4_K_M.gguf", "flux2", "flux.2-dev"),
    ("Flux/flux1-schnell.safetensors", "flux-schnell", "Flux.1-schnell"),
    ("Flux/flux1-dev.safetensors", "flux", "Flux.1-dev"),
    ("qwen_image_edit_2509_fp8.safetensors", "qwen-image-edit", "qwen-image-edit-plus"),
    ("qwen-image-2.1-fp8.safetensors", "qwen-image-2", "qwen-image-2.1"),
    ("qwen_image_fp8_e4m3fn.safetensors", "qwen-image", "qwen-image"),
    ("z_image_turbo_bf16.safetensors", "z-image-turbo", "z-image"),
    ("z-image-base.safetensors", "z-image", "z-image"),
    ("sd3.5_large.safetensors", "sd3", "stable-diffusion-v3.5-large"),
    ("OfficialStableDiffusion/sd_xl_base_1.0.safetensors", "sdxl", "stable-diffusion-xl-v1-base"),
    ("wan2.1_flf2v_720p_14B_fp8.safetensors", "wan-flf2v", "wan-2_1-flf2v-14b"),
    ("wan2.2_i2v_high_noise_14B_fp8.safetensors", "wan-i2v", "wan-2_2-image2video-14b"),
    ("wan2.2_ti2v_5B_fp16.safetensors", "wan-ti2v", "wan-2_2-ti2v-5b"),
    ("wan/wan2.1_t2v_1.3B_fp16.safetensors", "wan", "wan-2_1-text2video-1_3b"),
    ("hunyuanvideo1.5_720p_t2v_fp16.safetensors", "hunyuan-video-15", "hunyuan-video-1_5"),
    ("hunyuan_video_t2v_720p_bf16.safetensors", "hunyuan-video", "hunyuan-video"),
    ("ltx-2-19b-dev-fp8.safetensors", "ltx2", "lightricks-ltx-video-2"),
    ("ltx-video-2b-v0.9.5.safetensors", "ltx", "lightricks-ltx-video"),
    ("minimax_h3_ref2va_fp8.safetensors", "minimax-h3-ref2va", "minimax-h3"),
    ("minimax_h3_fl2va_fp8.safetensors", "minimax-h3", "minimax-h3"),
])
def test_profile_from_model_name_agrees_with_swarmuis_architecture(model, key, architecture):
    assert profile_key(model) == key
    assert serves(SPECS[key], architecture)


def test_the_folder_does_not_pick_the_profile():
    assert profile_key("flux/dreamshaper_8.safetensors") is None
    assert profile_key("wan\\my_finetune.safetensors") is None


def test_serves_refuses_another_family():
    assert not serves(SPECS["flux"], "Flux.1-dev/kontext")
    assert not serves(SPECS["flux"], "stable-diffusion-xl-v1-base")
    assert not serves(SPECS["qwen-image"], "qwen-image-edit")
    assert not serves(SPECS["ltx"], "lightricks-ltx-video-2")
    assert not serves(SPECS["hunyuan-video"], "hunyuan-video-i2v")
    assert not serves(SPECS["image"], "wan-2_1-text2video-14b")
    assert serves(SPECS["image"], "hidream-i1") and serves(SPECS["video"], "genmo-mochi-1")
    assert not serves(SPECS["video"], "Flux.1-dev")
    assert serves(SPECS["flux"], None)             # SwarmUI did not detect one: not refused


def test_from_env():
    profile, model = from_env({"SWARMUI_MODEL": "Flux/flux1-dev.safetensors"})
    assert (profile.key, model, profile.kind) == ("flux", "Flux/flux1-dev.safetensors", "image")
    profile, _ = from_env({"SWARMUI_MODEL": "mochi_preview.safetensors", "SWARMUI_PROFILE": "video"})
    assert (profile.key, profile.kind) == ("video", "video")
    for env in ({}, {"SWARMUI_MODEL": "dreamshaper_8.safetensors"},
                {"SWARMUI_MODEL": "flux1-dev.safetensors", "SWARMUI_PROFILE": "nope"}):
        with pytest.raises(ProfileError):
            from_env(env)


def test_each_model_gets_only_its_own_fields():
    assert fields("flux") == {"prompt", "width", "height", "steps", "seed"}
    assert fields("flux2") == fields("flux") | {"references"}
    assert fields("sdxl") == fields("flux") | {"cfg_scale", "negative_prompt"}
    assert fields("wan") == {"prompt", "width", "height", "frames", "seconds", "steps", "cfg_scale",
                             "negative_prompt", "seed"}
    assert fields("wan-flf2v") == fields("wan") | {"first_frame", "last_frame"}
    assert not {"cfg_scale", "negative_prompt"} & fields("minimax-h3")
    assert "reference_images" in fields("minimax-h3-ref2va") and "first_frame" not in fields("minimax-h3-ref2va")
    assert "fps" in fields("video") and "seconds" not in fields("video")


def test_image_body_carries_the_familys_settings():
    assert job("flux").to_body(3, "m") == {"model": "m", "prompt": "a fox", "seed": 3, "width": 1024,
                                           "height": 1024, "steps": 20, "cfgscale": 1}
    assert job("flux2-klein").to_body(1, "m")["steps"] == 8
    body = job("sdxl", width=1280, height=720, steps=30, cfg_scale=5, negative_prompt=" blurry ").to_body(1, "m")
    assert body == {"model": "m", "prompt": "a fox", "seed": 1, "width": 1280, "height": 720, "steps": 30,
                    "cfgscale": 5.0, "negativeprompt": "blurry"}
    assert job("image").to_body(1, "m") == {"model": "m", "prompt": "a fox", "seed": 1, "width": 1024, "height": 1024}
    with pytest.raises(ValidationError):
        job("flux", width=1000)                      # not a multiple of 16


def test_text_to_video_body():
    assert job("wan").to_body(1, "wan.safetensors") == {
        "prompt": "a fox", "seed": 1, "videoformat": "h264-mp4", "width": 832, "height": 480, "videofps": 16,
        "model": "wan.safetensors", "textvideoframes": 81, "steps": 20, "cfgscale": 6}
    body = job("wan").to_body(1, "high.safetensors", swap_model="low.safetensors")
    assert (body["refinermodel"], body["refinermethod"], body["refinercontrolpercentage"]) == (
        "low.safetensors", "StepSwap", 0.5)
    assert job("video").to_body(1, "m") == {"prompt": "a fox", "seed": 1, "videoformat": "h264-mp4",
                                            "width": 832, "height": 480, "model": "m"}


def test_image_to_video_body_uses_the_video_stage():
    body = job("wan-i2v", first_frame="data:image/png;base64,AAAA", seconds=2).to_body(
        1, "i2v-high.safetensors", base_model="sdxl.safetensors", swap_model="i2v-low.safetensors")
    assert body == {
        "prompt": "a fox", "seed": 1, "videoformat": "h264-mp4", "width": 832, "height": 480, "videofps": 16,
        "model": "sdxl.safetensors", "initimagecreativity": 0, "videomodel": "i2v-high.safetensors",
        "videoresolution": "Image", "videoframes": 33, "videosteps": 20, "videocfg": 4,
        "videoswapmodel": "i2v-low.safetensors"}


def test_video_lengths_follow_the_models_ladder():
    assert job("wan", seconds=2).num_frames() == 33          # 32 -> 4k+1
    assert job("ltx2", frames=90).num_frames() == 97         # 8k+1
    assert job("minimax-h3", seconds=1).num_frames() == 39   # 17k+5
    with pytest.raises(ValidationError, match="mutually exclusive"):
        job("wan", frames=33, seconds=2)
    with pytest.raises(ValidationError, match="over this model's 161"):
        job("wan", seconds=11)
    with pytest.raises(ValidationError, match="first_frame is required"):
        job("wan-i2v")
    with pytest.raises(ValidationError, match="last_frame needs a first_frame"):
        job("ltx2", last_frame="data:image/png;base64,AAAA")


@pytest.mark.parametrize("key", list(SPECS))
def test_every_profile_builds_a_worker(key):
    profile = build_profile(key)
    worker = build_worker(profile, "some-model")
    assert worker.__name__ == "SwarmUIWorker" and profile.catalog_id == f"swarmui/{key}"
    assert profile.job(prompt="x", **({"first_frame": "data:image/png;base64,AAAA"}
                                      if profile.needs_base_model and not profile.spec.text else {}))
