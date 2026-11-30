import pytest
from pydantic import ValidationError

from localai_campfire.profiles import SPECS, ProfileError, build_profile, from_env, profile_key
from localai_campfire.runtime import build_worker


def job(key, **fields):
    return build_profile(key).job(prompt="a fox", **fields)


def fields(key):
    return set(build_profile(key).job.model_json_schema()["properties"])


@pytest.mark.parametrize("model_id, key", [
    ("flux.1-kontext-dev", "flux-kontext"),
    ("flux.2-klein-4b", "flux2"),
    ("flux.2-dev", "flux2"),
    ("flux.1-dev-ggml", "flux"),
    ("flux.3-image-klein", "flux"),
    ("qwen-image-edit-2509", "qwen-image-edit"),
    ("qwen-image-2.1-q4_k-ggml", "qwen-image"),
    ("Z-Image-Turbo", "z-image-turbo"),
    ("z-image-diffusers", "z-image"),
    ("sd-3.5-large-ggml", "sd3"),
    ("stable-diffusion-3-medium", "sd3"),
    ("wan-2.1-flf2v-14b-720p-ggml", "wan-flf2v"),
    ("wan-2.1-i2v-14b-480p-ggml", "wan-i2v"),
    ("wan-2.1-t2v-1.3b-ggml", "wan"),
    ("ltx-2.3-22b-distilled-ggml", "ltx"),
    ("minimax-h3-ref2va-pruned-q4-ggml", "minimax-h3-ref2va"),
    ("minimax-h3-fl2va-pruned-q4-ggml", "minimax-h3"),
    ("dreamshaper", None),              # no family: LOCALAI_PROFILE=image
    ("qwen3-8b", None),                 # a chat model
])
def test_profile_from_model_id(model_id, key):
    assert profile_key(model_id) == key


def test_from_env():
    profile, model = from_env({"LOCALAI_MODEL": "flux.2-klein-4b"})
    assert (profile.key, model, profile.kind) == ("flux2", "flux.2-klein-4b", "image")
    profile, _ = from_env({"LOCALAI_MODEL": "longcat-video", "LOCALAI_PROFILE": "video"})
    assert (profile.key, profile.endpoint) == ("video", "/video")
    for env in ({}, {"LOCALAI_MODEL": "dreamshaper"},
                {"LOCALAI_MODEL": "flux.2-klein-4b", "LOCALAI_PROFILE": "nope"}):
        with pytest.raises(ProfileError):
            from_env(env)


def test_each_model_gets_only_its_own_fields():
    assert fields("flux") == {"prompt", "width", "height", "steps", "seed"}
    assert fields("flux2") == fields("flux") | {"references"}
    assert fields("qwen-image") == fields("flux") | {"negative_prompt"}
    assert fields("image") == fields("qwen-image")
    assert fields("wan") == {"prompt", "width", "height", "frames", "seconds", "steps", "cfg_scale",
                             "negative_prompt", "seed"}
    assert fields("wan-flf2v") == fields("wan") | {"first_frame", "last_frame"}
    assert not {"cfg_scale", "negative_prompt"} & fields("minimax-h3")
    assert "reference_images" in fields("minimax-h3-ref2va") and "first_frame" not in fields("minimax-h3-ref2va")
    assert "fps" in fields("video") and "seconds" not in fields("video")


def test_image_body_leaves_defaults_to_localai():
    assert job("flux", seed=3).to_body(3) == {"prompt": "a fox", "seed": 3, "size": "1024x1024"}
    assert job("z-image-turbo").to_body(1)["step"] == 9
    body = job("qwen-image", width=1280, height=720, steps=30, negative_prompt=" blurry ").to_body(1)
    assert body == {"prompt": "a fox", "seed": 1, "size": "1280x720", "step": 30, "negative_prompt": "blurry"}
    with pytest.raises(ValidationError):
        job("flux", width=1000)                      # not a multiple of 16
    with pytest.raises(ValidationError):
        job("flux", steps=0)


def test_video_lengths_follow_the_models_ladder():
    assert job("wan").to_body(1) == {"prompt": "a fox", "seed": 1, "width": 832, "height": 480,
                                     "num_frames": 33, "fps": 16}
    assert job("wan", seconds=2).num_frames() == 33          # 32 -> 4k+1
    assert job("ltx", frames=90).num_frames() == 97          # 8k+1
    h3 = job("minimax-h3", seconds=1).to_body(1)
    assert h3["num_frames"] == 39 and "fps" not in h3        # 17k+5; the engine fixes 24 fps
    assert job("video").to_body(1) == {"prompt": "a fox", "seed": 1}
    assert job("video", frames=40, fps=12, cfg_scale=5).to_body(1) == {
        "prompt": "a fox", "seed": 1, "num_frames": 40, "fps": 12, "cfg_scale": 5.0}
    with pytest.raises(ValidationError, match="mutually exclusive"):
        job("wan", frames=33, seconds=2)
    with pytest.raises(ValidationError, match="over this model's 161"):
        job("wan", seconds=11)
    with pytest.raises(ValidationError, match="first_frame is required"):
        job("wan-i2v")


@pytest.mark.parametrize("key", list(SPECS))
def test_every_profile_builds_a_worker(key):
    profile = build_profile(key)
    worker = build_worker(profile, "some-model")
    assert worker.__name__ == "LocalAIWorker" and profile.catalog_id == f"localai/{key}"
    assert profile.job.model_json_schema()["properties"]["prompt"]
