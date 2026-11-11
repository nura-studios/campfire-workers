from pathlib import Path

import pytest
from pydantic import ValidationError

from h3_campfire.worker import (
    MODEL_ID, H3CatalogRequest,
    H3Request, H3Worker, align_frames, parse_progress, progress_fraction,
)


def argv(job, inputs=None):
    return H3Worker.build_argv(job, 7, Path("/out/h3.mp4"), inputs or {})


def test_defaults_always_stream_from_ssd():
    a = argv(H3Request(prompt="a fox"))
    assert "--ssd-streaming" in a
    assert a[a.index("-p") + 1] == "a fox"
    assert a[a.index("--seed") + 1] == "7"
    assert a[a.index("--width") + 1] == "864"
    assert "--frames" not in a and "--seconds" not in a
    assert "--use-int8-row-fc2" not in a


def test_tuning_flags():
    job = H3Request(prompt="x", width=512, height=512, render_width=256, render_height=256,
                    frames=22, steps=4, reuse=1, layers=45, core_reuse=4,
                    token_reduction=True, debug_flags=["use-reference-rope"])
    a = argv(job)
    for flag, val in [("--frames", "22"), ("--steps", "4"), ("--layers", "45"),
                      ("--core-reuse", "4"), ("--render-width", "256")]:
        assert a[a.index(flag) + 1] == val
    assert {"--token-reduction", "--use-reference-rope"} <= set(a)


def test_references_keep_order():
    job = H3Request(prompt="x", references=[
        {"kind": "image", "url": "data:,a"},
        {"kind": "video_audio", "url": "data:,b", "audio_url": "data:,c"},
        {"kind": "audio", "url": "data:,d"},
    ])
    inputs = {"ref0": Path("/s/ref0"), "ref1": Path("/s/ref1"),
              "ref1_audio": Path("/s/ref1_audio"), "ref2": Path("/s/ref2")}
    a = argv(job, inputs)
    i = a.index("--ref-image")
    assert a[i:i + 7] == ["--ref-image", "/s/ref0", "--ref-video-audio", "/s/ref1",
                          "/s/ref1_audio", "--ref-audio", "/s/ref2"]
    assert H3Worker._input_files(job).keys() == inputs.keys()


@pytest.mark.parametrize("bad", [
    {"width": 500},
    {"width": 1344, "height": 1344},
    {"frames": 22, "seconds": 1.0},
    {"frames": 400},
    {"reuse": 2, "core_reuse": 4},
    {"render_width": 256},
    {"render_width": 256, "render_height": 256},            # 864x480 aspect
    {"first_frame": "data:,a", "references": [{"kind": "image", "url": "data:,b"}]},
    {"references": [{"kind": "audio", "url": "data:,b"}]},
    {"references": [{"kind": "video_audio", "url": "data:,b"}]},
    {"references": [{"kind": "image", "url": "data:,x"}] * 10},
    {"debug_flags": ["use-int8-row-fc2"]},
])
def test_rejected(bad):
    with pytest.raises(ValidationError):
        H3Request(prompt="x", **bad)


def test_align_frames():
    assert [align_frames(n) for n in (5, 6, 22, 23, 56, 345, 362)] == [5, 22, 22, 39, 56, 345, 362]


def test_progress_parsing():
    assert parse_progress("denoise enqueue              3/20  ") == ("denoise enqueue", 3, 20)
    assert parse_progress("text encoder                50/50  ") == ("text encoder", 50, 50)
    assert parse_progress("h3: wrote out.mp4") is None
    assert progress_fraction("denoise enqueue", 20, 20) == pytest.approx(0.88)
    assert progress_fraction("mystery phase", 1, 2) is None


def test_catalog_function_published():
    meta = H3Worker.__campfire_metadata__
    fns = meta.functions if hasattr(meta, "functions") else meta["functions"]
    assert any(MODEL_ID in str(f) for f in (fns.values() if isinstance(fns, dict) else fns))
    job = H3CatalogRequest(prompt="x")
    assert "--ssd-streaming" in argv(job)


def test_no_profile_field():
    # Showcraft fills any `profile` field with a speed/quality tier ("quality").
    assert "profile" not in H3Request.model_json_schema()["properties"]
    assert "--profile" not in argv(H3Request(prompt="x", profile="quality"))
