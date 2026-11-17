"""The worker against a fake MLX-Serve speaking its documented wire format."""
import base64
import io
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from mlx_serve_campfire.client import MlxServe, MlxServeError
from mlx_serve_campfire.profiles import build_profile
from mlx_serve_campfire.runtime import SEED_HEADER, build_worker


def png(color="red", size=(8, 8)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


def data_url(data: bytes, mime="image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


class Fake(BaseHTTPRequestHandler):
    models: list = []
    requests: list = []
    fail: str = ""

    def log_message(self, *args):
        pass

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, json.dumps({"object": "list", "data": Fake.models}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.requests.append((self.path, body))
        if Fake.fail == "400":
            return self._send(400, b'{"error":{"message":"\'transparent\' requires a Qwen-Image model"}}')
        events = [{"type": "progress", "stage": "load", "step": 0, "total": 0},
                  {"type": "progress", "stage": "Generating", "step": 1, "total": 2},
                  {"type": "progress", "stage": "Generating", "step": 2, "total": 2},
                  {"type": "progress", "stage": "Decoding image", "step": 2, "total": 2}]
        if Fake.fail == "error":
            events.append({"type": "error", "message": "out_of_memory"})
        elif self.path == "/v1/images/generations":
            events.append({"type": "complete", "created": 0,
                           "data": [{"b64_json": base64.b64encode(png("blue")).decode()}]})
        else:
            w, h, n = body["width"], body["height"], body["num_frames"]
            events.append({
                "type": "complete", "created": 0, "frames": n, "width": w, "height": h, "fps": 24,
                "format": "rgb8", "data": base64.b64encode(bytes(n * w * h * 3)).decode(),
                "audio_sample_rate": 48000, "audio_channels": 2, "audio_format": "pcm_s16le",
                "audio_data": base64.b64encode(bytes(48000 * 4 * n // 24)).decode()})
        self._send(200, "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode(), "text/event-stream")


@pytest.fixture
def server(monkeypatch):
    Fake.requests, Fake.fail = [], ""
    Fake.models = [
        {"id": "krea/Krea-2-Turbo", "capabilities": ["image"], "architecture": "krea2_turbo", "state": "unloaded"},
        {"id": "x/flux2-klein-4b", "capabilities": ["image"], "architecture": "flux2_klein"},
        {"id": "ddalcu/MiniMax-H3-MLX-Serve-4bit", "capabilities": ["video"], "architecture": "minimax_h3"},
        {"id": "ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit", "capabilities": ["video"], "architecture": "minimax_h3"},
        {"id": "ddalcu/Qwen3.8-27B-MLX-Serve-8bit", "capabilities": ["chat"]},
    ]
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("MLX_SERVE_URL", f"http://127.0.0.1:{httpd.server_port}")
    yield httpd
    httpd.shutdown()


def worker(key, model_id):
    w = build_worker(build_profile(key), model_id)()
    w.warm_up("cpu")
    return w


def test_image_job(server, monkeypatch):
    w = worker("flux2", "x/flux2-klein-4b")
    reports = []
    monkeypatch.setattr(type(w._progress), "report", lambda self, f, m="": reports.append((round(f, 3), m)))
    job = w.profile.job(prompt="a fox", seed=5, quality="fast",
                        references=[data_url(png()), data_url(png("green"))])
    out = w.execute(job).to_return_value()
    assert out.content_type == "image/png" and out.headers[SEED_HEADER] == "5"
    assert Image.open(io.BytesIO(out.data)).getpixel((0, 0)) == (0, 0, 255)
    assert reports == [(0.0, "waiting for MLX-Serve"), (0.0, "load"), (0.475, "Generating 1/2"),
                       (0.9, "Generating 2/2"), (0.9, "Decoding image 2/2"), (1.0, "done")]
    path, body = Fake.requests[-1]
    assert path == "/v1/images/generations"
    assert body["image"] == base64.b64encode(png()).decode()
    assert body["ref_images"] == [base64.b64encode(png("green")).decode()]
    assert {k: v for k, v in body.items() if k not in ("image", "ref_images")} == {
        "model": "x/flux2-klein-4b", "prompt": "a fox", "seed": 5, "steps": 4, "size": "1024x1024",
        "mode": "edit", "stream": True}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_job_is_encoded_to_mp4_with_audio(server, tmp_path):
    w = worker("minimax-h3", "ddalcu/MiniMax-H3-MLX-Serve-4bit")
    job = w.profile.job(prompt="a fox", width=256, height=256, frames=22, first_frame=data_url(png()))
    out = w.execute(job).to_return_value()
    assert out.content_type == "video/mp4"
    path, body = Fake.requests[-1]
    assert path == "/v1/video/generations" and body["num_frames"] == 22
    assert body["first_frame_image"] == base64.b64encode(png()).decode()
    mp4 = tmp_path / "out.mp4"
    mp4.write_bytes(out.data)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames",
         "-of", "json", str(mp4)], capture_output=True, text=True, check=True).stdout)["streams"]
    video = next(s for s in probe if s["codec_type"] == "video")
    assert (video["width"], video["height"], video["nb_frames"]) == (256, 256, "22")
    assert any(s["codec_type"] == "audio" for s in probe)


def clip(tmp_path, name, seconds, size="1920x1080", audio=True) -> str:
    out = tmp_path / name
    sound = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"] if audio else []
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=size={size}:rate=30:duration={seconds}", *sound, "-pix_fmt", "yuv420p", str(out)],
                   check=True)
    return data_url(out.read_bytes(), "video/mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_reference_videos_go_as_frames(server, tmp_path):
    w = worker("minimax-h3-ref2va", "ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit")
    job = w.profile.job(prompt="a fox", width=256, height=256, frames=39, reference_videos=[
        {"url": clip(tmp_path, "long.mp4", 3)},                                  # 72 frames at 24 fps
        {"url": clip(tmp_path, "short.mp4", 1, size="360x640"), "silent": True},  # 24 frames, portrait
        {"url": clip(tmp_path, "mute.mp4", 1, audio=False)},
    ])
    w.execute(job)
    long, short, mute = Fake.requests[-1][1]["ref_videos"]
    # No longer than the clip being generated, and on the 17k+5 ladder.
    assert [len(v["frames"]) for v in (long, short, mute)] == [39, 22, 22]
    assert Image.open(io.BytesIO(base64.b64decode(long["frames"][0]))).size == (1024, 576)
    assert Image.open(io.BytesIO(base64.b64decode(short["frames"][0]))).size == (360, 640)
    wav = base64.b64decode(long["audio"])
    assert wav[:4] == b"RIFF" and "audio" not in short and "audio" not in mute
    # The soundtrack is cut to the frames sent: 39 frames at 24 fps of 44.1 kHz mono PCM16.
    assert abs(len(wav) - 39 / 24 * 44100 * 2) < 2000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_reference_video_too_short_or_too_big(server, tmp_path, monkeypatch):
    w = worker("minimax-h3-ref2va", "ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit")
    make = lambda url: w.profile.job(prompt="x", width=256, height=256, frames=39, reference_videos=[{"url": url}])
    with pytest.raises(Exception, match="at least 5 frames at 24 fps; this one has 2"):
        w.execute(make(clip(tmp_path, "tiny.mp4", 0.1)))
    monkeypatch.setattr("mlx_serve_campfire.runtime.MAX_REQUEST_BYTES", 10_000)
    with pytest.raises(Exception, match="60 MiB request budget"):
        w.execute(make(clip(tmp_path, "ok.mp4", 1)))
    assert not Fake.requests


def test_warm_up_refuses_a_model_mlx_serve_does_not_have(server):
    with pytest.raises(RuntimeError, match="does not list.*krea/Krea-2-Turbo, x/flux2-klein-4b"):
        worker("flux2", "mlx-community/flux2-klein-9b")


def test_warm_up_refuses_the_wrong_kind_of_model(server):
    with pytest.raises(RuntimeError, match="not a image model"):
        worker("flux2", "ddalcu/Qwen3.8-27B-MLX-Serve-8bit")
    with pytest.raises(RuntimeError, match="architecture 'krea2_turbo'"):
        worker("flux2", "krea/Krea-2-Turbo")       # MLX_SERVE_PROFILE forced to the wrong profile


def test_server_errors_carry_mlx_serves_message(server):
    w = worker("krea-2", "krea/Krea-2-Turbo")
    Fake.fail = "400"
    with pytest.raises(MlxServeError, match="400: 'transparent' requires a Qwen-Image model"):
        w.execute(w.profile.job(prompt="x"))
    Fake.fail = "error"
    with pytest.raises(MlxServeError, match="out_of_memory"):
        w.execute(w.profile.job(prompt="x"))


def test_progress_and_cancel(server):
    client = MlxServe(f"http://127.0.0.1:{server.server_port}")
    seen = []
    client.generate("/v1/images/generations", {"model": "m", "prompt": "x"},
                    on_progress=lambda *a: seen.append(a))
    assert seen == [("load", 0, 0), ("Generating", 1, 2), ("Generating", 2, 2), ("Decoding image", 2, 2)]
    with pytest.raises(MlxServeError, match="cancelled"):
        client.generate("/v1/images/generations", {"model": "m", "prompt": "x"}, cancelled=lambda: True)


def test_unreachable_server_says_so():
    with pytest.raises(MlxServeError, match="not reachable at http://127.0.0.1:9"):
        MlxServe("http://127.0.0.1:9").models()
