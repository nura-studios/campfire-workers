"""The worker against a fake LocalAI speaking its wire format."""
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from localai_campfire.client import Cancelled, LocalAI, LocalAIError
from localai_campfire.profiles import build_profile
from localai_campfire.runtime import SEED_HEADER, build_worker

MP4 = b"\x00\x00\x00\x18ftypmp42 not really a video"


def image(color="red", fmt="PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(out, format=fmt)
    return out.getvalue()


def data_url(data: bytes, mime="image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


class Fake(BaseHTTPRequestHandler):
    models: list = []
    requests: list = []
    fail: str = ""
    release = threading.Event()

    def log_message(self, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        Fake.requests.append((self.path, self.headers.get("Authorization")))
        self._send(200, {"object": "list", "data": Fake.models})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.requests.append((self.path, body))
        if self.path.startswith("/backend/"):
            Fake.release.set()
            return self._send(200, {"message": "ok"})
        if Fake.fail == "500":
            return self._send(500, {"error": {"code": 500, "message": "rpc error: out of memory", "type": ""}})
        if Fake.fail == "hang":
            Fake.release.wait(10)
            return self._send(500, {"error": {"message": "backend stopped"}})
        data = image("blue") if self.path == "/v1/images/generations" else MP4
        self._send(200, {"created": 0, "id": "x", "data": [{"index": 0, "b64_json": base64.b64encode(data).decode()}]})


@pytest.fixture
def server(monkeypatch):
    Fake.requests, Fake.fail = [], ""
    Fake.release.clear()
    Fake.models = [
        {"id": "flux.2-klein-4b", "object": "model", "capabilities": ["image"]},
        {"id": "Z-Image-Turbo", "object": "model", "capabilities": ["image"]},
        {"id": "wan-2.1-i2v-14b-480p-ggml", "object": "model", "capabilities": ["video"]},
        {"id": "minimax-h3-ref2va-pruned-q4-ggml", "object": "model", "capabilities": ["video"]},
        {"id": "qwen3-8b", "object": "model", "capabilities": ["chat"]},
    ]
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOCALAI_URL", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setattr("localai_campfire.client.POLL_SECONDS", 0.05)
    yield httpd
    Fake.release.set()
    httpd.shutdown()


def worker(key, model_id):
    w = build_worker(build_profile(key), model_id)()
    w.warm_up("cpu")
    return w


def posts():
    return [(path, body) for path, body in Fake.requests if isinstance(body, dict)]


def test_image_job(server, monkeypatch):
    w = worker("flux2", "flux.2-klein-4b")
    reports = []
    monkeypatch.setattr(type(w._progress), "report", lambda self, f, m="": reports.append((f, m)))
    job = w.profile.job(prompt="a fox", seed=5, width=768, height=512,
                        references=[data_url(image()), data_url(image("green", "WEBP"), "image/webp")])
    out = w.execute(job).to_return_value()
    assert out.content_type == "image/png" and out.headers[SEED_HEADER] == "5"
    assert Image.open(io.BytesIO(out.data)).getpixel((0, 0)) == (0, 0, 255)
    assert reports[0] == (0.0, "waiting for LocalAI") and reports[-1] == (1.0, "done")
    path, body = posts()[-1]
    assert path == "/v1/images/generations"
    first, second = body.pop("ref_images")
    assert first == base64.b64encode(image()).decode()          # bare base64, no data: prefix
    assert base64.b64decode(second).startswith(b"\x89PNG")      # WebP re-encoded
    assert body == {"model": "flux.2-klein-4b", "prompt": "a fox", "seed": 5, "size": "768x512",
                    "response_format": "b64_json"}


def test_random_seed_is_sent_and_reported(server):
    w = worker("z-image-turbo", "Z-Image-Turbo")
    out = w.execute(w.profile.job(prompt="a fox")).to_return_value()
    body = posts()[-1][1]
    assert out.headers[SEED_HEADER] == str(body["seed"]) and 0 <= body["seed"] < 2 ** 31
    assert body["step"] == 9


def test_video_job(server):
    w = worker("wan-i2v", "wan-2.1-i2v-14b-480p-ggml")
    out = w.execute(w.profile.job(prompt="a fox", seed=1, first_frame=data_url(image()))).to_return_value()
    assert out.content_type == "video/mp4" and out.data == MP4
    path, body = posts()[-1]
    assert path == "/video" and body.pop("start_image") == base64.b64encode(image()).decode()
    assert body == {"model": "wan-2.1-i2v-14b-480p-ggml", "prompt": "a fox", "seed": 1, "width": 832,
                    "height": 480, "num_frames": 33, "fps": 16, "response_format": "b64_json"}


def test_video_reference_images(server):
    w = worker("minimax-h3-ref2va", "minimax-h3-ref2va-pruned-q4-ggml")
    w.execute(w.profile.job(prompt="a fox", reference_images=[data_url(image()), data_url(image("green"))]))
    body = posts()[-1][1]
    assert len(body["ref_images"]) == 2 and "start_image" not in body and body["num_frames"] == 124


def test_warm_up_refuses_a_model_localai_does_not_have(server):
    with pytest.raises(RuntimeError, match="does not list 'flux.2-klein-9b'.*flux.2-klein-4b, Z-Image-Turbo"):
        worker("flux2", "flux.2-klein-9b")
    with pytest.raises(RuntimeError, match="does not list 'z-image-turbo'"):     # ids are case-sensitive
        worker("z-image-turbo", "z-image-turbo")


def test_warm_up_refuses_the_wrong_kind_of_model(server):
    with pytest.raises(RuntimeError, match="not a image model"):
        worker("image", "qwen3-8b")
    with pytest.raises(RuntimeError, match="not a video model"):
        worker("video", "flux.2-klein-4b")


def test_preload_and_api_key(server, monkeypatch):
    monkeypatch.setenv("LOCALAI_PRELOAD", "1")
    monkeypatch.setenv("LOCALAI_API_KEY", "secret")
    worker("flux2", "flux.2-klein-4b")
    assert Fake.requests == [("/v1/models/capabilities", "Bearer secret"),
                             ("/backend/load", {"model": "flux.2-klein-4b"})]


def test_server_errors_carry_localais_message(server):
    w = worker("flux2", "flux.2-klein-4b")
    Fake.fail = "500"
    with pytest.raises(LocalAIError, match="500: rpc error: out of memory"):
        w.execute(w.profile.job(prompt="x"))


def test_cancel_stops_the_models_backend(server):
    client = LocalAI(f"http://127.0.0.1:{server.server_port}")
    Fake.fail = "hang"
    started = time.monotonic()
    with pytest.raises(Cancelled):
        client.generate("/video", {"model": "m", "prompt": "x"}, cancelled=lambda: True)
    assert time.monotonic() - started < 5
    assert ("/backend/shutdown", {"model": "m"}) in posts()


def test_waiting_is_reported(server):
    client = LocalAI(f"http://127.0.0.1:{server.server_port}")
    Fake.fail = "hang"
    waited = []

    def on_wait(seconds):
        waited.append(seconds)
        if len(waited) == 3:
            Fake.release.set()

    with pytest.raises(LocalAIError, match="backend stopped"):
        client.generate("/video", {"model": "m", "prompt": "x"}, on_wait=on_wait)
    assert len(waited) >= 3 and waited == sorted(waited)


def test_unreachable_server_says_so():
    with pytest.raises(LocalAIError, match="not reachable at http://127.0.0.1:9"):
        LocalAI("http://127.0.0.1:9").models()
