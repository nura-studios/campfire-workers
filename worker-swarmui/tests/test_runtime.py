"""The worker against a fake SwarmUI: its JSON API on one port, its generation WebSocket on another."""
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image
from websockets.sync.server import serve

from swarmui_campfire import runtime
from swarmui_campfire.client import Cancelled, SwarmUI, SwarmUIError
from swarmui_campfire.profiles import build_profile
from swarmui_campfire.runtime import SEED_HEADER, build_worker

MP4 = b"\x00\x00\x00\x18ftypmp42 not really a video"


def image(color="red", fmt="PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(out, format=fmt)
    return out.getvalue()


def data_url(data: bytes, mime="image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


class Fake(BaseHTTPRequestHandler):
    models: list = []
    calls: list = []            # (route, body) of every API call
    jobs: list = []             # generation requests, as sent on the socket
    mode: str = ""
    backend: str = "running"
    sessions: int = 0
    interrupted = threading.Event()

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        route = self.path.removeprefix("/API/")
        Fake.calls.append((route, body, self.headers.get("Authorization")))
        status, reply = 200, {"success": True}
        if route == "GetNewSession":
            Fake.sessions += 1
            reply = {"session_id": f"s{Fake.sessions}", "user_id": "local"}
        elif body.get("session_id") != f"s{Fake.sessions}":
            status, reply = 401, {"error": "Invalid session ID.", "error_id": "invalid_session_id"}
        elif route == "ListModels":
            reply = {"folders": [], "files": Fake.models}
        elif route == "GetCurrentStatus":
            reply = {"status": {}, "backend_status": {"status": Fake.backend, "message": "ComfyUI failed to start"}}
        elif route == "InterruptAll":
            Fake.interrupted.set()
        elif route == "SelectModel" and body["model"] == "broken.safetensors":
            reply = {"error": "Model failed to load."}
        raw = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def socket_handler(ws):
    request = json.loads(ws.recv())
    Fake.jobs.append(request)
    send = lambda message: ws.send(json.dumps(message))
    if request.get("session_id") != f"s{Fake.sessions}":
        return send({"error": "Invalid session ID.", "error_id": "invalid_session_id"})
    send({"status": {"waiting_gens": 1, "loading_models": 1, "waiting_backends": 0, "live_gens": 0},
          "backend_status": {"status": "running"}})
    if Fake.mode == "error":
        return send({"error": "Invalid value for parameter Model: Invalid model value for param Model - 'x'"})
    if Fake.mode == "hang":
        Fake.interrupted.wait(10)
        return send({"error": "Generation session interrupted."})
    send({"keep_alive": True})
    for step in (1, 2):
        send({"gen_progress": {"batch_index": "0", "request_id": "r", "overall_percent": step / 2,
                               "current_percent": step / 2}})
    video = "videoformat" in request
    if video and Fake.mode == "still-too":        # an image stage ran before the video one
        send({"image": data_url(image("green")), "batch_index": "0", "request_id": "r", "metadata": None})
    send({"image": data_url(image("black")), "batch_index": "-10", "request_id": "r", "metadata": None})
    send({"image": data_url(MP4, "video/mp4") if video else data_url(image("blue")), "batch_index": "0",
          "request_id": "r", "metadata": json.dumps({"sui_image_params": {"seed": request["seed"]}})})
    send({"discard_indices": []})
    send({"socket_intention": "close"})


@pytest.fixture
def server(monkeypatch):
    Fake.calls, Fake.jobs, Fake.mode, Fake.backend, Fake.sessions = [], [], "", "running", 0
    Fake.interrupted.clear()
    Fake.models = [
        {"name": "Flux/flux1-dev.safetensors", "architecture": "Flux.1-dev"},
        {"name": "flux-2-klein-4b.safetensors", "architecture": "flux.2-klein-4b"},
        {"name": "OfficialStableDiffusion/sd_xl_base_1.0.safetensors", "architecture": "stable-diffusion-xl-v1-base"},
        {"name": "wan2.1_t2v_1.3B_fp16.safetensors", "architecture": "wan-2_1-text2video-1_3b"},
        {"name": "wan2.2_i2v_high_noise_14B.safetensors", "architecture": "wan-2_2-image2video-14b"},
        {"name": "wan2.2_i2v_low_noise_14B.safetensors", "architecture": "wan-2_2-image2video-14b"},
        {"name": "mystery.safetensors", "architecture": None},
    ]
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    wsd = serve(socket_handler, "127.0.0.1", 0)
    threading.Thread(target=wsd.serve_forever, daemon=True).start()
    http_url, ws_url = f"http://127.0.0.1:{httpd.server_port}", f"ws://127.0.0.1:{wsd.socket.getsockname()[1]}"
    monkeypatch.setenv("SWARMUI_URL", http_url)
    monkeypatch.setattr("swarmui_campfire.client.POLL_SECONDS", 0.05)
    real = runtime.SwarmUI
    monkeypatch.setattr(runtime, "SwarmUI", lambda *a, **kw: real(*a, ws_url=ws_url, **kw))
    yield lambda **kw: real(http_url, ws_url=ws_url, **kw)
    Fake.interrupted.set()
    httpd.shutdown()
    wsd.shutdown()


def worker(key, model):
    w = build_worker(build_profile(key), model)()
    w.warm_up("cpu")
    return w


def test_image_job(server, monkeypatch):
    w = worker("flux2-klein", "flux-2-klein-4b")           # .safetensors is optional, as in SwarmUI
    reports = []
    monkeypatch.setattr(type(w._progress), "report", lambda self, f, m="": reports.append((round(f, 3), m)))
    job = w.profile.job(prompt="a fox", seed=5, width=768, height=512,
                        references=[data_url(image()), data_url(image("green", "WEBP"), "image/webp")])
    out = w.execute(job).to_return_value()
    assert out.content_type == "image/png" and out.headers[SEED_HEADER] == "5"
    assert Image.open(io.BytesIO(out.data)).getpixel((0, 0)) == (0, 0, 255)     # not the -10 intermediate
    assert reports == [(0.0, "waiting for SwarmUI"), (0.0, "loading the model"), (0.5, "generating"),
                       (0.95, "generating"), (1.0, "done")]
    request = Fake.jobs[-1]
    first, second = request.pop("promptimages")
    assert first == data_url(image()) and second.startswith("data:image/png;base64,")   # WebP re-encoded
    assert request == {"images": 1, "donotsave": True, "nopreviews": True, "session_id": "s1",
                       "model": "flux-2-klein-4b", "prompt": "a fox", "seed": 5, "width": 768, "height": 512,
                       "steps": 8, "cfgscale": 1}


def test_random_seed_is_sent_and_reported(server):
    w = worker("flux", "Flux/flux1-dev.safetensors")
    out = w.execute(w.profile.job(prompt="a fox")).to_return_value()
    assert out.headers[SEED_HEADER] == str(Fake.jobs[-1]["seed"]) and 0 <= Fake.jobs[-1]["seed"] < 2 ** 31


def test_text_to_video_job(server):
    w = worker("wan", "wan2.1_t2v_1.3B_fp16.safetensors")
    out = w.execute(w.profile.job(prompt="a fox", seed=1)).to_return_value()
    assert out.content_type == "video/mp4" and out.data == MP4
    request = Fake.jobs[-1]
    assert request["model"] == "wan2.1_t2v_1.3B_fp16.safetensors" and request["textvideoframes"] == 81
    assert "videomodel" not in request


def test_image_to_video_job_borrows_an_image_model(server, monkeypatch):
    monkeypatch.setenv("SWARMUI_SWAP_MODEL", "wan2.2_i2v_low_noise_14B.safetensors")
    w = worker("wan-i2v", "wan2.2_i2v_high_noise_14B.safetensors")
    Fake.mode = "still-too"
    out = w.execute(w.profile.job(prompt="a fox", seed=1, first_frame=data_url(image()))).to_return_value()
    assert out.data == MP4
    request = Fake.jobs[-1]
    assert request["model"] == "Flux/flux1-dev.safetensors"                 # the first image model listed
    assert request["videomodel"] == "wan2.2_i2v_high_noise_14B.safetensors"
    assert request["videoswapmodel"] == "wan2.2_i2v_low_noise_14B.safetensors"
    assert request["initimage"] == data_url(image()) and request["initimagecreativity"] == 0

    monkeypatch.setenv("SWARMUI_BASE_MODEL", "OfficialStableDiffusion/sd_xl_base_1.0")
    assert worker("wan-i2v", "wan2.2_i2v_high_noise_14B.safetensors")._base_model.startswith("Official")
    monkeypatch.setenv("SWARMUI_BASE_MODEL", "nope.safetensors")
    with pytest.raises(RuntimeError, match=r"does not list 'nope.safetensors' \(SWARMUI_BASE_MODEL\)"):
        worker("wan-i2v", "wan2.2_i2v_high_noise_14B.safetensors")


def test_image_to_video_needs_some_image_model(server):
    Fake.models = [m for m in Fake.models if (m["architecture"] or "").startswith("wan")]
    with pytest.raises(RuntimeError, match="needs an image model alongside"):
        worker("wan-i2v", "wan2.2_i2v_high_noise_14B.safetensors")


def test_warm_up_refuses_a_model_swarmui_does_not_have(server):
    with pytest.raises(RuntimeError, match="does not list 'flux1-dev.safetensors'.*Flux/flux1-dev.safetensors"):
        worker("flux", "flux1-dev.safetensors")             # the folder is part of the name
    with pytest.raises(RuntimeError, match="Its video models: wan2.1_t2v_1.3B_fp16.safetensors, wan2.2"):
        worker("wan", "wan2.1_t2v_14B.safetensors")


def test_warm_up_refuses_the_wrong_profile(server):
    with pytest.raises(RuntimeError, match="architecture 'stable-diffusion-xl-v1-base'.*SWARMUI_PROFILE to sdxl"):
        worker("flux", "OfficialStableDiffusion/sd_xl_base_1.0.safetensors")
    with pytest.raises(RuntimeError, match="SWARMUI_PROFILE to wan-i2v"):
        worker("image", "wan2.2_i2v_high_noise_14B.safetensors")
    worker("image", "mystery.safetensors")                  # no architecture detected: allowed


def test_warm_up_checks_the_backend_and_preloads(server, monkeypatch):
    monkeypatch.setenv("SWARMUI_PRELOAD", "1")
    monkeypatch.setenv("SWARMUI_AUTHORIZATION", "secret")
    worker("flux", "flux/flux1-dev")
    assert [(route, auth) for route, _, auth in Fake.calls] == [
        ("GetNewSession", "secret"), ("ListModels", "secret"), ("GetCurrentStatus", "secret"),
        ("SelectModel", "secret")]
    assert Fake.calls[-1][1]["model"] == "Flux/flux1-dev.safetensors"
    Fake.backend = "errored"
    with pytest.raises(RuntimeError, match="no working backend.*ComfyUI failed to start"):
        worker("flux", "Flux/flux1-dev.safetensors")


def test_generation_errors_carry_swarmuis_message(server):
    w = worker("flux", "Flux/flux1-dev.safetensors")
    Fake.mode = "error"
    with pytest.raises(SwarmUIError, match="Invalid model value for param Model"):
        w.execute(w.profile.job(prompt="x"))
    with pytest.raises(SwarmUIError, match="Model failed to load"):
        server().load("broken.safetensors")


def test_a_forgotten_session_is_renewed(server):
    client = server()
    client.models()
    Fake.sessions += 1                    # SwarmUI restarted: s1 is gone
    assert client.models() and client._session == "s3"
    Fake.sessions += 1
    assert client.generate({"model": "m", "prompt": "x", "seed": 1})[0].mime == "image/png"
    assert [j["session_id"] for j in Fake.jobs] == ["s3", "s5"]


def test_cancel_interrupts_the_generation(server):
    client = server()
    Fake.mode = "hang"
    started = time.monotonic()
    with pytest.raises(Cancelled):
        client.generate({"model": "m", "prompt": "x"}, cancelled=lambda: True)
    assert time.monotonic() - started < 5 and Fake.interrupted.is_set()
    assert Fake.calls[-1][:2] == ("InterruptAll", {"other_sessions": False, "session_id": "s1"})


def test_a_silent_server_times_out(server):
    Fake.mode = "hang"
    with pytest.raises(SwarmUIError, match="SWARMUI_STALL_TIMEOUT"):
        server(stall_timeout=0.2).generate({"model": "m", "prompt": "x"})


def test_unreachable_server_says_so():
    with pytest.raises(SwarmUIError, match="not reachable at http://127.0.0.1:9"):
        SwarmUI("http://127.0.0.1:9").models()
