"""The slice of SwarmUI's API this worker uses.

Plain calls are ``POST /API/<Route>`` with a JSON body carrying a
``session_id``; errors mostly come back as HTTP 200 with an ``error`` key.
Generation goes over the ``GenerateText2ImageWS`` WebSocket, which sends one
JSON object per frame: ``status``, ``gen_progress``, then an ``image`` per
output (a video too), and ``socket_intention: close``. With ``donotsave`` the
output arrives inline as a data URL and nothing is written to SwarmUI's
output folder.

Closing the socket does not stop a generation; ``InterruptAll`` does, for this
session's jobs only.
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect

DEFAULT_URL = "http://127.0.0.1:7801"
POLL_SECONDS = 0.5


class SwarmUIError(RuntimeError):
    pass


class Cancelled(SwarmUIError):
    pass


@dataclass(frozen=True)
class Output:
    data: bytes
    mime: str


class SwarmUI:
    def __init__(self, base_url: str = DEFAULT_URL, authorization: Optional[str] = None,
                 stall_timeout: float = 1800.0, ws_url: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self._ws_url = (ws_url or "ws" + self.base_url[4:]).rstrip("/")   # http -> ws, https -> wss
        self._headers = {"Authorization": authorization} if authorization else {}
        self._stall_timeout = stall_timeout
        self._http = httpx.Client(base_url=self.base_url, headers=self._headers,
                                  timeout=httpx.Timeout(connect=10.0, read=600.0, write=600.0, pool=10.0))
        self._session: Optional[str] = None

    # -- plain calls --------------------------------------------------------

    def _post(self, route: str, body: dict[str, Any], timeout: Any = httpx.USE_CLIENT_DEFAULT) -> dict[str, Any]:
        try:
            response = self._http.post(f"/API/{route}", json=body, timeout=timeout)
        except httpx.TransportError as e:
            raise SwarmUIError(
                f"SwarmUI is not reachable at {self.base_url} ({e}); start it or set SWARMUI_URL") from e
        try:
            data = response.json()
        except ValueError as e:
            raise SwarmUIError(f"SwarmUI answered {response.status_code} to {route} with something that is "
                               f"not JSON; is SWARMUI_URL a SwarmUI server?") from e
        if not isinstance(data, dict):
            raise SwarmUIError(f"SwarmUI's answer to {route} is not an object")
        return data

    def session(self) -> str:
        if self._session is None:
            data = self._post("GetNewSession", {})
            if "session_id" not in data:
                raise SwarmUIError(f"SwarmUI gave no session: {data.get('error') or data}")
            self._session = data["session_id"]
        return self._session

    def call(self, route: str, body: Optional[dict[str, Any]] = None, timeout: Any = httpx.USE_CLIENT_DEFAULT,
             ) -> dict[str, Any]:
        """One API call; a fresh session is taken once if SwarmUI has forgotten ours (a restart)."""
        for attempt in (0, 1):
            data = self._post(route, {**(body or {}), "session_id": self.session()}, timeout)
            if data.get("error_id") == "invalid_session_id" and attempt == 0:
                self._session = None
                continue
            if "error" in data:
                raise SwarmUIError(f"SwarmUI: {data['error']}")
            return data
        raise AssertionError("unreachable")

    def models(self) -> list[dict[str, Any]]:
        """Every main model SwarmUI has, each with its ``name`` and ``architecture``."""
        return self.call("ListModels", {"path": "", "depth": 10, "subtype": "Stable-Diffusion",
                                        "sortBy": "Name", "allowRemote": True}).get("files") or []

    def status(self) -> dict[str, Any]:
        return self.call("GetCurrentStatus")

    def load(self, model: str) -> None:
        self.call("SelectModel", {"model": model}, timeout=None)

    def interrupt(self) -> None:
        """Stop this session's generations."""
        self.call("InterruptAll", {"other_sessions": False}, timeout=30.0)

    # -- generation ---------------------------------------------------------

    def generate(
        self,
        body: dict[str, Any],
        on_progress: Callable[[float, str], None] = lambda fraction, stage: None,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> list[Output]:
        """Run one generation and return what it made, in order."""
        for attempt in (0, 1):
            try:
                return self._generate(body, on_progress, cancelled)
            except _InvalidSession:
                self._session = None
                if attempt:
                    raise SwarmUIError("SwarmUI keeps refusing the session it just gave")
        raise AssertionError("unreachable")

    def _generate(self, body, on_progress, cancelled) -> list[Output]:
        request = {"images": 1, "donotsave": True, "nopreviews": True, **body, "session_id": self.session()}
        outputs: list[Output] = []
        try:
            socket = connect(f"{self._ws_url}/API/GenerateText2ImageWS", additional_headers=self._headers,
                             max_size=None, open_timeout=10)
        except (OSError, WebSocketException, TimeoutError) as e:
            raise SwarmUIError(
                f"SwarmUI is not reachable at {self.base_url} ({e}); start it or set SWARMUI_URL") from e
        with socket:
            socket.send(json.dumps(request))
            last = time.monotonic()
            while True:
                try:
                    frame = socket.recv(timeout=POLL_SECONDS)
                except TimeoutError:
                    if cancelled():
                        try:
                            self.interrupt()
                        except SwarmUIError:
                            pass
                        raise Cancelled("cancelled")
                    if time.monotonic() - last > self._stall_timeout:
                        raise SwarmUIError("SwarmUI sent nothing for too long (SWARMUI_STALL_TIMEOUT)")
                    continue
                except ConnectionClosed:
                    break
                last = time.monotonic()
                try:
                    message = json.loads(frame)
                except ValueError as e:
                    raise SwarmUIError(f"SwarmUI sent a frame that is not JSON: {str(frame)[:200]!r}") from e
                if message.get("error_id") == "invalid_session_id":
                    raise _InvalidSession()
                if "error" in message:
                    raise SwarmUIError(f"SwarmUI: {message['error']}")
                if "gen_progress" in message:
                    progress = message["gen_progress"]
                    on_progress(float(progress.get("overall_percent") or 0), "generating")
                elif "status" in message:
                    status = message["status"] or {}
                    if status.get("loading_models"):
                        on_progress(0.0, "loading the model")
                    elif status.get("waiting_backends"):
                        on_progress(0.0, "waiting for a backend")
                elif "image" in message:
                    if _index(message.get("batch_index")) >= 0:      # below 0: intermediates and grids
                        outputs.append(self._output(message["image"]))
                elif message.get("socket_intention") == "close":
                    break
        if not outputs:
            raise SwarmUIError("SwarmUI finished without an output; see its server log")
        return outputs

    def _output(self, value: str) -> Output:
        if value.startswith("data:"):
            head, _, data = value.partition(",")
            return Output(base64.b64decode(data), head[5:].split(";")[0])
        # A server set to always save hands back a path instead.
        try:
            response = self._http.get("/" + value.lstrip("/"))
            response.raise_for_status()
        except httpx.HTTPError as e:
            raise SwarmUIError(f"could not fetch the output {value!r} from SwarmUI: {e}") from e
        return Output(response.content, response.headers.get("content-type", "").split(";")[0])


class _InvalidSession(Exception):
    pass


def _index(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
