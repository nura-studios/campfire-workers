"""The slice of LocalAI's HTTP API this worker uses.

``POST /v1/images/generations`` and ``POST /video`` block until the result is
ready and report nothing on the way. Closing the connection does not reliably
stop a generation either (a video keeps running), so a cancel stops the
model's backend with ``POST /backend/shutdown``; LocalAI loads it again on
the next request.
"""
from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any, Callable, Optional

import httpx

DEFAULT_URL = "http://127.0.0.1:8080"
POLL_SECONDS = 0.5


class LocalAIError(RuntimeError):
    pass


class Cancelled(LocalAIError):
    pass


def _error_message(status: int, body: bytes) -> str:
    try:
        error = json.loads(body)["error"]
        message = error["message"] if isinstance(error, dict) else str(error)
    except Exception:
        message = body.decode("utf-8", "replace").strip()[:2000]
    return f"LocalAI answered {status}: {message}"


class LocalAI:
    def __init__(self, base_url: str = DEFAULT_URL, api_key: Optional[str] = None,
                 timeout: float = 7200.0, transport: Optional[httpx.BaseTransport] = None):
        self.base_url = base_url.rstrip("/")
        # read: a whole generation, and before the first one a backend install
        # and a model load, all without a byte from the server.
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=600.0, pool=10.0),
            transport=transport,
        )

    def _json(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.ReadTimeout as e:
            raise LocalAIError("LocalAI did not answer in time (LOCALAI_TIMEOUT)") from e
        except httpx.TransportError as e:
            raise LocalAIError(
                f"LocalAI is not reachable at {self.base_url} ({e}); start it or set LOCALAI_URL") from e
        if response.status_code >= 400:
            raise LocalAIError(_error_message(response.status_code, response.content))
        try:
            return response.json()
        except ValueError as e:
            raise LocalAIError(f"LocalAI's answer to {path} is not JSON; is LOCALAI_URL a LocalAI server?") from e

    def models(self) -> list[dict[str, Any]]:
        """Installed models, each with the ``capabilities`` LocalAI gives it."""
        return self._json("GET", "/v1/models/capabilities").get("data") or []

    def load(self, model: str) -> None:
        self._json("POST", "/backend/load", json={"model": model})

    def stop(self, model: str) -> None:
        """Stop the model's backend, and with it whatever it is generating."""
        self._json("POST", "/backend/shutdown", json={"model": model}, timeout=30.0)

    def generate(
        self,
        path: str,
        body: dict[str, Any],
        cancelled: Callable[[], bool] = lambda: False,
        on_wait: Callable[[float], None] = lambda seconds: None,
    ) -> bytes:
        """POST a generation and return the file it made (PNG or MP4).

        The request runs on its own thread so this one can watch for a cancel;
        ``on_wait`` gets the seconds waited so far, about twice a second.
        """
        outcome: dict[str, Any] = {}

        def run() -> None:
            try:
                outcome["result"] = self._json("POST", path, json={**body, "response_format": "b64_json"})
            except BaseException as e:  # handed to the caller's thread
                outcome["error"] = e

        started = time.monotonic()
        thread = threading.Thread(target=run, name="localai-request", daemon=True)
        thread.start()
        while thread.is_alive():
            thread.join(POLL_SECONDS)
            if thread.is_alive() and cancelled():
                try:
                    self.stop(body["model"])
                except LocalAIError:
                    pass                      # not loaded yet, or already gone
                raise Cancelled("cancelled")
            on_wait(time.monotonic() - started)
        if "error" in outcome:
            raise outcome["error"]
        try:
            return base64.b64decode(outcome["result"]["data"][0]["b64_json"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LocalAIError("LocalAI's result carries no file") from e
