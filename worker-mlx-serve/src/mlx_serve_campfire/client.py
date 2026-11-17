"""The slice of MLX-Serve's HTTP API this worker uses.

Media endpoints are called with ``"stream": true``: the reply is SSE, one JSON
object per ``data:`` line (``progress`` events, then ``complete`` or
``error``). Closing the connection cancels the job on the server, which is
how a Campfire cancel reaches it.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional

import httpx

DEFAULT_URL = "http://127.0.0.1:11234"


class MlxServeError(RuntimeError):
    pass


class Cancelled(MlxServeError):
    pass


def _error_message(status: int, body: bytes) -> str:
    try:
        message = json.loads(body)["error"]["message"]
    except Exception:
        message = body.decode("utf-8", "replace").strip()[:2000]
    return f"MLX-Serve answered {status}: {message}"


class MlxServe:
    def __init__(self, base_url: str = DEFAULT_URL, api_key: Optional[str] = None,
                 stall_timeout: float = 1800.0, transport: Optional[httpx.BaseTransport] = None):
        self.base_url = base_url.rstrip("/")
        # read: the longest silence between two events. A model load sends none.
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(connect=10.0, read=stall_timeout, write=600.0, pool=10.0),
            transport=transport,
        )

    def _json(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TransportError as e:
            raise MlxServeError(
                f"MLX-Serve is not reachable at {self.base_url} ({e}); start it or set MLX_SERVE_URL") from e
        if response.status_code >= 400:
            raise MlxServeError(_error_message(response.status_code, response.content))
        return response.json()

    def models(self) -> list[dict[str, Any]]:
        return self._json("GET", "/v1/models").get("data") or []

    def load(self, model: str) -> None:
        self._json("POST", "/v1/load-model", json={"model": model}, timeout=None)

    def generate(
        self,
        path: str,
        body: dict[str, Any],
        on_progress: Callable[[str, int, int], None] = lambda stage, step, total: None,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> dict[str, Any]:
        """POST a streamed media job and return its ``complete`` event."""
        try:
            with self._http.stream("POST", path, json={**body, "stream": True}) as response:
                if response.status_code >= 400:
                    raise MlxServeError(_error_message(response.status_code, response.read()))
                # A video's complete event is one line of hundreds of MB: scan
                # only the bytes not searched yet.
                buf = bytearray()
                scanned = 0
                for chunk in response.iter_bytes():
                    if cancelled():
                        raise Cancelled("cancelled")
                    buf += chunk
                    while (end := buf.find(b"\n\n", scanned)) >= 0:
                        block = bytes(buf[:end])
                        del buf[:end + 2]
                        scanned = 0
                        event = self._event(block)
                        if event is None:
                            continue
                        kind = event.get("type")
                        if kind == "progress":
                            on_progress(str(event.get("stage") or ""), int(event.get("step") or 0),
                                        int(event.get("total") or 0))
                        elif kind == "error":
                            raise MlxServeError(f"MLX-Serve: {event.get('message')}")
                        elif kind == "complete":
                            return event
                    scanned = max(0, len(buf) - 1)
        except httpx.ReadTimeout as e:
            raise MlxServeError("MLX-Serve sent nothing for too long (MLX_SERVE_STALL_TIMEOUT)") from e
        except httpx.TransportError as e:
            raise MlxServeError(f"lost the connection to MLX-Serve at {self.base_url}: {e}") from e
        raise MlxServeError("MLX-Serve closed the stream without a result")

    @staticmethod
    def _event(block: bytes) -> Optional[dict[str, Any]]:
        data = b"".join(line[5:].strip() for line in block.splitlines() if line.startswith(b"data:"))
        if not data or data == b"[DONE]":
            return None
        try:
            event = json.loads(data)
        except ValueError as e:
            raise MlxServeError(f"MLX-Serve sent an event that is not JSON: {data[:200]!r}") from e
        return event if isinstance(event, dict) else None
