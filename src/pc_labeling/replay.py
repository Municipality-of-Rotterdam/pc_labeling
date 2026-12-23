"""Edits sent again with the same X-Request-Id are applied once.

Over the VS Code tunnel a request or its reply is sometimes lost. The browser
then sends the edit again after a few seconds with the same request ID:

* already finished -> the stored reply is sent again (the edit is not repeated);
* still running    -> 409 ``request_running``; the browser asks again shortly;
* never arrived    -> it runs now.

The hooks run before the per-tile lock, so a resent request never waits behind
its own first copy. Replies that applied nothing (``tile_busy``) are not stored:
sending those again must run them.
"""

from __future__ import annotations

import threading
import time
from typing import TypedDict

from flask import Flask, Response, g, jsonify, request

KEEP_SECONDS = 600
MAX_ENTRIES = 512
MAX_BODY_BYTES = 8 * 1024 * 1024
_HEADERS_KEPT = ("Content-Type", "Content-Encoding", "Content-Disposition")


_Reply = tuple[bytes, int, list[tuple[str, str]]]


class _Entry(TypedDict):
    done: bool
    at: float
    reply: _Reply | None


def install_replay(app: Flask) -> dict[str, _Entry]:
    entries: dict[str, _Entry] = {}
    lock = threading.Lock()

    def prune(now: float) -> None:
        for key in [
            k for k, e in entries.items() if e["done"] and now - e["at"] > KEEP_SECONDS
        ]:
            del entries[key]
        while len(entries) > MAX_ENTRIES:
            oldest = next((k for k, e in entries.items() if e["done"]), None)
            if oldest is None:
                break
            del entries[oldest]

    def start() -> Response | None:
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return None
        rid = request.headers.get("X-Request-Id", "")
        if not rid or len(rid) > 128:
            return None
        now = time.monotonic()
        with lock:
            prune(now)
            entry = entries.get(rid)
            if entry is None:
                entries[rid] = {"done": False, "at": now, "reply": None}
                g.replay_id = rid
                return None
            if not entry["done"]:
                response = jsonify(
                    error="This edit is still being applied",
                    code="request_running",
                    retry_after=1,
                )
                response.status_code = 409
                response.headers["Retry-After"] = "1"
                return response
            reply = entry["reply"]
        assert reply is not None  # done entries always keep a reply
        body, status, headers = reply
        response = app.response_class(body, status=status)
        for name, value in headers:
            response.headers[name] = value
        response.headers["X-Replayed"] = "1"
        return response

    def finish(response: Response) -> Response:
        rid = g.pop("replay_id", None)
        if rid is None:
            return response
        keep = not response.direct_passthrough and not response.is_streamed
        if keep and response.status_code == 409:
            payload = response.get_json(silent=True) or {}
            keep = payload.get("code") != "tile_busy"  # nothing was applied
        body = response.get_data() if keep else b""
        with lock:
            if keep and len(body) <= MAX_BODY_BYTES:
                headers = [
                    (h, response.headers[h])
                    for h in _HEADERS_KEPT
                    if h in response.headers
                ]
                entries[rid] = {
                    "done": True,
                    "at": time.monotonic(),
                    "reply": (body, response.status_code, headers),
                }
            else:
                entries.pop(rid, None)  # a resend runs it again
        return response

    def cleanup(error: BaseException | None = None) -> None:
        rid = g.pop("replay_id", None)  # finish() did not run
        if rid is not None:
            with lock:
                entries.pop(rid, None)

    # First before the per-tile lock; last after every other after_request hook.
    app.before_request_funcs.setdefault(None, []).insert(0, start)
    app.after_request_funcs.setdefault(None, []).insert(0, finish)
    app.teardown_request_funcs.setdefault(None, []).append(cleanup)
    return entries
