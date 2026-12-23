"""Idempotent background requests: computation outlives HTTP connections safely."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import update_wrapper
import threading
import time
import json
import os
import statistics
import math
from pathlib import Path
from contextlib import contextmanager
from typing import Any

from flask import Flask, Response, g, has_request_context, jsonify, request

from .config import save_dir

_View = Callable[..., Any]


def report_operation(message: str, **estimate: Any) -> None:
    """Update the current background job's human-readable stage, if present."""
    if has_request_context():
        callback = getattr(g, "operation_progress", None)
        if callback is not None:
            callback(message, **estimate)


class TimingHistory:
    """Bounded per-operation timings; failed runs never train the estimate."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        if self.path:
            try:
                rows = json.loads(self.path.read_text()).get("samples", [])
                self.samples = [
                    s
                    for s in rows
                    if isinstance(s, dict)
                    and isinstance(s.get("kind"), str)
                    and isinstance(s.get("work"), (float, int))
                    and isinstance(s.get("seconds"), (float, int))
                    and math.isfinite(s["work"])
                    and math.isfinite(s["seconds"])
                    and s["work"] > 0
                    and s["seconds"] > 0
                ][-200:]
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    def estimate(self, kind: str, work: float, fallback: float) -> tuple[float, str]:
        # Index workloads use NumPy arithmetic. Keep estimates and persisted
        # samples as Python scalars so Flask's status JSON stays serializable.
        work, fallback = float(work), float(fallback)
        with self.lock:
            samples = [
                s
                for s in self.samples
                if s.get("kind") == kind
                and s.get("work", 0) > 0
                and s.get("seconds", 0) > 0
            ][-12:]
        if not samples:
            return float(fallback), "initial estimate"
        rate = statistics.median(s["seconds"] / s["work"] for s in samples)
        return float(max(0.1, work * rate)), f"previous runs ({len(samples)} samples)"

    def record(self, kind: str, work: float, seconds: float) -> None:
        work, seconds = float(work), float(seconds)
        if work <= 0 or seconds <= 0:
            return
        with self.lock:
            self.samples.append(dict(kind=kind, work=work, seconds=seconds))
            self.samples = self.samples[-200:]
            # Only into an existing folder: estimates never create the save folder.
            if self.path and self.path.parent.is_dir():
                try:
                    tmp = self.path.with_name(self.path.name + ".tmp")
                    tmp.write_text(json.dumps({"version": 1, "samples": self.samples}))
                    os.replace(tmp, self.path)
                except OSError:
                    pass  # Timing persistence must never break an annotation.


# Learned operation durations (for progress estimates), kept in the save folder.
timing_history = TimingHistory(save_dir() / ".pc_labeling_timings.json")


@contextmanager
def timed_operation(
    kind: str, work: float, fallback_seconds: float, message: str
) -> Iterator[None]:
    duration, source = timing_history.estimate(kind, work, fallback_seconds)
    report_operation(message, estimated_seconds=duration, estimate_source=source)
    started = time.monotonic()
    try:
        yield
    except BaseException:
        raise
    else:
        # Tiny synthetic/test objects are not representative city tile timings.
        if work >= 1_000_000:
            timing_history.record(kind, work, time.monotonic() - started)


def stage_estimate(task: dict[str, Any], now: float) -> dict[str, Any]:
    """Return a marked estimate; never claim completion from elapsed time alone."""
    duration = task.get("estimated_seconds")
    if not duration or task.get("status") == "done":
        return {}
    duration = float(duration)
    elapsed = float(max(0.0, now - task["stage_started"]))
    overrun = bool(elapsed >= duration)
    return dict(
        estimated_progress=min(0.95, elapsed / duration),
        estimated_remaining_seconds=None if overrun else round(duration - elapsed, 1),
        estimate_overrun=overrun,
    )


# How long an edit waits for a running read (e.g. a 2 s colour refresh of a
# very large tile) before answering "busy".
WRITE_WAIT_SECONDS = 20


def install_operations(
    app: Flask, sessions: Callable[[], Any]
) -> Callable[[_View], _View]:
    tasks: dict[str, dict[str, Any]] = {}
    active: dict[str, str] = {}
    waiting_writers: dict[
        str, int
    ] = {}  # session id -> edits waiting for the tile lock
    guard = threading.Lock()

    def busy(message: str) -> Response:
        response = jsonify(error=message, code="tile_busy", retry_after=1)
        response.status_code = 409
        response.headers["Retry-After"] = "1"
        return response

    def background(func: _View) -> _View:
        def start(session_id: str, *args: Any, **kwargs: Any) -> Any:
            body = request.get_json(silent=True) or {}
            token = body.get("operation_id")
            if not token:
                with sessions().get(session_id)._lasso_lock:
                    return func(session_id, *args, **kwargs)
            if not isinstance(token, str) or len(token) > 128:
                return jsonify(error="Invalid operation ID"), 400
            signature = (session_id, request.path, body)
            with guard:
                if token in tasks:
                    task = tasks[token]
                    if task["signature"] != signature:
                        return jsonify(
                            error="Operation ID reused for a different request"
                        ), 409
                    return jsonify(operation_id=token), 202
                if session_id in active:
                    return busy("An operation is still running for this tile")
                session = sessions().get(session_id)
                # Bound completed response storage; never evict running tasks.
                for old in list(tasks):
                    if len(tasks) < 128:
                        break
                    if tasks[old]["status"] != "running":
                        del tasks[old]
                tasks[token] = {
                    "signature": signature,
                    "status": "running",
                    "started": time.monotonic(),
                }
                active[session_id] = token
            path = request.path

            def run() -> None:
                try:
                    with app.test_request_context(path, method="POST", json=body):

                        def report(message: str, **estimate: Any) -> None:
                            with guard:
                                task = tasks[token]
                                for name in ("estimated_seconds", "estimate_source"):
                                    task.pop(name, None)
                                if "estimated_seconds" in estimate:
                                    estimate["estimated_seconds"] = float(
                                        estimate["estimated_seconds"]
                                    )
                                task.update(
                                    message=message,
                                    stage_started=time.monotonic(),
                                    **estimate,
                                )

                        g.operation_progress = report
                        with session._lasso_lock:
                            response = app.make_response(
                                func(session_id, *args, **kwargs)
                            )
                            result = response.get_json()
                            code = response.status_code
                except Exception:
                    app.logger.exception("Background operation failed: %s", path)
                    result, code = (
                        {
                            "error": "Operation failed; selection was not accepted. See server logs."
                        },
                        500,
                    )
                with guard:
                    tasks[token].update(status="done", result=result, http_status=code)
                    active.pop(session_id, None)

            threading.Thread(target=run, daemon=True).start()
            return jsonify(operation_id=token), 202

        update_wrapper(start, func)
        return start

    def operation_status(operation_id: str) -> Any:
        with guard:
            task = tasks.get(operation_id)
            if task is None:
                return jsonify(
                    error="Operation not found; server may have restarted"
                ), 404
            payload = {
                k: v
                for k, v in task.items()
                if k not in {"signature", "started", "stage_started"}
            }
            now = time.monotonic()
            payload["elapsed_seconds"] = round(now - float(task["started"]), 1)
            payload.update(stage_estimate(task, now))
        return jsonify(payload)

    app.add_url_rule(
        "/api/operations/<operation_id>", view_func=operation_status, methods=["GET"]
    )

    # Cover synchronous mutations too: they must not run against a half-written
    # selection. RLock permits existing nested endpoint locks in the worker.
    def serialize_session() -> Response | None:
        sid = (request.view_args or {}).get("session_id")
        if not sid:
            return None
        body = request.get_json(silent=True) or {} if request.is_json else {}
        with guard:
            running = active.get(sid)
            if running and body.get("operation_id") != running:
                return busy("This tile is still processing an operation")
        session = sessions().get(sid)
        lock = session._lasso_lock
        if request.method in {"GET", "HEAD"}:
            # Reads (colour refreshes, boxes) step aside while an edit is waiting,
            # so a stream of refreshes on a large tile cannot starve the edit.
            with guard:
                writer_waiting = waiting_writers.get(sid, 0) > 0
            if writer_waiting or not lock.acquire(timeout=1):
                return busy("This tile is busy; wait for the current operation")
        elif running and body.get("operation_id") == running:
            # The same operation's retried start must remain immediately available.
            if not lock.acquire(timeout=0):
                return None
        else:
            # Edits wait for the current read to finish instead of failing at once;
            # the busy answer is only for genuinely long work.
            with guard:
                waiting_writers[sid] = waiting_writers.get(sid, 0) + 1
            try:
                acquired = lock.acquire(timeout=WRITE_WAIT_SECONDS)
            finally:
                with guard:
                    waiting_writers[sid] -= 1
                    if not waiting_writers[sid]:
                        del waiting_writers[sid]
            if not acquired:
                return busy("This tile is busy; wait for the current operation")
        g.operation_lock = lock
        return None

    def release_session_lock(error: BaseException | None = None) -> None:
        lock = g.pop("operation_lock", None)
        if lock is not None:
            lock.release()

    app.before_request(serialize_session)
    app.teardown_request(release_session_lock)

    return background
