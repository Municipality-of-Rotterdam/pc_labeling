import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Label:  # type: ignore[misc]  # NumPy array fields are Any to mypy
    class_name: str
    point_mask: np.ndarray  # (N,) bool — which points belong to this instance
    color: list[Any]  # [R, G, B] 0-255


@dataclass
class Session:  # type: ignore[misc]  # NumPy array fields are Any to mypy
    xyz: np.ndarray  # (N, 3) float64
    colors: Optional[np.ndarray]  # (N, 3) uint8 or None
    intensity: Optional[np.ndarray]  # (N,)  float32 or None
    raw: Any  # original reader object (laspy LasData or similar)
    filename: str

    # Accepted labels: instance_id -> Label
    labels: Dict[int, Label] = field(default_factory=dict)
    _next_id: int = field(default=1)

    # The open selection (not yet accepted)
    pending_point_mask: Optional[np.ndarray] = None  # (N,) bool

    # Instance id whose point_mask currently seeds pending_point_mask during an
    # edit (set by load_label / preview-stage), or None for a brand-new selection.
    # refine_selection reseeds from this label when the client is editing a
    # DIFFERENT instance than the one the pending mask belongs to — guarding a race
    # where two /api/load_label calls resolve out of order over a laggy tunnel and
    # would otherwise make the refine (and its cyan highlight) act on the wrong object.
    _pending_owner: Optional[int] = field(default=None, repr=False, compare=False)

    # Ground filtering
    ground_mask: Optional[np.ndarray] = field(default=None)  # (N,) bool — True = ground

    # Dropped points (-1 in the object field): excluded from viewer, labels, and exports.
    # When exported back to the source dimension these points keep the -1 value.
    drop_mask: Optional[np.ndarray] = field(default=None)  # (N,) bool — True = dropped

    # Cloud centroid in world coordinates (set by /api/points so that
    # /api/load_label can return viewer-space coordinates for camera fitting).
    xyz_centroid: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    # Full path of the source file.
    source_path: Optional[str] = field(default=None)
    # Save folder chosen in the UI when the tile was opened (autosaves go here).
    save_dir: Optional[str] = field(default=None)

    # Name of the LAS dimension the labels were imported from (e.g. "InstanceId"),
    # or None.  When set, the LAS export can write corrected instance IDs back
    # into this dimension while preserving every other field of the original file.
    source_dimension: Optional[str] = field(default=None)

    # Cached deterministic viewer subsample (full-cloud indices). Set to None to
    # invalidate — must be cleared whenever ground_mask changes. Avoids recomputing
    # the expensive random choice over millions of points on every request.
    _subsample_cache: Optional[np.ndarray] = field(
        default=None, repr=False, compare=False
    )
    # (field, display-subsample array, values): read-only comparison field for the view
    # /api/dimensions result (the file's fields do not change while it is open)
    _dimension_cache: Optional[list[Any]] = field(
        default=None, repr=False, compare=False
    )
    # True after a label edit that has not been saved; memory eviction spares such
    # sessions until no saved/unedited session is left to unload.
    unsaved: bool = field(default=False, repr=False, compare=False)
    _compare_cache: Optional[tuple[Any, ...]] = field(
        default=None, repr=False, compare=False
    )
    # Colour arrays recently sent to the browser, by token, so /api/colors can
    # answer with only the points that changed (see server._colors_reply).
    _sent_colors: dict[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )

    # Spatial grid for 3D lasso pre-filtering.  Dict: {"origin": np.ndarray(3,),
    # "cell_size": float, "shape": np.ndarray(3,), "cells": list[np.ndarray]}.
    # Each cells entry is a uint32 array of point indices in that cell.
    # Built lazily on first lasso call, None = not yet built.
    _lasso_grid: Optional[dict[str, Any]] = field(
        default=None, repr=False, compare=False
    )

    # Lasso requests may be retried by the browser while the original request is
    # still running.  Serialize them per session and retain the last completed
    # response so a duplicate request is truly idempotent.
    _lasso_lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False
    )
    _lasso_seq: int = field(default=-1, repr=False, compare=False)
    _lasso_response: Optional[dict[str, Any]] = field(
        default=None, repr=False, compare=False
    )

    # Refined edit masks keyed by instance id. The legacy pending_point_mask is a
    # single viewer/prediction slot and can be replaced by a delayed load of another
    # object over the tunnel. Keeping committed edit candidates per instance ensures
    # Accept #4 can never consume the pending mask loaded for #5.
    _pending_edits: Dict[int, np.ndarray] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Step-by-step history of the uncommitted selection: one entry per lasso,
    # ground/outlier filter or new selection, holding the state BEFORE that step
    # as (owner instance id or None, packed mask or None). Ctrl+Z pops one entry
    # while a selection or edit is open; it is cleared when the selection is
    # accepted, discarded or replaced.
    _pending_history: list[tuple[int | None, Any]] = field(
        default_factory=list, repr=False, compare=False
    )
    # Objects the user labeled or edited in this session (vs. imported ones).
    # In RGB colour mode these are painted solid; imported, not-yet-validated
    # objects are tinted so their real colours stay visible for review.
    touched: set[Any] = field(default_factory=set, repr=False, compare=False)

    @property
    def n_points(self) -> int:
        return len(self.xyz)

    def remove_label(self, instance_id: int) -> None:
        self.labels.pop(instance_id, None)

    def label_summary(self) -> list[Any]:
        out = []
        for inst_id, lbl in self.labels.items():
            out.append(
                {
                    "instance_id": inst_id,
                    "class": lbl.class_name,
                    "n_points": int(lbl.point_mask.sum()),
                    "color": lbl.color,
                }
            )
        return out


# -----------------------------------------------------------------------
# Distinct colours for up to 20 instances (can cycle after that)
_PALETTE = [
    [255, 99, 71],
    [65, 105, 225],
    [50, 205, 50],
    [255, 165, 0],
    [138, 43, 226],
    [0, 206, 209],
    [255, 20, 147],
    [100, 149, 237],
    [0, 128, 0],
    [255, 215, 0],
    [70, 130, 180],
    [220, 20, 60],
    [0, 191, 255],
    [154, 205, 50],
    [255, 69, 0],
    [123, 104, 238],
    [0, 250, 154],
    [255, 140, 0],
    [30, 144, 255],
    [255, 0, 128],
]


class SessionManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()
        self._color_counter: Dict[str, int] = {}  # per session
        self._last_access: Dict[str, float] = {}
        self._max_sessions = 12
        self._ttl_seconds = 2 * 60 * 60

    def _prune_locked(self) -> None:
        """Bound memory retained by abandoned browser/preload sessions."""
        now = time.monotonic()
        expired = [
            sid
            for sid, touched in self._last_access.items()
            if now - touched > self._ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._color_counter.pop(sid, None)
            self._last_access.pop(sid, None)
        while len(self._sessions) >= self._max_sessions and self._last_access:
            oldest = min(self._last_access, key=lambda sid: self._last_access[sid])
            self._sessions.pop(oldest, None)
            self._color_counter.pop(oldest, None)
            self._last_access.pop(oldest, None)

    def create(self, session_id: str, data: dict[str, Any], filename: str) -> Session:
        # Enforce full-resolution working arrays, even for non-file callers.
        n = len(data["xyz"])
        raw = data.get("raw")
        source_count = (
            len(raw.points) if raw is not None and hasattr(raw, "points") else n
        )
        if (
            data.get("orig_indices") is not None
            or data.get("n_total", n) not in (None, n)
            or source_count != n
        ):
            raise ValueError(
                "Editing requires all source points; working-cloud downsampling is not supported"
            )
        s = Session(
            xyz=data["xyz"],
            colors=data.get("colors"),
            intensity=data.get("intensity"),
            raw=data.get("raw"),
            filename=filename,
        )
        with self._lock:
            self._prune_locked()
            self._sessions[session_id] = s
            self._color_counter[session_id] = 0
            self._last_access[session_id] = time.monotonic()
        return s

    def fits(self, incoming_points: int, budget_points: int) -> bool:
        """Would *incoming_points* fit in the budget without unloading anything?"""
        if budget_points <= 0:
            return True
        with self._lock:
            held = sum(int(s.n_points) for s in self._sessions.values())
        return held + incoming_points <= budget_points

    def make_room(self, incoming_points: int, budget_points: int) -> list[Any]:
        """Unload least-recently-used sessions until *incoming_points* fit in
        *budget_points* (points held in memory). Sessions without unsaved edits go
        first; a session with unsaved edits is only unloaded when nothing else is
        left, since running out of memory would kill every session at once.
        Returns the unloaded session IDs. ``budget_points <= 0`` disables this."""
        if budget_points <= 0:
            return []
        evicted = []
        with self._lock:

            def held(sid: str) -> int:
                s = self._sessions[sid]
                return int(s.n_points)  # full resolution: every source point is held

            total = sum(held(sid) for sid in self._sessions)
            order = sorted(
                self._sessions,
                key=lambda sid: (
                    self._sessions[sid].unsaved,
                    self._last_access.get(sid, 0.0),
                ),
            )
            for sid in order:
                if total + incoming_points <= budget_points:
                    break
                total -= held(sid)
                self._sessions.pop(sid, None)
                self._color_counter.pop(sid, None)
                self._last_access.pop(sid, None)
                evicted.append(sid)
        return evicted

    def get(self, session_id: str) -> Session:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is not None:
                self._last_access[session_id] = time.monotonic()
        if s is None:
            raise KeyError(f"Unknown session: {session_id}")
        return s

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._color_counter.pop(session_id, None)
            self._last_access.pop(session_id, None)

    def next_color(self, session_id: str) -> list[Any]:
        with self._lock:
            idx = self._color_counter.get(session_id, 0)
            self._color_counter[session_id] = idx + 1
        return _PALETTE[idx % len(_PALETTE)]
