"""Flask REST API for the point cloud labeling tool."""

from typing import Any
import base64
import gzip
import io as _io
import itertools
import os
import re
import threading as _threading
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from .classes import (
    ClassRegistry,
    get_registry,
    normalize_class_name,
    object_color,
    semantic_color,
)
from .export import build_dim_values, export_modified_las
from .config import (
    CLOUD_SUFFIXES,
    DEFAULT_SUFFIX,
    data_dir,
    save_dir,
    save_suffix,
    saved_stem,
)
from .io_utils import load_point_cloud
from .operations import install_operations, report_operation, timed_operation
from .replay import install_replay
from .reference_points import (
    load_table as _reference_table,
    markers_for as _reference_markers,
    reference_name,
)
from .session import SessionManager

DEFAULT_EDIT_REGION_MARGIN = float(os.environ.get("PC_EDIT_REGION_MARGIN", "0.2"))
if (
    not np.isfinite(DEFAULT_EDIT_REGION_MARGIN)
    or not 0 <= DEFAULT_EDIT_REGION_MARGIN <= 100
):
    raise ValueError("PC_EDIT_REGION_MARGIN must be between 0 and 100 metres")

STATIC_DIR = Path(__file__).parent / "static"

# What a route returns: a response, or a response with its status code.
RouteResponse = Response | tuple[Response, int]

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # no browser caching for static files
CORS(app)

sessions = SessionManager()
background_operation = install_operations(app, lambda: sessions)
install_replay(app)  # edits resent with the same X-Request-Id apply once


def _env_flag(name: str, default: bool) -> bool:
    """Read a boolean env var; treats 0/false/no/off/empty as False."""
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


# Task registry for async file-open (avoids proxy timeouts on cold network mounts)
_open_tasks: dict[str, Any] = {}
_open_tasks_lock = _threading.Lock()

# Per-session undo / redo stacks. Each entry describes how to transform the label
# set: {"restore": {inst_id: {class, color, packed}}, "delete": [inst_id, ...]}
# - restore: set these instances to the captured state.
# - delete:  remove these instances.
# Applying an entry returns its INVERSE, which is pushed onto the opposite stack —
# so undo/redo are symmetric. Masks are np.packbits-compressed (1 bit/point).
_MAX_UNDO = 20
_undo_stacks: dict[str, Any] = {}
_redo_stacks: dict[str, Any] = {}


def _cap_label(label: Any) -> dict[str, Any]:
    """Capture a label's current state, mask packed to 1 bit/point."""
    return {
        "class": label.class_name,
        "color": list(label.color),
        "packed": np.packbits(label.point_mask),
    }


def _undrop_mask(session: Any, mask: Any) -> np.ndarray:
    """Remove `mask`'s points from the drop set — accepting a selection annotates
    those points, so they are no longer dropped.  Returns the indices that were
    dropped before (for undo)."""
    if session.drop_mask is None:
        return np.empty(0, dtype=np.int64)
    was = np.where(session.drop_mask & mask)[0]
    if len(was):
        session.drop_mask &= ~mask
    return was


def _push_undo(
    session_id: str,
    restore: dict[int, dict[str, Any]] | None = None,
    delete: list[Any] | None = None,
    redrop: np.ndarray | None = None,
) -> None:
    """Record the inverse of a fresh committed mutation; invalidates redo.

    `redrop` lists points the mutation un-dropped — applying the entry (undo)
    re-drops them."""
    st = _undo_stacks.setdefault(session_id, [])
    st.append(
        {
            "restore": restore or {},
            "delete": list(delete or []),
            "redrop": np.asarray(redrop if redrop is not None else [], dtype=np.int64),
            "undrop": np.empty(0, dtype=np.int64),
        }
    )
    if len(st) > _MAX_UNDO:
        st.pop(0)
    _redo_stacks.pop(session_id, None)  # a new action invalidates the redo chain


_MAX_PENDING_UNDO = 30


def _snapshot_pending(session: Any) -> None:
    """Remember the uncommitted selection before one more step changes it
    (see Session._pending_history)."""
    mask = session.pending_point_mask
    hist = session._pending_history
    hist.append((session._pending_owner, None if mask is None else np.packbits(mask)))
    if len(hist) > _MAX_PENDING_UNDO:
        hist.pop(0)


def _apply_history_entry(session: Any, entry: Any) -> dict[str, Any]:
    """Apply an undo/redo entry to the session; return its inverse entry."""
    from .session import Label as _Label

    n = session.n_points
    inv_restore, inv_delete = {}, []
    redrop = np.asarray(entry.get("redrop", []), dtype=np.int64)
    undrop = np.asarray(entry.get("undrop", []), dtype=np.int64)
    # Capture the inverse from the CURRENT state, before mutating.
    for inst_id in list(entry["restore"]) + list(entry["delete"]):
        cur = session.labels.get(inst_id)
        if cur is not None:
            inv_restore[inst_id] = _cap_label(cur)
        elif inst_id in entry["restore"]:
            inv_delete.append(inst_id)  # entry re-adds it ⇒ inverse removes it
    # Apply.
    for inst_id, cap in entry["restore"].items():
        mask = np.unpackbits(cap["packed"], count=n).astype(bool)
        session.labels[inst_id] = _Label(
            class_name=cap["class"], point_mask=mask, color=list(cap["color"])
        )
        session._next_id = max(session._next_id, inst_id + 1)
    for inst_id in entry["delete"]:
        session.labels.pop(inst_id, None)
    # Re-drop / un-drop the points this entry's original mutation un-dropped.
    # The inverse entry carries the same lists with the direction swapped.
    if len(redrop) or len(undrop):
        if session.drop_mask is None:
            session.drop_mask = np.zeros(n, dtype=bool)
        if len(redrop):
            session.drop_mask[redrop] = True
        if len(undrop):
            session.drop_mask[undrop] = False
    session.pending_point_mask = None
    session._pending_owner = None
    session._pending_edits.clear()
    session._pending_history.clear()
    return {
        "restore": inv_restore,
        "delete": inv_delete,
        "redrop": undrop,
        "undrop": redrop,
    }


def _ts() -> str:
    """Current time as HH:MM:SS.mmm for log lines."""
    t = time.time()
    ms = int((t % 1) * 1000)
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{ms:03d}"


@app.errorhandler(KeyError)
def handle_key_error(e: KeyError) -> RouteResponse:
    return jsonify({"error": str(e)}), 404


# -----------------------------------------------------------------------
# Health
# -----------------------------------------------------------------------


@app.get("/health")
def health() -> RouteResponse:
    return jsonify({"status": "UP"})


@app.get("/api/config")
def get_config() -> RouteResponse:
    """Settings the frontend reads on start."""
    return jsonify(
        {
            "ground_filter_enabled": True,
            "edit_region_margin": DEFAULT_EDIT_REGION_MARGIN,
            "reference_points": reference_name(),
        }
    )


_BUILD_TS = str(int(time.time()))  # changes on every server restart


@app.get("/")
def index() -> RouteResponse:
    html = (STATIC_DIR / "index.html").read_text()
    # Inject build timestamp into static asset URLs so the browser fetches
    # fresh copies after every Docker restart (bypasses ETag 304 caching).
    html = html.replace(
        'href="/static/style.css"', f'href="/static/style.css?v={_BUILD_TS}"'
    )
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={_BUILD_TS}"')
    from flask import Response

    return Response(html, mimetype="text/html", headers={"Cache-Control": "no-store"})


# -----------------------------------------------------------------------
# Open from server-side path (no size limit — preferred for large clouds)
# -----------------------------------------------------------------------


@app.post("/api/open")
def open_file() -> RouteResponse:
    """Start an async file load and return a task ID immediately.

    Network-mounted filesystems (blobfuse, NFS) can take 30–120 s on first
    access (cold cache). Responding before that keeps reverse-proxy connections
    alive and lets the client show a meaningful progress message.
    """
    # Completed async-open records are useful for tunnel retries, but should not
    # grow forever during long review sessions.
    cutoff = time.monotonic() - 600
    with _open_tasks_lock:
        for old_id, old_task in list(_open_tasks.items()):
            if (
                old_task.get("status") != "loading"
                and old_task.get("updated_at", 0) < cutoff
            ):
                _open_tasks.pop(old_id, None)

    body = request.get_json(silent=True) or {}
    preload = bool(body.get("preload"))
    path = body.get("path", "").strip()
    tile_save_dir = (body.get("save_dir") or "").strip() or None
    if not path:
        return jsonify({"error": "path is required"}), 400

    from pathlib import Path as _Path
    import threading as _threading

    p = _Path(path).expanduser()
    if not p.exists():
        print(f"[{_ts()}] OPEN    not found: {p}")
        return jsonify({"error": f"File not found: {p}"}), 404

    resolved = str(p.resolve())
    with _open_tasks_lock:
        # A retried or double-clicked open of a tile that is still loading joins
        # that load instead of reading a second full copy into memory.
        for running_id, running in _open_tasks.items():
            if running.get("status") == "loading" and running.get("path") == resolved:
                print(
                    f"[{_ts()}] OPEN    joined running load  path={path!r}  task={running_id}"
                )
                return jsonify({"task_id": running_id, "status": "loading"})
        task_id = str(uuid.uuid4())[:8]
        _open_tasks[task_id] = {
            "status": "loading",
            "path": resolved,
            "updated_at": time.monotonic(),
        }
    print(f"[{_ts()}] OPEN    path={path!r}  task={task_id}")

    def _load() -> None:
        t0 = time.time()

        def report(
            stage: str, fraction: float, completed: Any = None, total: Any = None
        ) -> None:
            with _open_tasks_lock:
                task = _open_tasks[task_id]
                task.update(
                    stage=stage,
                    progress=float(fraction),
                    progress_estimated=True,
                    elapsed_seconds=round(time.time() - t0, 1),
                    updated_at=time.monotonic(),
                )
                if completed is not None:
                    task.update(points_read=int(completed), points_total=int(total))

        try:
            incoming = _expected_points(p)
            if preload and not sessions.fits(incoming, _SESSION_POINT_BUDGET):
                # A background preload must never unload the tile being edited.
                raise RuntimeError(
                    "Preload skipped: the open tiles already use the memory budget"
                )
            evicted = sessions.make_room(incoming, _SESSION_POINT_BUDGET)
            if evicted:
                import gc

                gc.collect()
                print(
                    f"[{_ts()}] OPEN    unloaded {len(evicted)} older tile(s) to stay within "
                    f"{_SESSION_POINT_BUDGET:,} points: {', '.join(evicted)}"
                )
            with open(p, "rb") as f:
                data = load_point_cloud(f, p.name, progress=report)
            report("Creating session", 0.98)
            session_id = str(uuid.uuid4())[:8]
            session = sessions.create(session_id, data, p.name)
            session.source_path = str(p)
            session.save_dir = tile_save_dir
            xyz = session.xyz
            print(
                f"[{_ts()}] OPEN    done  task={task_id}  n_points={session.n_points:,}  ({time.time()-t0:.2f}s)"
            )
            report("Calculating bounds", 0.99)
            result = {
                "status": "done",
                "progress": 1.0,
                "progress_estimated": False,
                "stage": "File ready",
                "elapsed_seconds": round(time.time() - t0, 1),
                "session_id": session_id,
                "filename": p.name,
                "n_points": session.n_points,
                "n_points_total": session.n_points,
                "downsampled": False,
                "bounds": {
                    "x": [float(xyz[:, 0].min()), float(xyz[:, 0].max())],
                    "y": [float(xyz[:, 1].min()), float(xyz[:, 1].max())],
                    "z": [float(xyz[:, 2].min()), float(xyz[:, 2].max())],
                },
                "has_colors": session.colors is not None,
                "has_intensity": session.intensity is not None,
            }
        except Exception as exc:
            print(f"[{_ts()}] OPEN    error task={task_id}: {exc}")
            result = {"status": "error", "error": str(exc)}
        with _open_tasks_lock:
            result["updated_at"] = time.monotonic()
            _open_tasks[task_id] = result

    _threading.Thread(target=_load, daemon=True).start()
    return jsonify({"task_id": task_id, "status": "loading"})


@app.get("/api/open/status/<task_id>")
def open_status(task_id: str) -> RouteResponse:
    """Poll for async open completion."""
    with _open_tasks_lock:
        task = _open_tasks.get(task_id)
    if task is None:
        return jsonify({"error": "Unknown task"}), 404
    return jsonify(task)


@app.delete("/api/session/<session_id>")
def close_session(session_id: str) -> RouteResponse:
    """Forget a session (Stop file / Exit) so its point cloud is freed now
    instead of after the idle timeout. Unknown IDs are fine (already gone)."""
    sessions.delete(session_id)
    print(f"[{_ts()}] CLOSE   session={session_id}")
    return jsonify({"closed": session_id})


@app.get("/api/browse")
def browse() -> RouteResponse:
    """List a folder for the file browser: sub-folders, point clouds and tile lists.

    ?path= defaults to the data folder. Paths outside the data folder are
    refused, so the browser never shows the rest of the server's disk."""
    root = data_dir().resolve()
    raw = (request.args.get("path") or "").strip()
    folder = Path(raw).expanduser().resolve() if raw else root
    if folder != root and root not in folder.parents:
        return jsonify({"error": f"Only folders inside {root} can be browsed"}), 403
    if not folder.is_dir():
        return jsonify({"error": f"Folder not found: {folder}"}), 404
    out = save_dir().resolve()
    dirs, files = [], []
    try:
        entries = sorted(folder.iterdir(), key=_natural_key)
    except OSError as exc:
        return jsonify({"error": f"Cannot read folder: {exc}"}), 400
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            if entry.resolve() != out:  # results folder: not a source of tiles
                dirs.append(entry.name)
        elif entry.suffix.lower() in CLOUD_SUFFIXES or entry.suffix.lower() == ".txt":
            try:
                size = entry.stat().st_size
            except OSError:
                size = None
            files.append(
                {
                    "name": entry.name,
                    "kind": "list" if entry.suffix.lower() == ".txt" else "cloud",
                    "size": size,
                }
            )
    return jsonify(
        {
            "path": str(folder),
            "parent": str(folder.parent) if folder != root else None,
            "root": str(root),
            "dirs": dirs,
            "files": files,
        }
    )


def _natural_key(candidate: Path) -> Any:
    """Sort tile2 before tile10, case-insensitive."""
    import re as _re

    return [
        int(part) if part.isdigit() else part.lower()
        for part in _re.split(r"(\d+)", candidate.name)
    ]


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


def _suffix_from(body: Any) -> str:
    """The suffix for saved tiles in a request, else SAVE_SUFFIX."""
    raw = body.get("suffix")
    suffix = save_suffix() if raw is None else str(raw).strip()
    if re.search(r'[\\/:*?"<>|\x00-\x1f]', suffix):
        raise ValueError(f"A file name cannot contain this suffix: {suffix}")
    return suffix


def _saved_copy(tile: Path, out: Path, suffix: str = "") -> Path | None:
    """The labeled copy of ``tile`` in the save folder, if there is one.

    Copies count with the current suffix, without one, and with ``_curated``, so
    changing the suffix halfway loses nothing; the last one saved wins. In the
    tile's own folder, its own name is the original and not a copy."""
    stems = dict.fromkeys(
        saved_stem(tile.stem, s) for s in (suffix, "", DEFAULT_SUFFIX)
    )
    if _same_file(tile.parent, out):
        stems.pop(tile.stem, None)
    found = [
        p for s in stems for e in (".laz", ".las") if (p := out / f"{s}{e}").is_file()
    ]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


@app.post("/api/tiles")
def open_tiles() -> RouteResponse:
    """Turn what the user opened into a list of tiles to step through.

    body: {path, save_dir?, suffix?}. ``path`` is
      - a folder: every point cloud in it;
      - a .txt file: one tile path per line (relative lines are resolved
        against BASE_DIR when set, else the list's folder; # starts a comment);
      - a point cloud: it and the other point clouds in its folder.
    A tile is "done" when <save_dir> holds a saved copy of it (see _saved_copy);
    opening it then resumes from that copy. Returns {files, n, n_done, current_index}.
    """
    body = request.get_json(silent=True) or {}
    raw = (body.get("path") or "").strip()
    if not raw:
        return jsonify({"error": "path is required"}), 400
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = data_dir() / p
    if not p.exists():
        return jsonify({"error": f"Not found: {p}"}), 404
    out = Path((body.get("save_dir") or "").strip() or save_dir()).expanduser()
    try:
        suffix = _suffix_from(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    def in_folder(folder: Path) -> list[Path]:
        return sorted(
            (
                c
                for c in folder.iterdir()
                if c.is_file() and c.suffix.lower() in CLOUD_SUFFIXES
            ),
            key=_natural_key,
        )

    current: Path | None = None
    if p.is_dir():
        paths, kind = in_folder(p), "folder"
    elif p.suffix.lower() == ".txt":
        try:
            lines = p.read_text().splitlines()
        except OSError as exc:
            return jsonify({"error": f"Cannot read list: {exc}"}), 400
        paths, kind = [], "list"
        # Relative lines: against BASE_DIR when set (env), else the list's folder.
        base = Path(os.environ.get("BASE_DIR", "").strip() or p.parent).expanduser()
        for ln in lines:
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                tile = Path(ln).expanduser()
                paths.append(tile if tile.is_absolute() else base / tile)
    elif p.suffix.lower() in CLOUD_SUFFIXES:
        paths, kind, current = in_folder(p.parent), "folder", p
    else:
        return jsonify(
            {
                "error": f"Cannot open {p.name}: pick a folder, a .txt list or a "
                f"point cloud ({', '.join(CLOUD_SUFFIXES)})"
            }
        ), 400
    if not paths:
        return jsonify({"error": f"No point clouds found in {p}"}), 404

    files = []
    for tile in paths:
        name = tile.stem
        saved = _saved_copy(tile, out, suffix)
        done = saved is not None
        files.append(
            {
                "path": str(tile),
                "name": name,
                "exists": tile.exists(),
                "done": done,
                # The saved copy holds earlier edits: open it instead of the source.
                "curated_path": str(saved) if done else None,
            }
        )
    if current is not None:
        index = next((i for i, t in enumerate(paths) if t == current), 0)
    else:
        index = next((i for i, f in enumerate(files) if not f["done"]), 0)
    n_done = sum(1 for f in files if f["done"])
    print(f"[{_ts()}] TILES   {len(files)} tiles ({kind}) from {p}  done={n_done}")
    return jsonify(
        {
            "files": files,
            "n": len(files),
            "n_done": n_done,
            "current_index": index,
            "kind": kind,
        }
    )


# -----------------------------------------------------------------------
# Ground filtering (CSF)
# -----------------------------------------------------------------------


@app.post("/api/filter_ground/<session_id>")
@background_operation
def filter_ground(session_id: str) -> RouteResponse:
    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    cloth_res = float(body.get("cloth_resolution", 0.5))
    threshold = float(body.get("class_threshold", 0.15))
    rigidness = body.get("rigidness", "relief")
    print(
        f"[{_ts()}] CSF     start  session={session_id}  cloth_res={cloth_res}  threshold={threshold}  rigidness={rigidness}"
    )
    t0 = time.time()

    mask = _tile_ground(session, cloth_res, threshold, rigidness).copy()
    session.ground_mask = mask
    session._subsample_cache = None  # ground set changed — recompute subsample

    print(
        f"[{_ts()}] CSF     done   ground={int(mask.sum()):,}  non-ground={int((~mask).sum()):,}  ({time.time()-t0:.2f}s)"
    )
    return jsonify(
        {
            "n_ground": int(mask.sum()),
            "n_non_ground": int((~mask).sum()),
            "n_total": int(session.n_points),
        }
    )


def _tile_ground(
    session: Any, cloth_res: float, threshold: float, rigidness: Any = "relief"
) -> np.ndarray:
    """Whole-tile CSF ground mask, cached on the session per setting.

    Used to remove ground from single objects: CSF needs the whole tile to
    settle properly (on a small area around an object it often finds next to no
    ground). First call per setting ~2–3 s for 10–17 M points, then instant.
    """
    from .ground_filter import csf_ground_filter

    key = (
        round(float(cloth_res), 3),
        round(float(threshold), 3),
        str(rigidness),
        session.n_points,
    )
    cache = getattr(session, "_csf_cache", None)
    if cache is None:
        cache = session._csf_cache = {}
    if key not in cache:
        if len(cache) >= 4:  # keep memory bounded (1 byte/point each)
            cache.pop(next(iter(cache)))
        t0 = time.time()
        # Seed from the local 20.7M-point / 6.14 s CSF measurement; learn the
        # throughput for each resolution/rigidness from completed runs.
        with timed_operation(
            f"ground:{cloth_res:g}:{rigidness}",
            session.n_points,
            max(0.5, session.n_points / 20_738_353 * 6.14),
            "Finding ground (CSF) — estimated time",
        ):
            cache[key] = csf_ground_filter(
                session.xyz, cloth_res, threshold, rigidness=rigidness
            )
        print(
            f"[{_ts()}] CSF     tile ground for objects  threshold={threshold}  ({time.time()-t0:.2f}s)"
        )
    report_operation("Applying cached ground-filter result")
    return cache[key]


@app.post("/api/clear_ground/<session_id>")
def clear_ground(session_id: str) -> RouteResponse:
    """Show the ground again: forget the CSF result."""
    session = sessions.get(session_id)
    session.ground_mask = None
    session._subsample_cache = None
    print(f"[{_ts()}] GROUND  cleared  session={session_id}")
    return jsonify({"ok": True})


# -----------------------------------------------------------------------
# 3D point cloud helpers
# -----------------------------------------------------------------------

# Viewer subsample cap. ~15 bytes/point over /api/points (12 XYZ + 3 RGB), so
# 1 M ≈ 15 MB. Lasso, Accept and export always use every point of the tile; this
# only sets how dense the 3D view is. Raise PC_MAX_3D_PTS for a denser view at
# the cost of bigger downloads over a slow connection; 0 = all points.
_MAX_3D_PTS = int(os.environ.get("PC_MAX_3D_PTS", "5000000") or "5000000")

# Points the open sessions may hold before the least-recently-used ones are
# unloaded (PC_SESSION_POINT_BUDGET; 0 disables). The default assumes ~90 bytes
# per point (coordinates, the original LAS record, label masks) and uses 60 % of the
# container's memory limit, or of the machine's memory when there is no limit.
_BYTES_PER_SESSION_POINT = 90


def _memory_limit_bytes() -> int:
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw.isdigit():
            return int(raw)
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def _session_point_budget() -> int:
    configured = os.environ.get("PC_SESSION_POINT_BUDGET", "").strip()
    if configured:
        return int(configured)
    return int(0.6 * _memory_limit_bytes() / _BYTES_PER_SESSION_POINT)


_SESSION_POINT_BUDGET = _session_point_budget()


def _expected_points(p: Path) -> int:
    """Point count from the LAS header (cheap), or 0 when unknown."""
    if p.suffix.lower() not in {".las", ".laz"}:
        return 0
    try:
        import laspy

        with laspy.open(str(p)) as reader:
            return int(reader.header.point_count)
    except Exception:
        return 0


# Endpoints that change labels: they mark the session as having unsaved edits.
_EDIT_ENDPOINTS = {
    "set_background",
    "accept_semantic_label",
    "drop_points",
    "accept_label",
    "delete_label",
    "undo",
    "redo",
    "remove_outliers",
    "filter_ground_label",
    "filter_ground_accepted",
    "load_labels",
}
# Endpoints after which the session's labels equal a file on disk again.
_CLEAN_ENDPOINTS = {"save_to_disk", "load_dimension"}


@app.after_request
def _track_unsaved_edits(response: Response) -> Response:
    endpoint = request.endpoint
    if response.status_code < 400 and endpoint in (_EDIT_ENDPOINTS | _CLEAN_ENDPOINTS):
        sid = (request.view_args or {}).get("session_id")
        try:
            sessions.get(str(sid)).unsaved = endpoint in _EDIT_ENDPOINTS
        except KeyError:
            pass
    return response


def _subsample_idx(session: Any) -> np.ndarray:
    """Deterministic stable subsample.  Excludes ground points; dropped points stay
    in the geometry and are painted near-black by `_point_colors`.

    Only the transmitted/rendered view is sampled. Every session mask and edit
    continues to use all source points in original row order. Cached until
    ground visibility changes."""
    if session._subsample_cache is not None:
        return session._subsample_cache
    valid = np.arange(session.n_points)
    if session.ground_mask is not None:
        valid = valid[~session.ground_mask[valid]]
    k = len(valid) if _MAX_3D_PTS <= 0 else min(len(valid), _MAX_3D_PTS)
    if k >= len(valid):
        idx = valid
    else:
        rng = np.random.default_rng(42)
        chosen = rng.choice(len(valid), k, replace=False)
        chosen.sort()
        idx = valid[chosen]
    session._subsample_cache = idx
    return idx


def _pending_idx_b64(session: Any, idx: np.ndarray | None = None) -> str:
    """Base64-encoded uint32 array of subsample-relative indices that are pending.

    Lets the client paint the pending selection cyan immediately from the predict
    response — no follow-up /api/colors download (~900 KB) per click.
    """
    if session.pending_point_mask is None:
        return ""
    if idx is None:
        idx = _subsample_idx(session)
    sub = np.where(session.pending_point_mask[idx])[0].astype(np.uint32)
    return base64.b64encode(sub.tobytes()).decode()


_COMPARE_PALETTE = np.asarray(
    [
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
    ],
    dtype=np.uint8,
)


def _value_colors(values: np.ndarray) -> np.ndarray:
    """Stable colour per field value (same value → same colour on every tile)."""
    mixed = (values.astype(np.int64) * 2654435761) & 0xFFFFFFFF
    return _COMPARE_PALETTE[(mixed >> 7) % len(_COMPARE_PALETTE)]


def _compare_values(session: Any, idx: np.ndarray, dim: str) -> np.ndarray | None:
    """Values of LAS field *dim* for the displayed points *idx* (int64), or None.

    Read-only: the field is never loaded as labels. Cached per field for the current
    display subsample, so switching the view back and forth costs no file access."""
    if not dim or session.raw is None or not hasattr(session.raw, "point_format"):
        return None
    if dim not in set(session.raw.point_format.dimension_names):
        return None
    cache = getattr(session, "_compare_cache", None)
    if cache is not None and cache[0] == dim and cache[1] is idx:
        return cache[2]
    source = idx  # full-resolution sessions: working index == source row
    if len(source) and int(source.max()) >= len(session.raw.points):
        return None
    values = np.asarray(session.raw[dim])[source]
    values = (
        np.rint(values) if np.issubdtype(values.dtype, np.floating) else values
    ).astype(np.int64)
    session._compare_cache = (dim, idx, values)
    return values


def _point_colors(
    session: Any,
    idx: np.ndarray,
    isolate: bool = False,
    hidden_ids: set[Any] | None = None,
    context: str = "hide",
    mode: str = "height",
    show_pending: bool = True,
    validated_ids: set[Any] | None = None,
    compare_values: np.ndarray | None = None,
) -> np.ndarray:
    """Build uint8 RGB array reflecting current ground / label / pending state.

    *mode* selects "semantic" (one solid colour per class), or the base colour
    of unlabeled points: "height" (gradient) or
    "rgb" (the cloud's real colours; falls back to height when it has none).
    In "rgb" mode objects you labeled or validated (session.touched / *validated_ids*)
    are painted SOLID in their class colour; imported, not-yet-validated objects are
    TINTED (65% real colour + 35% class colour) so you can check what they are; the
    pending selection is 50% real colour + 50% cyan.
    "semantic_rgb" always blends 65% original RGB with 35% shared class colour,
    including edited and validated objects; without RGB it uses solid class colours.
    "rgb_raw" suppresses label colours for an RGB overview; pending selection,
    ground/drop styling and edit context still apply, and label data stays intact.
    "compare" shows a read-only comparison field instead of the editable labels:
    *compare_values* (one value per *idx* point) paints every non-zero value in its
    own colour over dimmed height colours (-1 near-black). The labels are untouched.
    *show_pending* = False leaves the pending selection out (a clean base).

    When *isolate* is True every point NOT in the pending selection is rendered as
    the edit-mode background, controlled by *context*:
      "hide"   → near-black [12,12,12] (default — maximum contrast on the object)
      "height" → dimmed viridis height (see surrounding terrain/neighbours)
      "rgb"    → real RGB colour at full brightness (falls back to height when no colours)
    When *hidden_ids* is given those label instance IDs are skipped (visibility toggle).
    """
    xyz = session.xyz[idx]
    n = len(idx)
    rgb = np.zeros((n, 3), dtype=np.uint8)
    t = xyz[:, 2]
    t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    rgb[:, 0] = (np.clip(t * 1.6 - 0.3, 0, 1) * 200 + 30).astype(np.uint8)
    rgb[:, 1] = (np.clip(1 - np.abs(t - 0.5) * 2.2, 0, 1) * 200 + 30).astype(np.uint8)
    rgb[:, 2] = (np.clip(1.3 - t * 1.6, 0, 1) * 200 + 30).astype(np.uint8)
    height_rgb = (
        rgb.copy()
    )  # pure height colours, kept for the edit "context" background
    real = None
    if mode in {"rgb", "semantic_rgb", "rgb_raw"} and session.colors is not None:
        real = session.colors[idx].astype(np.uint8)
        rgb = real.copy()

    def paint(mask: Any, color: Any, weight: Any = 1.0) -> None:
        """Paint *color* over *mask*; in RGB mode mix it with the real colour
        (*weight* = share of the label colour, 1 = solid)."""
        if real is None or weight >= 1.0:
            rgb[mask] = color
        else:
            mix = (
                real[mask].astype(np.float32) * (1 - weight)
                + np.asarray(color, np.float32) * weight
            )
            rgb[mask] = np.clip(np.rint(mix), 0, 255).astype(np.uint8)

    confirmed = set(session.touched) | set(validated_ids or ())

    if mode == "compare":
        rgb = (height_rgb.astype(np.float32) * 0.45).astype(np.uint8)
        if compare_values is not None and len(compare_values) == n:
            rgb[compare_values == -1] = [12, 12, 12]
            hit = compare_values > 0
            if hit.any():
                rgb[hit] = _value_colors(compare_values[hit])

    if session.ground_mask is not None:
        rgb[session.ground_mask[idx]] = [45, 45, 45]
    if session.drop_mask is not None and mode != "compare":
        rgb[session.drop_mask[idx]] = [12, 12, 12]
    for inst_id, lbl in list(session.labels.items()):
        if mode in {"rgb_raw", "compare"}:
            continue
        if hidden_ids and inst_id in hidden_ids:
            continue
        color = (
            semantic_color(lbl.class_name)
            if mode in {"semantic", "semantic_rgb"}
            else lbl.color
        )
        weight = (
            0.35
            if mode == "semantic_rgb"
            else (1.0 if mode == "semantic" or inst_id in confirmed else 0.35)
        )
        paint(lbl.point_mask[idx], color, weight)
    if show_pending and session.pending_point_mask is not None:
        paint(session.pending_point_mask[idx], [0, 220, 255], 0.5)
    if isolate and session.pending_point_mask is not None:
        not_sel = ~session.pending_point_mask[idx]
        if context == "rgb" and session.colors is not None:
            rgb[not_sel] = session.colors[idx][
                not_sel
            ]  # full brightness, as in the RGB overview
        elif context in ("height", "rgb"):  # rgb falls back to height when no colours
            rgb[not_sel] = (height_rgb[not_sel].astype(np.float32) * 0.5).astype(
                np.uint8
            )
        else:
            rgb[not_sel] = [12, 12, 12]
    return rgb


# -----------------------------------------------------------------------
# 3D point cloud data (binary — for Three.js viewer)
# -----------------------------------------------------------------------


@app.get("/api/points/<session_id>")
def get_points(session_id: str) -> RouteResponse:
    """Full binary payload: uint32 n · float32[n×3] xyz · uint8[n×3] rgb."""
    import struct
    from flask import Response

    print(f"[{_ts()}] POINTS  start  session={session_id}")
    t0 = time.time()
    session = sessions.get(session_id)
    idx = _subsample_idx(session)

    xyz = session.xyz[idx]
    centroid = (
        session.xyz_centroid if session.xyz_centroid is not None else xyz.mean(axis=0)
    )
    session.xyz_centroid = (
        centroid  # stored so load_label can return viewer-space coords
    )
    xyz_f = (xyz - centroid).astype(np.float32)
    mode = request.args.get("mode", "height")
    rgb = _point_colors(
        session, idx, mode=mode, compare_values=_compare_for_request(session, idx, mode)
    )
    n_out = len(idx)

    buf = _io.BytesIO()
    buf.write(struct.pack("<I", n_out))
    buf.write(xyz_f.tobytes())
    buf.write(rgb.tobytes())
    payload_kb = buf.tell() / 1024
    buf.seek(0)
    print(
        f"[{_ts()}] POINTS  {n_out:,} pts  {payload_kb:.0f} KB  ({time.time()-t0:.2f}s)"
    )
    return Response(buf.read(), mimetype="application/octet-stream")


def _compare_for_request(session: Any, idx: Any, mode: Any) -> Any:
    """Comparison-field values for a "compare" colour request (``?compare=<field>``)."""
    if mode != "compare":
        return None
    return _compare_values(session, idx, request.args.get("compare", "").strip())


def _id_list(raw: str) -> set[Any]:
    """ "1,2,3" → {1, 2, 3} (non-numbers ignored)."""
    return {int(x) for x in (raw or "").split(",") if x.strip().isdigit()}


@app.get("/api/colors/<session_id>")
def get_colors_only(session_id: str) -> RouteResponse:
    """Colour-only update: uint32 n · uint8[n×3] rgb.  ~5× smaller than /api/points."""
    import struct
    from flask import Response

    print(f"[{_ts()}] COLORS  start  session={session_id}")
    t0 = time.time()
    session = sessions.get(session_id)
    idx = _subsample_idx(session)
    isolate = request.args.get("isolate") == "1"
    hidden_raw = request.args.get("hidden", "")
    hidden_ids = (
        {int(x) for x in hidden_raw.split(",") if x.strip().isdigit()}
        if hidden_raw
        else None
    )
    context = request.args.get("context", "hide")
    mode = request.args.get("mode", "height")
    rgb = _point_colors(
        session,
        idx,
        isolate=isolate,
        hidden_ids=hidden_ids,
        context=context,
        mode=mode,
        show_pending=request.args.get("pending", "1") != "0",
        validated_ids=_id_list(request.args.get("validated", "")),
        compare_values=_compare_for_request(session, idx, mode),
    )
    n_out = len(idx)

    if request.args.get("delta") == "1":
        payload, changed = _colors_reply(session, rgb, request.args.get("base", ""))
        kind = "full" if changed is None else f"{changed:,} changed"
    else:
        payload, kind = struct.pack("<I", n_out) + rgb.tobytes(), "full"
    print(
        f"[{_ts()}] COLORS  {n_out:,} pts  {kind}  {len(payload)/1024:.0f} KB  ({time.time()-t0:.2f}s)"
    )
    return Response(payload, mimetype="application/octet-stream")


# /api/colors?delta=1 reply: uint32 magic, token, base token (0 = full), n, k, then
# either uint8[n*3] (full) or uint32[k] indices + uint8[k*3] colours (changes since
# the colours sent as `base`). Over the VS Code tunnel a full refresh of a large
# tile is several MB, and every edit, validation or view toggle asked for one.
COLORS_MAGIC = 0xC0105D17
_SENT_COLORS_KEPT = 3
_color_tokens = itertools.count(1)


def _colors_reply(session: Any, rgb: np.ndarray, base_param: Any) -> Any:
    """Return (payload, n_changed or None for a full reply) and remember *rgb*."""
    import struct

    rgb = np.ascontiguousarray(rgb, dtype=np.uint8).reshape(-1, 3)
    n = len(rgb)
    sent = session._sent_colors
    try:
        base_token = int(base_param)
    except ValueError:
        base_token = 0
    base = sent.get(base_token)
    token = next(_color_tokens) % 0xFFFFFFFF + 1  # fits uint32, never 0
    sent[token] = rgb.copy()
    while len(sent) > _SENT_COLORS_KEPT:
        sent.pop(next(iter(sent)))
    if base is not None and len(base) == n:
        changed = np.flatnonzero(np.any(base != rgb, axis=1)).astype("<u4")
        # A delta costs 7 bytes per point against 3 for the full array.
        if len(changed) * 7 < n * 3:
            head = struct.pack("<5I", COLORS_MAGIC, token, base_token, n, len(changed))
            return head + changed.tobytes() + rgb[changed].tobytes(), len(changed)
    return struct.pack("<5I", COLORS_MAGIC, token, 0, n, n) + rgb.tobytes(), None


def _maybe_gzip(payload: bytes) -> Response:
    """gzip a binary reply when the browser accepts it (fetch inflates it)."""
    from flask import Response

    response = Response(payload, mimetype="application/octet-stream")
    if (
        "gzip" in request.headers.get("Accept-Encoding", "")
        and len(payload) > 64 * 1024
    ):
        response.set_data(gzip.compress(payload, compresslevel=1))
        response.headers["Content-Encoding"] = "gzip"
        response.headers["Vary"] = "Accept-Encoding"
    return response


@app.get("/api/point_instances/<session_id>")
def get_point_instances(session_id: str) -> RouteResponse:
    """Per-subsample owning ID (0 = none), int32 or exact float64 for large IDs.

    Fetched once per tile so the client can paint an instance's cyan selection and
    compute its bounding box entirely client-side — no per-selection round-trip
    (the /api/load_label call was the last thing gating selection over the tunnel).
    Indexed by the same deterministic subsample as /api/points."""
    import struct

    session = sessions.get(session_id)
    idx = _subsample_idx(session)
    ids = list(session.labels)
    if any(i < 0 or i > 2**53 - 1 for i in ids):
        return jsonify(
            error="Instance IDs exceed the browser's exact integer range"
        ), 400
    # Preserve legacy oversized IDs exactly instead of overflowing int32.
    wide = any(i > np.iinfo(np.int32).max for i in ids)
    arr = np.zeros(len(idx), dtype="<f8" if wide else "<i4")
    for inst_id, lbl in list(session.labels.items()):
        arr[lbl.point_mask[idx]] = inst_id
    # Mostly zeros: 20 MB for 5 M points gzips to well under 1 MB.
    return _maybe_gzip(struct.pack("<I", len(idx)) + arr.tobytes())


@app.get("/api/point_rgb/<session_id>")
def get_point_rgb(session_id: str) -> RouteResponse:
    """Per-subsample raw RGB (uint8 n×3), fetched once per tile so the edit-mode
    "RGB" context (dimmed real colours behind the selected object) can be rendered
    client-side with no per-selection round-trip. Falls back to the height gradient
    when the cloud has no colours."""
    import struct
    from flask import Response

    session = sessions.get(session_id)
    idx = _subsample_idx(session)
    n = len(idx)
    if session.colors is not None:
        rgb = session.colors[idx].astype(np.uint8)
    else:
        xyz = session.xyz[idx]
        t = xyz[:, 2]
        t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
        rgb = np.zeros((n, 3), dtype=np.uint8)
        rgb[:, 0] = (np.clip(t * 1.6 - 0.3, 0, 1) * 200 + 30).astype(np.uint8)
        rgb[:, 1] = (np.clip(1 - np.abs(t - 0.5) * 2.2, 0, 1) * 200 + 30).astype(
            np.uint8
        )
        rgb[:, 2] = (np.clip(1.3 - t * 1.6, 0, 1) * 200 + 30).astype(np.uint8)
    buf = struct.pack("<I", n) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return Response(buf, mimetype="application/octet-stream")


def _mask_bounds(session: Any, mask: Any, points: Any = None) -> Any:
    """Exact selection bounds in the same fixed frame as the 3D viewer."""
    points = session.xyz[mask] if points is None else points
    if not len(points):
        return {"bbox_min": None, "bbox_max": None}
    origin = (
        session.xyz_centroid
        if session.xyz_centroid is not None
        else session.xyz.mean(axis=0)
    )
    return {
        "bbox_min": (points.min(axis=0) - origin).tolist(),
        "bbox_max": (points.max(axis=0) - origin).tolist(),
    }


@app.get("/api/bboxes/<session_id>")
def get_bboxes(session_id: str) -> RouteResponse:
    """Per-instance axis-aligned bounding boxes in viewer space (centroid-relative).

    Coordinates match /api/points (which sends xyz - xyz_centroid), so the client
    can draw the boxes directly in the Three.js scene. Boxes are computed over the
    full point set (not the viewer subsample) for accuracy.
    """
    session = sessions.get(session_id)
    centroid = session.xyz_centroid
    if centroid is None:
        centroid = session.xyz.mean(axis=0)
    boxes = []
    for inst_id, lbl in list(session.labels.items()):
        pts = session.xyz[lbl.point_mask]
        if len(pts) == 0:
            continue
        mn = (pts.min(axis=0) - centroid).astype(float).tolist()
        mx = (pts.max(axis=0) - centroid).astype(float).tolist()
        boxes.append(
            {
                "instance_id": inst_id,
                "color": list(lbl.color),
                "min": mn,
                "max": mx,
                "n_points": int(lbl.point_mask.sum()),
            }
        )
    return jsonify({"boxes": boxes})


@app.get("/api/reference_points/<session_id>")
def get_reference_points(session_id: str) -> RouteResponse:
    """2D reference locations (PC_REFERENCE_POINTS: where objects could be) inside this tile,
    in viewer space (same frame as /api/points), with z at the local ground."""
    session = sessions.get(session_id)
    name = reference_name()
    if name is None:
        return jsonify({"source": None, "markers": []})
    idx = _subsample_idx(session)
    xyz = session.xyz[idx]
    if session.xyz_centroid is None:  # same origin /api/points would set
        session.xyz_centroid = xyz.mean(axis=0)
    markers = _reference_markers(xyz, session.xyz_centroid, _reference_table())
    print(f"[{_ts()}] REFS    session={session_id}  {name} markers={len(markers)}")
    return jsonify({"source": name, "markers": markers})


@app.post("/api/set_background/<session_id>")
def set_background(session_id: str) -> RouteResponse:
    """Remove the current pending selection from EVERY instance (→ background).

    Used by the lasso "Set to background" action: the points in pending_point_mask
    are subtracted from each label's mask; labels left empty are dropped. This is
    the accept step — Discard simply clears pending without calling this.
    """
    session = sessions.get(session_id)
    with session._lasso_lock:
        return _set_background_locked(session_id, session)


def _set_background_locked(session_id: str, session: Any) -> RouteResponse:
    if session.pending_point_mask is None:
        return jsonify({"error": "No pending selection"}), 400
    body = request.get_json(silent=True) or {}
    target_class = None
    if "class" in body:
        target_class = _registry_for(body.get("save_dir")).canonical(body["class"])
        if not target_class:
            return jsonify({"error": "Choose a class for class-only removal"}), 400
    sel = session.pending_point_mask
    n_sel = int(sel.sum())
    removed_mask = np.zeros(session.n_points, dtype=bool)

    affected = 0
    removed_total = 0
    emptied = []
    undo_restore = {}
    for inst_id, lbl in list(session.labels.items()):
        if (
            target_class is not None
            and _registry_for(body.get("save_dir")).canonical(lbl.class_name)
            != target_class
        ):
            continue
        overlap_mask = lbl.point_mask & sel
        overlap = int(overlap_mask.sum())
        if overlap:
            undo_restore[inst_id] = _cap_label(
                lbl
            )  # capture BEFORE modifying (for undo)
            lbl.point_mask = lbl.point_mask & ~sel
            affected += 1
            removed_total += overlap
            removed_mask |= overlap_mask
            if not lbl.point_mask.any():
                emptied.append(inst_id)
    for inst_id in emptied:
        session.remove_label(inst_id)
    if undo_restore:
        _push_undo(session_id, restore=undo_restore)

    idx_sub = _subsample_idx(session)
    removed_sub = np.where(removed_mask[idx_sub])[0].astype(np.uint32)
    session.pending_point_mask = None
    session._pending_owner = None
    session._pending_edits.clear()
    session._pending_history.clear()
    print(
        f"[{_ts()}] BACKGROUND  session={session_id}  selected={n_sel}  removed={removed_total}  "
        f"from {affected} instances  emptied={emptied}"
    )
    _autosave_labels(session)
    return jsonify(
        {
            "n_selected": n_sel,
            "class": target_class,
            "changed": bool(undo_restore),
            "instances_affected": affected,
            "n_removed": removed_total,
            "removed_labels": emptied,
            "labels": session.label_summary(),
            "removed_subsample_indices": base64.b64encode(
                removed_sub.tobytes()
            ).decode(),
        }
    )


@app.post("/api/semantic_label/<session_id>")
def accept_semantic_label(session_id: str) -> RouteResponse:
    """Transfer a pending region across all instances to a semantic class."""
    from .session import Label

    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    name = normalize_class_name(body.get("class") or "")
    if not name:
        return jsonify({"error": "class required"}), 400
    with session._lasso_lock:
        sel = session.pending_point_mask
        if sel is None or not sel.any() or session._pending_owner is not None:
            return jsonify(
                {"error": "Draw a new selection before assigning a semantic class"}
            ), 400
        reg = _registry_for(body.get("save_dir"))
        reg.add_many([name])
        name = reg.canonical(name)
        sel = _protect_other_classes(session, sel, body)
        if not sel.any():
            return jsonify(
                {"error": "No eligible points selected. Other classes are protected."}
            ), 400
        restore = {}
        # Keep unselected memberships and IDs intact, including other classes.
        for iid, label in list(session.labels.items()):
            if np.any(label.point_mask & sel):
                restore[iid] = _cap_label(label)
                label.point_mask &= ~sel
                session.touched.add(iid)
                if not label.point_mask.any():
                    session.remove_label(iid)
        iid = session._next_id
        session._next_id += 1
        session.labels[iid] = Label(
            class_name=name, point_mask=sel.copy(), color=object_color(iid)
        )
        session.touched.add(iid)
        undropped = _undrop_mask(session, sel)
        _push_undo(session_id, restore=restore, delete=[iid], redrop=undropped)
        session.pending_point_mask = None
        session._pending_owner = None
        session._pending_edits.clear()
        session._pending_history.clear()
        _autosave_labels(session)
        return jsonify({"labels": session.label_summary(), "instance_id": iid})


# -----------------------------------------------------------------------
# Ignore points (saved as -1)
# -----------------------------------------------------------------------


@app.post("/api/drop/<session_id>")
def drop_points(session_id: str) -> RouteResponse:
    """Mark the current pending selection as ignored (saved as -1).

    Dropped points are excluded from the 3D viewer, BEV, and labels.
    When exported, these points get the value -1 in the source dimension.
    """
    session = sessions.get(session_id)
    if session.pending_point_mask is None or not session.pending_point_mask.any():
        return jsonify({"error": "No pending selection"}), 400

    sel = session.pending_point_mask

    # Remove dropped points from all labels first
    affected = 0
    removed_total = 0
    emptied = []
    undo_restore = {}
    for inst_id, lbl in list(session.labels.items()):
        overlap = int((lbl.point_mask & sel).sum())
        if overlap:
            undo_restore[inst_id] = _cap_label(lbl)
            lbl.point_mask = lbl.point_mask & ~sel
            affected += 1
            removed_total += overlap
            if not lbl.point_mask.any():
                emptied.append(inst_id)
    for inst_id in emptied:
        session.remove_label(inst_id)

    # Add to drop_mask
    if session.drop_mask is None:
        session.drop_mask = np.zeros(session.n_points, dtype=bool)

    # Capture previous drop_mask state for undo
    prev_dropped = session.drop_mask.copy()
    n_newly_dropped = int((sel & ~session.drop_mask).sum())
    session.drop_mask |= sel

    # Invalidate caches
    session.pending_point_mask = None
    session._pending_owner = None
    session._pending_edits.clear()
    session._pending_history.clear()

    if undo_restore:
        _push_undo(
            session_id,
            restore=undo_restore,
        )
    # Push undo for drop_mask: we need to restore previous drop state
    # For simplicity, capture the full previous drop_mask
    if n_newly_dropped > 0:
        _push_undo(session_id)

    idx_sub = _subsample_idx(session)
    newly_dropped_full = sel & ~prev_dropped
    dropped_newly_sub = np.where(newly_dropped_full[idx_sub])[0].astype(np.uint32)

    print(
        f"[{_ts()}] DROP      session={session_id}  newly_dropped={n_newly_dropped}  "
        f"total_dropped={int(session.drop_mask.sum()):,}  removed_from_labels={removed_total}"
    )
    _autosave_labels(session)
    return jsonify(
        {
            "n_newly_dropped": n_newly_dropped,
            "n_total_dropped": int(session.drop_mask.sum()),
            "n_removed_from_labels": removed_total,
            "labels": session.label_summary(),
            "dropped_subsample_indices": base64.b64encode(
                dropped_newly_sub.tobytes()
            ).decode()
            if len(dropped_newly_sub)
            else "",
        }
    )


# -----------------------------------------------------------------------
# Discard the open selection
# -----------------------------------------------------------------------


@app.delete("/api/pending/<session_id>")
def discard_pending(session_id: str) -> RouteResponse:
    print(f"[{_ts()}] PENDING discard  session={session_id}")
    session = sessions.get(session_id)
    # If a timed-out lasso is still computing, wait for it before clearing so it
    # cannot recreate pending state after the user has discarded/navigated away.
    with session._lasso_lock:
        session.pending_point_mask = None
        session._pending_owner = None
        session._pending_edits.clear()
        session._pending_history.clear()
    return jsonify({"ok": True})


@app.post("/api/load_label/<session_id>/<int:instance_id>")
def load_label_for_edit(session_id: str, instance_id: int) -> RouteResponse:
    """Load an existing label's point mask into pending so the user can refine it."""
    session = sessions.get(session_id)
    with session._lasso_lock:
        return _load_label_for_edit_locked(session_id, session, instance_id)


def _load_label_for_edit_locked(
    session_id: str, session: Any, instance_id: int
) -> RouteResponse:
    label = session.labels.get(instance_id)
    if label is None:
        return jsonify({"error": "Label not found"}), 404
    session.pending_point_mask = label.point_mask.copy()
    session._pending_owner = instance_id
    session._pending_history.clear()
    n_pts = int(label.point_mask.sum())
    # Compute label centroid in viewer-space (same coordinate frame as /api/points)
    label_pts = session.xyz[label.point_mask]
    cloud_centroid = getattr(session, "xyz_centroid", None)
    if cloud_centroid is None:
        cloud_centroid = session.xyz.mean(axis=0)
    if len(label_pts) == 0:
        center_rel = [0.0, 0.0, 0.0]
        max_dim = 1.0
        bbox_min = bbox_max = None
    else:
        center_rel = (label_pts.mean(axis=0) - cloud_centroid).tolist()
        max_dim = float((label_pts.max(axis=0) - label_pts.min(axis=0)).max())
        bbox_min = (label_pts.min(axis=0) - cloud_centroid).tolist()
        bbox_max = (label_pts.max(axis=0) - cloud_centroid).tolist()
    print(
        f"[{_ts()}] EDIT    load  session={session_id}  instance={instance_id}  n_points={n_pts:,}"
    )
    return jsonify(
        {
            "n_points": n_pts,
            "class": label.class_name,
            "color": label.color,
            "center": center_rel,
            "max_dim": max_dim,
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            "pending_idx": _pending_idx_b64(session),
        }
    )


@app.post("/api/instance_at/<session_id>")
def instance_at(session_id: str) -> RouteResponse:
    """Map a clicked viewer (subsample) point index to the instance that owns it.

    The client raycasts the Three.js point cloud and sends the hit point's index
    (which is its position in the deterministic /api/points subsample); we map it
    back to the full cloud and return the first label whose mask contains it.
    """
    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    try:
        sub = int(body.get("index", -1))
    except (TypeError, ValueError):
        sub = -1
    idx = _subsample_idx(session)
    if sub < 0 or sub >= len(idx):
        return jsonify({"instance_id": None})
    pt = int(idx[sub])
    found = None
    for inst_id, lbl in list(session.labels.items()):
        if lbl.point_mask[pt]:
            found = inst_id
            break
    return jsonify({"instance_id": found})


@app.post("/api/filter_ground_label/<session_id>")
@background_operation
def filter_ground_label(session_id: str) -> RouteResponse:
    """Run CSF on the pending point selection and remove ground points from it."""
    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    edit_id = body.get("instance_id", session._pending_owner)
    if edit_id is not None:
        if edit_id not in session.labels:
            return jsonify({"error": "Label not found"}), 404
        source = session._pending_edits.get(edit_id, session.labels[edit_id].point_mask)
        if session._pending_owner == edit_id and session.pending_point_mask is not None:
            source = session.pending_point_mask
        session.pending_point_mask = source.copy()
        session._pending_owner = edit_id
    if session.pending_point_mask is None or not session.pending_point_mask.any():
        return jsonify({"error": "No pending selection"}), 400

    cloth_res = float(body.get("cloth_resolution", 0.5))
    threshold = float(body.get("class_threshold", 0.15))

    pending_indices = np.where(session.pending_point_mask)[0]
    n_before = len(pending_indices)
    print(
        f"[{_ts()}] GROUNDLBL start  session={session_id}  n_pts={n_before}  cloth_res={cloth_res}  threshold={threshold}"
    )
    t0 = time.time()

    # Ground comes from a whole-tile CSF run (see _tile_ground), not from the
    # selection itself or a small area around it.
    ground_in_subset = _tile_ground(
        session, cloth_res, threshold, body.get("rigidness", "relief")
    )[pending_indices]

    new_mask = session.pending_point_mask.copy()
    new_mask[pending_indices[ground_in_subset]] = False
    _snapshot_pending(session)
    session.pending_point_mask = new_mask
    if edit_id is not None:
        session._pending_edits[edit_id] = new_mask.copy()
    session._lasso_response = None

    n_removed = int(ground_in_subset.sum())
    n_after = int(new_mask.sum())
    print(
        f"[{_ts()}] GROUNDLBL done   removed={n_removed}  remaining={n_after}  ({time.time()-t0:.2f}s)"
    )
    return jsonify(
        {
            "n_points": n_after,
            "n_removed": n_removed,
            "pending_idx": _pending_idx_b64(session),
            "pending_steps": len(session._pending_history),
            **_mask_bounds(session, new_mask),
        }
    )


@app.post("/api/filter_ground_accepted/<session_id>/<int:instance_id>")
@background_operation
def filter_ground_accepted(session_id: str, instance_id: int) -> RouteResponse:
    """Run CSF on an accepted label and remove ground points from it."""
    session = sessions.get(session_id)
    label = session.labels.get(instance_id)
    if label is None:
        return jsonify({"error": f"Label {instance_id} not found"}), 404

    body = request.get_json(silent=True) or {}
    cloth_res = float(body.get("cloth_resolution", 0.5))
    threshold = float(body.get("class_threshold", 0.15))
    preview = bool(body.get("preview", False))

    pt_indices = np.where(label.point_mask)[0]
    n_before = len(pt_indices)
    if n_before == 0:
        return jsonify({"n_points": 0, "n_removed": 0, "preview": preview})

    print(
        f"[{_ts()}] GROUNDACC start  session={session_id}  instance={instance_id}  n_pts={n_before}"
    )
    t0 = time.time()

    ground_in_label = _tile_ground(
        session, cloth_res, threshold, body.get("rigidness", "relief")
    )[pt_indices]

    new_mask = label.point_mask.copy()
    new_mask[pt_indices[ground_in_label]] = False
    n_removed = int(ground_in_label.sum())
    n_after = int(new_mask.sum())

    if preview:
        # Stage as a pending selection so the user Accepts/Discards (don't commit).
        if session._pending_owner != instance_id:
            session._pending_history.clear()
        _snapshot_pending(session)
        session.pending_point_mask = new_mask
        session._pending_owner = instance_id
        session._pending_edits[instance_id] = new_mask.copy()
        session._lasso_response = None
        idx_sub = _subsample_idx(session)
        centroid = (
            session.xyz_centroid
            if session.xyz_centroid is not None
            else session.xyz.mean(axis=0)
        )
        kept_pts = session.xyz[new_mask]
        if len(kept_pts):
            center_rel = (kept_pts.mean(axis=0) - centroid).tolist()
            max_dim = float((kept_pts.max(axis=0) - kept_pts.min(axis=0)).max())
        else:
            center_rel, max_dim = [0.0, 0.0, 0.0], 1.0
        print(
            f"[{_ts()}] GROUNDACC preview  would-remove={n_removed}  remaining={n_after}  ({time.time()-t0:.2f}s)"
        )
        return jsonify(
            {
                "n_points": n_after,
                "n_removed": n_removed,
                "preview": True,
                "pending_steps": len(session._pending_history),
                "pending_idx": _pending_idx_b64(session, idx_sub),
                "center": center_rel,
                "max_dim": max_dim,
                **_mask_bounds(session, new_mask, kept_pts),
            }
        )

    label.point_mask = new_mask
    print(
        f"[{_ts()}] GROUNDACC done   removed={n_removed}  remaining={n_after}  ({time.time()-t0:.2f}s)"
    )
    _autosave_labels(session)
    return jsonify({"n_points": n_after, "n_removed": n_removed})


@app.post("/api/edit_region/<session_id>")
def edit_region(session_id: str) -> RouteResponse:
    """A full-resolution object's bounds plus margin; never crops the scene/export."""
    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    instance_id = body.get("instance_id")
    label = session.labels.get(instance_id) if isinstance(instance_id, int) else None
    if label is None:
        return jsonify(error="Select an existing object first"), 400
    margin = float(body.get("margin", DEFAULT_EDIT_REGION_MARGIN))
    if not np.isfinite(margin) or not 0 <= margin <= 100:
        return jsonify(error="Margin must be between 0 and 100 metres"), 400
    points = session.xyz[label.point_mask]
    if not len(points):
        return jsonify(error="Object has no points"), 400
    lo, hi = points.min(axis=0) - margin, points.max(axis=0) + margin
    centroid = (
        session.xyz_centroid
        if session.xyz_centroid is not None
        else session.xyz.mean(axis=0)
    )
    return jsonify(
        bounds=[lo.tolist(), hi.tolist()],
        min=(lo - centroid).tolist(),
        max=(hi - centroid).tolist(),
    )


def _region_bounds(data: Any, session: Any = None) -> Any:
    """Editing box as absolute [[xmin,ymin,zmin],[xmax,ymax,zmax]], or None.

    The browser draws the box from its cached object boxes, which are relative to
    the viewer centroid (/api/bboxes), and sends ``edit_bounds_rel``; older pages
    send absolute ``edit_bounds`` from /api/edit_region."""
    value = data.get("edit_bounds")
    rel = data.get("edit_bounds_rel")
    if value is None and rel is not None and session is not None:
        centroid = (
            session.xyz_centroid
            if session.xyz_centroid is not None
            else session.xyz.mean(axis=0)
        )
        value = np.asarray(rel, dtype=np.float64) + np.asarray(
            centroid, dtype=np.float64
        )
    if value is None:
        return None
    bounds = np.asarray(value, dtype=np.float64)
    if (
        bounds.shape != (2, 3)
        or not np.isfinite(bounds).all()
        or np.any(bounds[0] > bounds[1])
    ):
        raise ValueError("Invalid editing region")
    return bounds


_GRID_CELL_SIZE = 0.5  # meters — cell size for lasso spatial pre-filter


def _build_grid(session: Any) -> dict[str, Any] | None:
    """Build a uniform 3D spatial grid over the point cloud.

    Returns {"origin": (3,), "cell_size": float, "shape": (3,), "cells": [uint32 arrays]}.
    Returns None on failure (caller falls back to full-cloud lasso).
    """
    xyz = session.xyz
    if len(xyz) == 0:
        return None
    cs = _GRID_CELL_SIZE
    origin = xyz.min(axis=0)
    cell_idx = ((xyz - origin) / cs).astype(np.int64)
    shape = cell_idx.max(axis=0) + 1
    # Clamp grid dimensions — extreme aspect ratios can create too many empty cells
    if np.any(shape > 2000):
        return None
    # Clamp cell indices to the clamped shape — points beyond the clamp fold
    # into the last cell of that axis (better than IndexError)
    cell_idx = np.minimum(cell_idx, shape - 1)
    n_cells = int(shape[0] * shape[1] * shape[2])
    if n_cells > 100_000_000:
        return None  # too many cells, skip grid
    # Linearize cell indices
    linear = (
        cell_idx[:, 0] * shape[1] * shape[2]
        + cell_idx[:, 1] * shape[2]
        + cell_idx[:, 2]
    )
    # Sort points by cell, then group
    order = np.argsort(linear)
    sorted_linear = linear[order]
    # Find cell boundaries
    changes = np.flatnonzero(
        np.concatenate(([True], sorted_linear[1:] != sorted_linear[:-1]))
    )
    cell_indices = sorted_linear[changes]
    ends = np.concatenate((changes[1:], [len(order)]))
    # Build cells list: cell_idx -> point indices
    cells = [None] * n_cells
    for ci, start, end in zip(cell_indices, changes, ends):
        cells[int(ci)] = order[start:end].astype(np.uint32)
    return {
        "origin": origin,
        "cell_size": cs,
        "shape": shape,
        "cells": cells,
        "non_empty": cell_indices,
    }


def _project_grid_bounds(
    grid: Any,
    vp: Any,
    width: Any,
    height: Any,
    centroid: Any = None,
    region: Any = None,
) -> Any:
    """Conservative screen bounds of occupied cells in the VIEWER coordinate frame.

    Project all eight corners: a single screen expansion estimated at the grid
    origin is unsafe with a tilted/perspective camera. Cells crossing the camera
    plane remain candidates. Exact point/polygon tests follow this broad phase.
    """
    M = np.asarray(vp, dtype=np.float64).reshape(4, 4).T
    cells = grid["cells"]
    non_empty = grid.get("non_empty")
    if non_empty is None:
        non_empty = np.array([i for i, cell in enumerate(cells) if cell is not None])
    if not len(non_empty):
        return None
    shape = grid["shape"]
    coords = np.column_stack(
        (
            non_empty // (shape[1] * shape[2]),
            (non_empty // shape[2]) % shape[1],
            non_empty % shape[2],
        )
    )
    if region is not None:
        world_min = grid["origin"] + coords * grid["cell_size"]
        intersects = np.all(
            (world_min <= region[1]) & (world_min + grid["cell_size"] >= region[0]),
            axis=1,
        )
        non_empty, coords = non_empty[intersects], coords[intersects]
        if not len(non_empty):
            return None
    origin = grid["origin"] - (np.zeros(3) if centroid is None else centroid)
    base = origin + coords * grid["cell_size"]
    lo = np.full((len(coords), 2), np.inf)
    hi = np.full((len(coords), 2), -np.inf)
    crossing = np.zeros(len(coords), dtype=bool)
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                xyz = base + np.array([x, y, z]) * grid["cell_size"]
                clip = np.column_stack((xyz, np.ones(len(xyz)))) @ M.T
                w = clip[:, 3]
                crossing |= w <= 1e-12
                with np.errstate(divide="ignore", invalid="ignore"):
                    screen = np.column_stack(
                        (
                            (clip[:, 0] / w + 1) * 0.5 * width,
                            (1 - clip[:, 1] / w) * 0.5 * height,
                        )
                    )
                lo = np.minimum(lo, screen)
                hi = np.maximum(hi, screen)
    return non_empty, lo, hi, crossing


def _preselect_grid_cells(
    grid: Any,
    vp: Any,
    poly: Any,
    width: Any,
    height: Any,
    centroid: Any = None,
    region: Any = None,
) -> Any:
    """Reuse projected cell bounds while the camera/viewport/region are unchanged."""
    key = (
        tuple(vp),
        float(width),
        float(height),
        None if centroid is None else tuple(centroid),
        None if region is None else tuple(np.asarray(region).ravel()),
    )
    cached = grid.get("screen_bounds")
    if cached is None or cached["key"] != key:
        cached = {
            "key": key,
            "bounds": _project_grid_bounds(grid, vp, width, height, centroid, region),
        }
        grid["screen_bounds"] = cached
    bounds = cached["bounds"]
    if bounds is None:
        return np.array([], dtype=np.uint32)
    non_empty, lo, hi, crossing = bounds
    polygon = np.asarray(poly)
    keep = crossing | np.all(
        (hi >= polygon.min(axis=0)) & (lo <= polygon.max(axis=0)), axis=1
    )
    chosen = non_empty[keep]
    cells = grid["cells"]
    return (
        np.concatenate([cells[int(i)] for i in chosen])
        if len(chosen)
        else np.array([], dtype=np.uint32)
    )


def _points_in_polygon(px: Any, py: Any, poly: Any) -> Any:
    """Vectorised ray-casting point-in-polygon for arrays px, py vs a 2-D polygon."""
    poly = np.asarray(poly, dtype=np.float64)
    k = len(poly)
    inside = np.zeros(px.shape, dtype=bool)
    xj, yj = poly[k - 1]
    for i in range(k):
        xi, yi = poly[i]
        cond = (yi > py) != (yj > py)
        denom = (yj - yi) or 1e-12
        xint = (xj - xi) * (py - yi) / denom + xi
        inside ^= cond & (px < xint)
        xj, yj = xi, yi
    return inside


def _project_points_mask(
    xyz: Any, centroid: Any, poly: Any, vp: Any, width: Any, height: Any
) -> Any:
    """Project xyz (N, 3) through the client's camera view-projection matrix and test
    the screen-space lasso polygon.  Returns a bool mask over the N points.
    Mirrors the client's getPointsInLasso projection exactly."""
    M = np.asarray(vp, dtype=np.float64).reshape(4, 4).T  # column-major → row-major VP
    homog = np.empty((len(xyz), 4), dtype=np.float64)
    homog[:, :3] = xyz - centroid  # viewer frame (matches /api/points)
    homog[:, 3] = 1.0
    clip = homog @ M.T  # VP · [x,y,z,1]
    w = clip[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndcx = clip[:, 0] / w
        ndcy = clip[:, 1] / w
        ndcz = clip[:, 2] / w
    keep = np.isfinite(ndcz) & (ndcz <= 1.0)  # mirrors client "vec.z > 1 → skip"
    sx = (ndcx + 1.0) * 0.5 * width
    sy = (-ndcy + 1.0) * 0.5 * height
    return keep & _points_in_polygon(sx, sy, poly)


def _region_candidates(session: Any, region: Any) -> Any:
    """Cache one box's full-resolution indices without building a tile-wide grid."""
    key = (session.n_points, tuple(np.asarray(region).ravel()))
    cached = getattr(session, "_edit_region_candidates", None)
    if cached is not None and cached["key"] == key:
        return cached["indices"]
    report_operation(
        "Preparing editing-box points — once for this box; full-tile index skipped"
    )
    chunks = []
    for start in range(0, session.n_points, 250_000):
        xyz = session.xyz[start : start + 250_000]
        local = np.flatnonzero(np.all((xyz >= region[0]) & (xyz <= region[1]), axis=1))
        chunks.append(
            (local + start).astype(np.uint32 if session.n_points <= 2**32 else np.int64)
        )
    indices = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint32)
    session._edit_region_candidates = {"key": key, "indices": indices}
    return indices


def _lasso_full_mask(
    session: Any,
    poly: Any,
    vp: Any,
    width: Any,
    height: Any,
    candidates: Any = None,
    region: Any = None,
) -> Any:
    """Project points through the client's camera view-projection matrix and test the
    screen-space lasso polygon — at FULL resolution, not just the viewer subsample
    (the subsample is only ~7% of points, so subsample-only edits left ~90% behind).

    poly:  [[sx, sy], ...] canvas-pixel coords in the same space as width/height.
    vp:    16 floats, Three.js column-major projectionMatrix · matrixWorldInverse.
    Mirrors the client's getPointsInLasso projection exactly, over every point.
    *candidates* optionally restricts the test to an index subset (e.g. only the
    pending points on subtract) for speed."""
    n = session.n_points
    mask = np.zeros(n, dtype=bool)
    if not poly or len(poly) < 3 or not vp or len(vp) != 16 or not width or not height:
        return mask
    centroid = (
        session.xyz_centroid
        if session.xyz_centroid is not None
        else session.xyz.mean(axis=0)
    )
    # An explicit box does not need a sorted full-tile spatial grid. Its cached
    # indices are independent of camera and ground visibility, so reuse them.
    if candidates is None and region is not None:
        sel = _region_candidates(session, region)
        report_operation("Selecting points inside the editing box")
    elif candidates is None:
        if session._lasso_grid is None and not getattr(
            session, "_lasso_grid_attempted", False
        ):
            report_operation(
                "Preparing spatial index — once per loaded tile; reused for later lassos"
            )
            session._lasso_grid_attempted = True
            try:
                work = session.n_points * np.log2(max(2, session.n_points))
                reference = 37_294_414 * np.log2(37_294_414)
                with timed_operation(
                    "tile_index",
                    work,
                    max(0.5, work / reference * 18.8),
                    "Preparing spatial index — once per loaded tile; estimated time",
                ):
                    session._lasso_grid = _build_grid(session)
            except Exception:
                pass
        report_operation(
            "Selecting points using the prepared tile index"
            if session._lasso_grid is not None
            else "Selecting points directly; spatial index unavailable for this tile"
        )
        if session._lasso_grid is not None:
            try:
                pre = _preselect_grid_cells(
                    session._lasso_grid, vp, poly, width, height, centroid, region
                )
                if pre is not None:
                    sel = pre
                else:
                    sel = np.arange(n)
            except Exception:
                sel = np.arange(n)
        else:
            sel = np.arange(n)
    else:
        sel = np.asarray(candidates)
    if region is not None and len(sel):
        kept = []
        for start in range(0, len(sel), 250_000):
            chunk = sel[start : start + 250_000]
            xyz = session.xyz[chunk]
            kept.append(chunk[np.all((xyz >= region[0]) & (xyz <= region[1]), axis=1)])
        sel = np.concatenate(kept)
    # Match the displayed cloud: when ground is hidden, the lasso must NOT touch those
    # hidden points — otherwise an add-lasso would pull invisible ground into the object.
    # Dropped points stay selectable on purpose: they are painted near-black in the
    # viewer so they can be re-registered by the lasso — accepting a selection that
    # covers them un-drops them (brings them back into an instance).
    if session.ground_mask is not None and len(sel):
        sel = sel[~session.ground_mask[sel]]
    if len(sel) == 0:
        return mask
    for start in range(0, len(sel), 250_000):
        chunk = sel[start : start + 250_000]
        inside = _project_points_mask(
            session.xyz[chunk], centroid, poly, vp, width, height
        )
        mask[chunk[inside]] = True
    return mask


@app.post("/api/refine_selection/<session_id>")
@background_operation
def refine_selection(session_id: str) -> RouteResponse:
    """Add or subtract a 3D lasso from the current pending_point_mask (label edit mode)."""
    session = sessions.get(session_id)
    data = request.get_json(silent=True) or {}
    # The HTTP client retries timed-out requests with the same sequence number.
    # Hold the per-session lock until the response is complete: a retry then waits
    # for and receives the completed result instead of observing a half-written mask.
    with session._lasso_lock:
        return _refine_selection_locked(session_id, session, data)


def _completed_lasso_response(session: Any, req_seq: Any) -> dict[str, Any] | None:
    """Return the authoritative result for a duplicate/stale lasso, if any."""
    if req_seq is None or req_seq > session._lasso_seq:
        return None
    if session._lasso_response is not None:
        result = dict(session._lasso_response)
    else:
        result = {
            "n_points": int(session.pending_point_mask.sum())
            if session.pending_point_mask is not None
            else 0,
            "pending_idx": _pending_idx_b64(session),
            "seq": session._lasso_seq,
        }
    result["retry"] = req_seq == session._lasso_seq
    return result


def _store_lasso_response(session: Any, result: dict[str, Any]) -> Response:
    if result["seq"] is not None:
        session._lasso_seq = result["seq"]
        session._lasso_response = dict(result)
    return jsonify(result)


def _refine_selection_locked(session_id: str, session: Any, data: Any) -> RouteResponse:
    mode = data.get("mode", "subtract")  # "add" | "add_unclaimed" | "subtract"
    if mode not in {"add", "add_unclaimed", "subtract"}:
        return jsonify({"error": "Invalid refine mode"}), 400
    try:
        region = _region_bounds(data, session)
    except (TypeError, ValueError):
        return jsonify(error="Invalid editing region"), 400
    req_seq = data.get("req_seq")
    completed = _completed_lasso_response(session, req_seq)
    if completed is not None:
        print(
            f"[{_ts()}] REFINE  duplicate/stale  session={session_id}  "
            f"req_seq={req_seq}  authoritative_seq={completed['seq']}"
        )
        return jsonify(completed)
    # Reseed the pending mask from the instance the client is actually editing when
    # it doesn't already own the pending mask. Without this a stale pending (e.g. a
    # previous instance's mask, left by an out-of-order /api/load_label over a laggy
    # tunnel) would make this refine — and the cyan it returns — act on the WRONG
    # object while the bounding box (keyed by instance_id) stays on the right one.
    edit_id = data.get("instance_id")
    if edit_id is not None and edit_id in session._pending_edits:
        # Restore this instance's own staged refinement even if a delayed
        # load_label for another object replaced the shared viewer pending slot.
        session.pending_point_mask = session._pending_edits[edit_id].copy()
        session._pending_owner = edit_id
    elif edit_id is not None and session._pending_owner != edit_id:
        lbl = session.labels.get(edit_id)
        if lbl is not None:
            print(
                f"[{_ts()}] REFINE  reseed  pending owner {session._pending_owner} → editing {edit_id}"
            )
            session.pending_point_mask = lbl.point_mask.copy()
            session._pending_owner = edit_id
    if session.pending_point_mask is None:
        return jsonify({"error": "No pending selection to refine"}), 400
    _snapshot_pending(session)
    poly, vp = data.get("polygon"), data.get("vp")
    t0 = time.time()

    if poly and vp:
        # Full-resolution: project every point (subtract only needs the current
        # pending points → fast) through the client camera + polygon.
        cand = np.where(session.pending_point_mask)[0] if mode == "subtract" else None
        if cand is None:
            lasso_mask = _lasso_full_mask(
                session, poly, vp, data.get("width"), data.get("height"), region=region
            )
        else:
            lasso_mask = _lasso_full_mask(
                session,
                poly,
                vp,
                data.get("width"),
                data.get("height"),
                candidates=cand,
                region=region,
            )
        print(
            f"[{_ts()}] REFINE  {mode}  session={session_id}  full-res  n_in_lasso={int(lasso_mask.sum())}"
        )
    else:
        # Legacy subsample-index path (kept for compatibility).
        sub_indices = data.get("indices", [])
        print(
            f"[{_ts()}] REFINE  {mode}  session={session_id}  n_lasso={len(sub_indices)}  (subsample)"
        )
        idx = _subsample_idx(session)
        visible_count = session.n_points - (
            int(session.ground_mask.sum()) if session.ground_mask is not None else 0
        )
        if len(idx) != visible_count:
            return jsonify(
                error="Full-resolution polygon and camera are required when the 3D display is sampled"
            ), 400
        lasso_mask = np.zeros(session.n_points, dtype=bool)
        if sub_indices:
            arr = np.array(sub_indices, dtype=np.intp)
            arr = arr[
                (arr >= 0) & (arr < len(idx))
            ]  # drop stale/out-of-range client indices
            lasso_mask[idx[arr]] = True

    if region is not None:
        selected = np.flatnonzero(lasso_mask)
        xyz = session.xyz[selected]
        lasso_mask[
            selected[~np.all((xyz >= region[0]) & (xyz <= region[1]), axis=1)]
        ] = False
    projected_at = time.time()
    report_operation("Updating selected points and protecting other objects")
    if mode in {"add", "add_unclaimed"}:
        if mode == "add_unclaimed":
            # A point is free when no *other* accepted instance owns it. Exclude
            # dropped points as well. The edited instance's existing points remain
            # eligible, making repeated/overlapping lassos idempotent.
            lasso_mask = _without_other_owners(session, lasso_mask, edit_id)
            if session.drop_mask is not None:
                selected = np.flatnonzero(lasso_mask)
                lasso_mask[selected[session.drop_mask[selected]]] = False
        session.pending_point_mask = session.pending_point_mask | lasso_mask
    else:
        session.pending_point_mask = session.pending_point_mask & ~lasso_mask

    if data.get("protect_existing"):
        session.pending_point_mask = _without_other_owners(
            session, session.pending_point_mask, edit_id
        )
    session.pending_point_mask = _protect_other_classes(
        session, session.pending_point_mask, data
    )
    if edit_id is not None:
        session._pending_edits[edit_id] = session.pending_point_mask.copy()

    # 2D BEV mask is now stale — accept must use pending_point_mask directly

    n_pts = int(session.pending_point_mask.sum())
    print(f"[{_ts()}] REFINE  done  n_points={n_pts:,}  ({time.time()-t0:.3f}s)")
    bounds = _mask_bounds(session, session.pending_point_mask)
    protected_at = time.time()
    pending_idx = _pending_idx_b64(session)
    timings = {
        "selection_ms": round(1000 * (projected_at - t0), 1),
        "update_ms": round(1000 * (protected_at - projected_at), 1),
        "preview_ms": round(1000 * (time.time() - protected_at), 1),
    }
    print(f"[{_ts()}] REFINE timing session={session_id} {timings}")
    result = {
        "n_points": n_pts,
        "pending_idx": pending_idx,
        "seq": req_seq,
        "timings_ms": timings,
        "pending_steps": len(session._pending_history),
        **bounds,
    }
    return _store_lasso_response(session, result)


def _without_other_owners(session: Any, mask: Any, editing_id: Any = None) -> Any:
    """Protect all accepted instances except the one being edited."""
    result = mask.copy()
    selected = np.flatnonzero(mask)
    allowed = np.ones(len(selected), dtype=bool)
    for iid, label in session.labels.items():
        if iid != editing_id:
            allowed &= ~label.point_mask[selected]
    result[selected[~allowed]] = False
    return result


def _protect_other_classes(session: Any, mask: Any, body: Any) -> Any:
    """Retain unowned points and the chosen class, regardless of instance ID."""
    if not body.get("protect_other_classes"):
        return mask
    reg = _registry_for(body.get("save_dir"))
    target = reg.canonical(body.get("class"))
    result = mask.copy()
    selected = np.flatnonzero(mask)
    allowed = np.ones(len(selected), dtype=bool)
    for label in session.labels.values():
        if reg.canonical(label.class_name) != target:
            allowed &= ~label.point_mask[selected]
    result[selected[~allowed]] = False
    return result


@app.post("/api/select_points/<session_id>")
@background_operation
def select_points(session_id: str) -> RouteResponse:
    """Project the client camera/polygon over every editable source point."""
    session = sessions.get(session_id)
    data = request.get_json(silent=True) or {}
    with session._lasso_lock:
        return _select_points_locked(session_id, session, data)


def _select_points_locked(session_id: str, session: Any, data: Any) -> RouteResponse:
    try:
        region = _region_bounds(data, session)
    except (TypeError, ValueError):
        return jsonify(error="Invalid editing region"), 400
    req_seq = data.get("req_seq")
    completed = _completed_lasso_response(session, req_seq)
    if completed is not None:
        print(
            f"[{_ts()}] SELECT3D duplicate/stale  session={session_id}  "
            f"req_seq={req_seq}  authoritative_seq={completed['seq']}"
        )
        return jsonify(completed)
    poly, vp = data.get("polygon"), data.get("vp")
    t0 = time.time()

    if poly and vp:
        # Full-resolution projection, independently of the viewer display limit.
        pt_mask = _lasso_full_mask(
            session, poly, vp, data.get("width"), data.get("height"), region=region
        )
        print(
            f"[{_ts()}] SELECT3D full-res  session={session_id}  n_selected={int(pt_mask.sum())}"
        )
    else:
        sub_indices = data.get("indices", [])
        print(
            f"[{_ts()}] SELECT3D start  session={session_id}  n_selected={len(sub_indices)}  (subsample)"
        )
        idx = _subsample_idx(session)
        visible_count = session.n_points - (
            int(session.ground_mask.sum()) if session.ground_mask is not None else 0
        )
        if len(idx) != visible_count:
            return jsonify(
                error="Full-resolution polygon and camera are required when the 3D display is sampled"
            ), 400
        pt_mask = np.zeros(session.n_points, dtype=bool)
        if sub_indices:
            arr = np.array(sub_indices, dtype=np.intp)
            arr = arr[
                (arr >= 0) & (arr < len(idx))
            ]  # drop stale/out-of-range client indices
            pt_mask[idx[arr]] = True

    if region is not None:
        selected = np.flatnonzero(pt_mask)
        xyz = session.xyz[selected]
        pt_mask[selected[~np.all((xyz >= region[0]) & (xyz <= region[1]), axis=1)]] = (
            False
        )
    if data.get("protect_existing"):
        pt_mask = _without_other_owners(session, pt_mask)
    pt_mask = _protect_other_classes(session, pt_mask, data)
    _snapshot_pending(session)
    session.pending_point_mask = pt_mask
    session._pending_owner = None  # brand-new selection — not tied to a label

    n_pts = int(pt_mask.sum())
    print(f"[{_ts()}] SELECT3D done   n_points={n_pts:,}  ({time.time()-t0:.3f}s)")
    result = {
        "n_points": n_pts,
        "pending_idx": _pending_idx_b64(session),
        "seq": req_seq,
        "pending_steps": len(session._pending_history),
    }
    return _store_lasso_response(session, result)


# -----------------------------------------------------------------------
# Auto-save labels to disk
# -----------------------------------------------------------------------


def _autosave_labels(session: Any) -> None:
    """Write <save folder>/autosave/{stem}_labels.json after every edit.

    A safety net for labels made from scratch; never written next to the
    source tile (that folder may be read-only or someone else's). Skipped when
    editing an imported field: the saved curated tile holds those edits.
    Disabled for the session after the first failure, to keep the log quiet."""
    import json
    import datetime

    if getattr(session, "_autosave_disabled", False):
        return
    if session.source_dimension:
        return

    stem = Path(session.filename).stem
    folder = Path(getattr(session, "save_dir", None) or save_dir()) / "autosave"

    try:
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / f"{stem}_labels.json"
        # Point indices always address original source rows.
        payload = {
            "filename": session.filename,
            "source_path": session.source_path,
            "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "n_points_total": int(session.n_points),
            "labels": [
                {
                    "instance_id": inst_id,
                    "class": lbl.class_name,
                    "color": lbl.color,
                    "n_points": int(lbl.point_mask.sum()),
                    "point_indices": lbl.point_mask.nonzero()[0].tolist(),
                }
                for inst_id, lbl in list(session.labels.items())
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"[{_ts()}] AUTOSAVE {out_path}  ({len(payload['labels'])} labels)")
    except OSError as exc:
        session._autosave_disabled = True  # folder not writable — don't retry/spam
        print(
            f"[{_ts()}] AUTOSAVE disabled for this session (dir not writable: {exc}). "
            "Use 'Save tile' to keep your work."
        )


# -----------------------------------------------------------------------
# Accept label
# -----------------------------------------------------------------------


@app.post("/api/label/<session_id>")
@background_operation
def accept_label(session_id: str) -> RouteResponse:
    session = sessions.get(session_id)
    # Commit only after any timed-out/in-flight lasso has finished updating the
    # pending mask. This prevents accepting the pre-lasso mask and then having the
    # late request recreate pending state behind the committed label.
    with session._lasso_lock:
        return _accept_label_locked(session_id, session)


def _accept_label_locked(session_id: str, session: Any) -> RouteResponse:
    if session.pending_point_mask is None:
        return jsonify({"error": "No pending selection"}), 400

    body = request.get_json(silent=True) or {}
    class_name = (
        _registry_for(body.get("save_dir")).canonical(body.get("class")) or "object"
    )
    instance_id = body.get("instance_id")  # set when editing an existing label
    session._pending_history.clear()  # the selection is committed as one undo step
    print(
        f"[{_ts()}] LABEL   accept  session={session_id}  class={class_name!r}  editing={instance_id}"
    )

    if instance_id is not None:
        # Edit mode: update label in-place — same color, same instance_id
        label = session.labels.get(instance_id)
        if label is None:
            return jsonify({"error": "Label not found"}), 404
        # Prefer this instance's staged refinement. A delayed load_label for another
        # object may own the shared pending slot, but must never affect this commit.
        edit_mask = session._pending_edits.pop(instance_id, None)
        if edit_mask is None and session._pending_owner == instance_id:
            edit_mask = session.pending_point_mask
        if edit_mask is None:
            # No successful refinement reached the server: a class-only Accept is
            # safe, whereas consuming another instance's pending mask is not.
            edit_mask = label.point_mask
        elif session._pending_owner != instance_id:
            print(
                f"[{_ts()}] LABEL   recover  instance={instance_id} from instance-scoped "
                f"edit while shared pending owner={session._pending_owner}"
            )
        if body.get("protect_existing"):
            edit_mask = _without_other_owners(session, edit_mask, instance_id)
        # Points the accepted selection covers are annotated now — un-drop them
        # so a point is never both dropped and part of an instance.
        undropped = _undrop_mask(session, edit_mask)
        _push_undo(
            session_id, restore={instance_id: _cap_label(label)}, redrop=undropped
        )  # undo = pre-edit mask + re-drop
        label.class_name = class_name
        label.point_mask = edit_mask.copy()
        session.touched.add(instance_id)
        # Any other staged mask was derived from the pre-commit ownership state.
        # Reusing it later can resurrect points changed while editing this object.
        session._pending_edits.clear()
        session._pending_history.clear()
        session.pending_point_mask = None
        session._pending_owner = None
        n_pts = int(label.point_mask.sum())
        idx_sub = _subsample_idx(session)
        label_pts_sub = np.where(label.point_mask[idx_sub])[0].astype(np.uint32)
        print(f"[{_ts()}] LABEL   updated  instance={instance_id}  n_points={n_pts:,}")
        _autosave_labels(session)
        return jsonify(
            {
                "instance_id": instance_id,
                "class": class_name,
                "color": label.color,
                "n_points": n_pts,
                "point_indices": base64.b64encode(label_pts_sub.tobytes()).decode(),
                **_mask_bounds(session, label.point_mask),
            }
        )

    if body.get("protect_existing") and session.pending_point_mask is not None:
        session.pending_point_mask = _without_other_owners(
            session, session.pending_point_mask
        )
        if not session.pending_point_mask.any():
            return jsonify(
                {"error": "No free points selected. Existing objects are protected."}
            ), 400
    color = [128, 128, 128]  # replaced below, once the object ID is known
    from .session import Label as _Label

    inst_id = session._next_id
    session._next_id += 1
    session.labels[inst_id] = _Label(
        class_name=class_name,
        point_mask=session.pending_point_mask.copy(),
        color=color,
    )
    session.pending_point_mask = None
    session._pending_owner = None
    color = object_color(inst_id)  # every object its own colour
    session.labels[inst_id].color = color
    session.touched.add(inst_id)

    # Un-drop points the new instance covers (see _undrop_mask).
    undropped = _undrop_mask(session, session.labels[inst_id].point_mask)
    _push_undo(
        session_id, delete=[inst_id], redrop=undropped
    )  # undo = remove label + re-drop
    n_pts = int(session.labels[inst_id].point_mask.sum())
    idx_sub = _subsample_idx(session)
    label_pts_sub = np.where(session.labels[inst_id].point_mask[idx_sub])[0].astype(
        np.uint32
    )
    print(f"[{_ts()}] LABEL   accepted  instance={inst_id}  n_points={n_pts:,}")
    _autosave_labels(session)
    return jsonify(
        {
            "instance_id": inst_id,
            "class": class_name,
            "color": color,
            "n_points": n_pts,
            "point_indices": base64.b64encode(label_pts_sub.tobytes()).decode(),
            **_mask_bounds(session, session.labels[inst_id].point_mask),
        }
    )


@app.delete("/api/label/<session_id>/<int:instance_id>")
def delete_label(session_id: str, instance_id: int) -> RouteResponse:
    print(f"[{_ts()}] LABEL   delete  session={session_id}  instance={instance_id}")
    session = sessions.get(session_id)
    label = session.labels.get(instance_id)
    if label is not None:
        _push_undo(
            session_id, restore={instance_id: _cap_label(label)}
        )  # undo = re-add it
    session.remove_label(instance_id)
    session._pending_edits.clear()
    session._pending_history.clear()
    _autosave_labels(session)
    return jsonify({"ok": True, "instance_id": instance_id})


@app.post("/api/undo/<session_id>")
def undo(session_id: str) -> RouteResponse:
    """Revert the last committed mutation; push its inverse onto the redo stack."""
    session = sessions.get(session_id)
    st = _undo_stacks.get(session_id) or []
    if not st:
        return jsonify(
            {
                "undone": False,
                "labels": session.label_summary(),
                "can_undo": False,
                "can_redo": bool(_redo_stacks.get(session_id)),
            }
        )
    inverse = _apply_history_entry(session, st.pop())
    _redo_stacks.setdefault(session_id, []).append(inverse)
    _autosave_labels(session)
    print(f"[{_ts()}] UNDO    session={session_id}  undo_left={len(st)}")
    return jsonify(
        {
            "undone": True,
            "labels": session.label_summary(),
            "can_undo": bool(st),
            "can_redo": True,
        }
    )


@app.post("/api/redo/<session_id>")
def redo(session_id: str) -> RouteResponse:
    """Re-apply the last undone mutation; push its inverse back onto the undo stack."""
    session = sessions.get(session_id)
    st = _redo_stacks.get(session_id) or []
    if not st:
        return jsonify(
            {
                "redone": False,
                "labels": session.label_summary(),
                "can_undo": bool(_undo_stacks.get(session_id)),
                "can_redo": False,
            }
        )
    inverse = _apply_history_entry(session, st.pop())
    _undo_stacks.setdefault(session_id, []).append(inverse)
    _autosave_labels(session)
    print(f"[{_ts()}] REDO    session={session_id}  redo_left={len(st)}")
    return jsonify(
        {
            "redone": True,
            "labels": session.label_summary(),
            "can_undo": True,
            "can_redo": bool(st),
        }
    )


@app.post("/api/pending_undo/<session_id>")
def pending_undo(session_id: str) -> RouteResponse:
    """Step back one change of the open (uncommitted) selection: the last lasso,
    ground/outlier filter or new selection. Committed objects are untouched."""
    session = sessions.get(session_id)
    with session._lasso_lock:
        hist = session._pending_history
        if not hist:
            return jsonify({"undone": False, "pending_steps": 0})
        owner, packed = hist.pop()
        mask = (
            None
            if packed is None
            else np.unpackbits(packed, count=session.n_points).astype(bool)
        )
        session.pending_point_mask = mask
        session._pending_owner = owner
        if owner is not None:
            if mask is None:
                session._pending_edits.pop(owner, None)
            else:
                session._pending_edits[owner] = mask.copy()
        session._lasso_response = None
        n_pts = int(mask.sum()) if mask is not None else 0
        print(
            f"[{_ts()}] PENDUNDO session={session_id}  owner={owner}  n_points={n_pts:,}  steps_left={len(hist)}"
        )
        result = {
            "undone": True,
            "n_points": n_pts,
            "instance_id": owner,
            "pending_idx": _pending_idx_b64(session) if mask is not None else "",
            "pending_steps": len(hist),
        }
        if mask is not None:
            result.update(_mask_bounds(session, mask))
        return jsonify(result)


@app.get("/api/labels/<session_id>")
def list_labels(session_id: str) -> RouteResponse:
    session = sessions.get(session_id)
    return jsonify(session.label_summary())


@app.post("/api/load_labels/<session_id>")
def load_labels(session_id: str) -> RouteResponse:
    """Restore accepted labels from a previously-saved *_labels.json file."""
    import json as _json

    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    path = body.get("path", "").strip()
    if not path:
        return jsonify({"error": "path required"}), 400
    p = Path(path).expanduser()
    if not p.exists():
        return jsonify({"error": f"Not found: {p}"}), 404
    try:
        data = _json.loads(p.read_text())
    except Exception as exc:
        return jsonify({"error": f"Cannot parse JSON: {exc}"}), 400

    n_total = data.get("n_points_total")
    expected = session.n_points
    if n_total is not None and n_total != expected:
        return jsonify(
            {
                "error": f"Point count mismatch: file has {n_total:,}, session has {expected:,}"
            }
        ), 400

    # Saved indices already address original rows, including legacy JSON exports.
    from .session import Label as _Label

    reg = _registry_for(body.get("save_dir"))
    session.labels.clear()
    session.touched.clear()
    session._next_id = 1
    session.pending_point_mask = None
    session._pending_owner = None
    session._pending_history.clear()
    loaded = []
    for lbl_data in data.get("labels", []):
        cname = reg.canonical(lbl_data.get("class")) or "object"
        inst_id = int(lbl_data["instance_id"])
        indices = lbl_data.get("point_indices", [])
        point_mask = np.zeros(session.n_points, dtype=bool)
        if indices:
            arr = np.array(indices, dtype=np.intp)
            valid = arr[(arr >= 0) & (arr < session.n_points)]
            point_mask[valid] = True
        color = object_color(inst_id)
        session.labels[inst_id] = _Label(
            class_name=cname, point_mask=point_mask, color=color
        )
        session._next_id = max(session._next_id, inst_id + 1)
        loaded.append(
            {
                "instance_id": inst_id,
                "class": cname,
                "color": color,
                "n_points": int(point_mask.sum()),
            }
        )
    _class_map(session, body.get("save_dir"))  # register any new class names
    print(f"[{_ts()}] LOADLABELS  {len(loaded)} labels from {p}  session={session_id}")
    return jsonify({"loaded": len(loaded), "labels": loaded})


@app.post("/api/remove_outliers/<session_id>/<int:instance_id>")
def remove_outliers(session_id: str, instance_id: int) -> RouteResponse:
    """Statistical outlier removal on an accepted label using KDTree nearest-neighbour distances."""
    session = sessions.get(session_id)
    label = session.labels.get(instance_id)
    if label is None:
        return jsonify({"error": "Label not found"}), 404

    body = request.get_json(silent=True) or {}
    nb_neighbors = int(body.get("nb_neighbors", 20))
    std_ratio = float(body.get("std_ratio", 2.0))
    preview = bool(body.get("preview", False))

    indices = label.point_mask.nonzero()[0]
    n_before = len(indices)
    if n_before < nb_neighbors + 1:
        return jsonify({"n_points": n_before, "n_removed": 0, "preview": preview})

    print(
        f"[{_ts()}] OUTLIER start  session={session_id}  instance={instance_id}  n={n_before}  nb={nb_neighbors}  std={std_ratio}"
    )
    t0 = time.time()

    try:
        from scipy.spatial import KDTree as _KDTree
    except ImportError:
        return jsonify(
            {"error": "scipy not installed — outlier removal unavailable"}
        ), 500

    xyz_sub = session.xyz[indices]
    tree = _KDTree(xyz_sub)
    distances, _ = tree.query(xyz_sub, k=nb_neighbors + 1)
    mean_dist = distances[:, 1:].mean(axis=1)  # exclude self (index 0)
    mu, sigma = float(mean_dist.mean()), float(mean_dist.std())
    keep = mean_dist < (mu + std_ratio * sigma)

    new_mask = np.zeros(session.n_points, dtype=bool)
    new_mask[indices[keep]] = True
    n_removed = int((~keep).sum())
    n_after = int(keep.sum())

    if preview:
        # Don't commit — stage the cleaned mask as a pending selection so the user
        # accepts/discards it via the normal flow (Accept commits to this label).
        if session._pending_owner != instance_id:
            session._pending_history.clear()
        _snapshot_pending(session)
        session.pending_point_mask = new_mask
        session._pending_owner = instance_id
        idx_sub = _subsample_idx(session)
        centroid = (
            session.xyz_centroid
            if session.xyz_centroid is not None
            else session.xyz.mean(axis=0)
        )
        kept_pts = session.xyz[new_mask]
        if len(kept_pts):
            center_rel = (kept_pts.mean(axis=0) - centroid).tolist()
            max_dim = float((kept_pts.max(axis=0) - kept_pts.min(axis=0)).max())
        else:
            center_rel, max_dim = [0.0, 0.0, 0.0], 1.0
        print(
            f"[{_ts()}] OUTLIER preview  would-remove={n_removed}  remaining={n_after}  ({time.time()-t0:.2f}s)"
        )
        return jsonify(
            {
                "n_points": n_after,
                "n_removed": n_removed,
                "preview": True,
                "pending_steps": len(session._pending_history),
                "pending_idx": _pending_idx_b64(session, idx_sub),
                "center": center_rel,
                "max_dim": max_dim,
                **_mask_bounds(session, new_mask, kept_pts),
            }
        )

    label.point_mask = new_mask
    print(
        f"[{_ts()}] OUTLIER done   removed={n_removed}  remaining={n_after}  ({time.time()-t0:.2f}s)"
    )
    _autosave_labels(session)
    return jsonify({"n_points": n_after, "n_removed": n_removed})


# -----------------------------------------------------------------------
# Import per-point instance IDs from a LAS dimension as editable labels
# -----------------------------------------------------------------------

# Standard LAS dimensions worth offering alongside the file's extra dimensions.
_STD_INSTANCE_DIMS = ("point_source_id", "classification", "user_data")


def _candidate_dimensions(raw: Any) -> Any:
    """Return integer-valued dimension names from a laspy LasData (extra dims first)."""
    if raw is None or not hasattr(raw, "point_format"):
        return []
    pf = raw.point_format
    names = list(getattr(pf, "extra_dimension_names", []))
    all_names = set(pf.dimension_names)
    for std in _STD_INSTANCE_DIMS:
        if std in all_names and std not in names:
            names.append(std)
    return names


# Extra fields with such a name hold labels, also when a tile has none yet.
_LABEL_FIELD = re.compile(
    r"instance|object|segment|semantic|class|categor|label|(^|_)ids?$", re.IGNORECASE
)


def _ignore_values(values: Any) -> Any:
    """Decode the signed -1 or unsigned all-bits-one ignore sentinel."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.unsignedinteger):
        return values == np.iinfo(values.dtype).max
    return values == -1


@app.get("/api/dimensions/<session_id>")
def list_dimensions(session_id: str) -> RouteResponse:
    """List dimensions that look like per-point instance/segment IDs.

    Cached per session (the file's fields do not change while it is open), and
    integer fields are counted with a bincount instead of a full sort, so large
    tiles answer well within the client's request timeout."""
    session = sessions.get(session_id)
    cached = getattr(session, "_dimension_cache", None)
    if cached is not None:
        return jsonify({"dimensions": cached})
    out = []
    for name in _candidate_dimensions(session.raw):
        try:
            arr = np.asarray(session.raw[name])
        except Exception:
            continue
        if not np.issubdtype(arr.dtype, np.number):
            continue
        u = _distinct_values(arr)
        n_unique = int(len(u))
        # Skip continuous-looking fields, and fields with one value for every point
        # unless the name says it is a label field (a tile without objects yet).
        empty_label_field = (
            name not in _STD_INSTANCE_DIMS
            and np.issubdtype(arr.dtype, np.integer)
            and _LABEL_FIELD.search(name) is not None
        )
        if n_unique > 100_000 or (n_unique < 2 and not empty_label_field):
            continue
        n_instances = int(np.count_nonzero((u != 0) & ~_ignore_values(u)))
        out.append(
            {
                "name": name,
                "dtype": str(arr.dtype),
                "n_unique": n_unique,
                "n_instances": n_instances,
            }
        )
    session._dimension_cache = out
    return jsonify({"dimensions": out})


def _distinct_values(arr: np.ndarray) -> np.ndarray:
    """Sorted distinct values of a numeric field, like ``np.unique``.

    Integer fields use a bincount over their value range (a large tile takes ~1 s
    instead of a full sort). An all-bits-one or -1 ignore sentinel is counted
    separately so it does not stretch that range."""
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.integer):
        return np.unique(arr)
    sentinel = (
        np.iinfo(arr.dtype).max if np.issubdtype(arr.dtype, np.unsignedinteger) else -1
    )
    is_sentinel = arr == sentinel
    has_sentinel = bool(is_sentinel.any())
    rest = arr[~is_sentinel] if has_sentinel else arr
    if rest.size == 0:
        return np.asarray([sentinel], dtype=arr.dtype)
    low, high = int(rest.min()), int(rest.max())
    if high - low > 50_000_000:
        return np.unique(arr)
    present = np.flatnonzero(np.bincount(rest.astype(np.int64, copy=False) - low)) + low
    values = present.astype(arr.dtype)
    if has_sentinel:
        values = np.unique(np.append(values, np.asarray(sentinel, dtype=arr.dtype)))
    return values


@app.post("/api/load_dimension/<session_id>")
@background_operation
def load_dimension(session_id: str) -> RouteResponse:
    """Turn each distinct non-zero value of a LAS dimension into a labeled instance."""
    from .session import Label as _Label

    session = sessions.get(session_id)
    if session.raw is None or not hasattr(session.raw, "point_format"):
        return jsonify({"error": "This file has no LAS dimensions"}), 400

    body = request.get_json(silent=True) or {}
    dim = body.get("dimension", "").strip()
    if not dim:
        return jsonify({"error": "dimension required"}), 400

    try:
        vals = np.asarray(session.raw[dim])
    except Exception:
        return jsonify({"error": f"Unknown dimension: {dim}"}), 400

    if vals.shape[0] != session.n_points:
        return jsonify({"error": "Dimension length does not match point count"}), 400

    ignored = _ignore_values(vals)
    vals = (np.rint(vals) if np.issubdtype(vals.dtype, np.floating) else vals).astype(
        np.int64
    )

    # Class of each imported instance: the most common non-zero value of the class
    # dim (default Segmentation) over its points, named via the shared class list.
    # IDs the list doesn't know yet are added as "class_<id>" (rename them later).
    reg = _registry_for(body.get("save_dir"))
    # class_dim: the field holding each object's class. Missing → "Segmentation";
    # an empty string means "no class field" (objects are named "object").
    # class_dim_fallback: read when this tile does not have the class_dim field.
    class_dim = body.get("class_dim")
    class_dim = "Segmentation" if class_dim is None else str(class_dim).strip()
    if class_dim and class_dim not in set(session.raw.point_format.dimension_names):
        class_dim = str(body.get("class_dim_fallback") or class_dim).strip()
    class_vals = None
    if (
        class_dim
        and class_dim != dim
        and class_dim in set(session.raw.point_format.dimension_names)
    ):
        class_vals = np.asarray(session.raw[class_dim])
        if class_vals.shape[0] != session.n_points:
            class_vals = None
        else:
            class_ignore = _ignore_values(class_vals)
            if (
                np.issubdtype(class_vals.dtype, np.unsignedinteger)
                and class_ignore.any()
            ):
                reg.discard_auto_ignore(int(np.iinfo(class_vals.dtype).max))
            ignored |= class_ignore
            class_vals = np.rint(class_vals).astype(np.int64)
            class_vals[class_ignore] = -1

    def _instance_class(point_idx: Any) -> str:
        if class_vals is None:
            return "object"
        cv = class_vals[point_idx]
        cv = cv[cv > 0]
        if cv.size == 0:
            return "object"
        ids, counts = np.unique(cv, return_counts=True)
        cid = int(ids[np.argmax(counts)])
        name = reg.name_for(cid)
        if name is None:
            reg.add(f"class_{cid}", class_id=cid)
            name = reg.name_for(cid) or f"class_{cid}"
        return name

    vals[ignored] = -1

    # Build every instance mask in a single O(n log n) pass.  The old code did one
    # full-array comparison (vals == v) per instance — O(k·n) — which was the
    # ~20 s bottleneck on tiles with many instances.  Sort once, then each value's
    # points are a contiguous slice of the sort order.
    order = np.argsort(vals, kind="stable")
    vals_sorted = vals[order]
    starts = np.flatnonzero(
        np.concatenate(([True], vals_sorted[1:] != vals_sorted[:-1]))
    )
    group_vals = vals_sorted[starts]
    group_ends = np.concatenate((starts[1:], [len(vals_sorted)]))

    n_dropped = int((group_vals == -1).sum())
    n_inst = int(((group_vals != 0) & (group_vals != -1)).sum())
    print(
        f"[{_ts()}] LOADDIM  session={session_id}  dim={dim!r}  instances={n_inst}  dropped-groups={n_dropped}"
    )

    session.labels.clear()
    session._next_id = 1
    session.source_dimension = dim
    session._pending_edits.clear()
    session._pending_history.clear()
    session.pending_point_mask = None
    session._pending_owner = None

    # Handle -1 values as dropped points
    session.drop_mask = None
    for gv, gs, ge in zip(group_vals, starts, group_ends):
        if int(gv) == -1:
            if session.drop_mask is None:
                session.drop_mask = np.zeros(session.n_points, dtype=bool)
            session.drop_mask[order[gs:ge]] = True
            break

    loaded = []
    session.touched.clear()
    for gv, gs, ge in zip(group_vals, starts, group_ends):
        inst_id = int(gv)
        if inst_id == 0 or inst_id == -1:  # 0 = background, -1 = dropped
            continue
        mask = np.zeros(session.n_points, dtype=bool)
        mask[order[gs:ge]] = True
        cname = _instance_class(order[gs:ge])
        color = object_color(inst_id)
        session.labels[inst_id] = _Label(class_name=cname, point_mask=mask, color=color)
        session._next_id = max(session._next_id, inst_id + 1)
        loaded.append(
            {
                "instance_id": inst_id,
                "class": cname,
                "color": color,
                "n_points": int(ge - gs),
            }
        )
    _class_map(session, body.get("save_dir"))  # register any new class names
    n_dropped_pts = int(session.drop_mask.sum()) if session.drop_mask is not None else 0
    return jsonify(
        {
            "loaded": len(loaded),
            "labels": loaded,
            "dimension": dim,
            "class_dim": class_dim if class_vals is not None else None,
            "n_dropped": n_dropped_pts,
            "n_ignored": n_dropped_pts,
        }
    )


# -----------------------------------------------------------------------
# Shared class list (classes.json in the save folder)
# -----------------------------------------------------------------------


def _registry_for(save_dir: Any = None) -> ClassRegistry:
    """Class list for a save folder (falls back to SAVE_DIR)."""
    return get_registry((save_dir or "").strip() or None)


def _class_map(session: Any, save_dir: Any = None) -> dict[str, Any]:
    """name → class ID from the shared list; class names not in it yet are added."""
    reg = _registry_for(save_dir)
    names = {lbl.class_name for lbl in list(session.labels.values())}
    if names:
        reg.add_many(sorted(names))
    return reg.mapping()


def _classes_payload(reg: Any) -> dict[str, Any]:
    return {"path": str(reg.path), "classes": reg.classes()}


@app.get("/api/classes")
def list_classes() -> RouteResponse:
    """The shared class list for ?save_dir=… (or the default location)."""
    try:
        reg = _registry_for(request.args.get("save_dir"))
        return jsonify(_classes_payload(reg))
    except Exception as exc:
        return jsonify({"error": f"Cannot read class list: {exc}"}), 500


@app.post("/api/classes")
def add_classes() -> RouteResponse:
    """Add class names to the shared list. body: {save_dir?, names: [str]}"""
    body = request.get_json(silent=True) or {}
    names = [n for n in (body.get("names") or []) if normalize_class_name(n)]
    if not names:
        return jsonify({"error": "names required"}), 400
    try:
        reg = _registry_for(body.get("save_dir"))
        reg.add_many(names)
        return jsonify(_classes_payload(reg))
    except Exception as exc:
        return jsonify({"error": f"Cannot update class list: {exc}"}), 500


@app.post("/api/classes/rename")
def rename_class() -> RouteResponse:
    """Rename a class, keeping its ID. body: {save_dir?, id, name, session_id?}

    Labels in the given session that use the old name are renamed too."""
    body = request.get_json(silent=True) or {}
    try:
        class_id = int(body["id"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "id required"}), 400
    reg = _registry_for(body.get("save_dir"))
    try:
        old = reg.rename(class_id, body.get("name", ""))
    except KeyError as exc:
        return jsonify({"error": str(exc.args[0])}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    new = reg.name_for(class_id)
    sid = body.get("session_id")
    if sid and new is not None:
        try:
            session = sessions.get(sid)
        except KeyError:
            session = None
        if session is not None:
            changed = False
            for lbl in list(session.labels.values()):
                if lbl.class_name == old:
                    lbl.class_name = new
                    changed = True
            if changed:
                _autosave_labels(session)
    print(f"[{_ts()}] CLASSES rename  {class_id}: {old!r} → {new!r}  ({reg.path})")
    return jsonify({**_classes_payload(reg), "old": old, "new": new})


# -----------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------


@app.get("/api/save_dir")
def get_save_dir() -> RouteResponse:
    """The default save folder, the data folder and the path to open, to prefill the UI."""
    return jsonify(
        {
            "save_dir": str(save_dir()),
            "save_suffix": save_suffix(),
            "data_dir": str(data_dir()),
            # TILE_LIST (env): a folder, .txt list or tile to prefill the Open box with.
            "open_path": os.environ.get("TILE_LIST", "").strip(),
        }
    )


@app.post("/api/save_to_disk/<session_id>")
def save_to_disk(session_id: str) -> RouteResponse:
    """Write the tile with your labels to the save folder on the server's disk.

    body: { out_dir?: str, stem?: str, suffix?: str, tile_path?: str,
            saved_path?: str, overwrite?: bool,
            dims?: {field: "instance_id"|"class_id"} }
    The file gets the tile's own name plus ``suffix`` (default SAVE_SUFFIX). When
    the save folder is also the folder of the tile (``tile_path``) and that name is
    taken by anything but its earlier saved copy (``saved_path``), it is refused
    (409 "overwrites_original") unless ``overwrite`` is true.
    ``dims``: the fields to write, e.g. {"InstanceId": "instance_id"}; missing
    fields are added as int32. Default: Segmentation ← class IDs, InstanceId ←
    object IDs. Returns the absolute path written.
    """
    session = sessions.get(session_id)
    body = request.get_json(silent=True) or {}
    out_dir = (body.get("out_dir") or "").strip() or str(save_dir())
    # Base name for outputs: the tile's name from the list, also when a saved copy
    # with a suffix was opened.
    stem = (body.get("stem") or "").strip() or Path(session.filename).stem
    t0 = time.time()
    try:
        suffix_name = _suffix_from(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        out = Path(out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        return jsonify({"error": f"Cannot create output folder: {exc}"}), 400

    try:
        # The class list lives in the save folder, so out_dir doubles as its key.
        class_map = _class_map(session, out_dir)
        dim_values = None
        specs = body.get("dims")
        if specs:
            try:
                dim_values = build_dim_values(session, specs, class_map)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        try:
            buf, suffix = export_modified_las(session, dim_values, class_map)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        dest = out / f"{saved_stem(stem, suffix_name)}{suffix}"
        original = Path(body.get("tile_path") or session.source_path or dest)
        own_copy = Path(body.get("saved_path") or original)
        is_own_copy = _same_file(dest, own_copy) and not _same_file(dest, original)
        if (
            not body.get("overwrite")
            and dest.exists()
            and _same_file(original.parent, out)
            and not is_own_copy
        ):
            return jsonify(
                {
                    "error": f"{dest} already exists in the folder of the tile itself",
                    "code": "overwrites_original",
                    "path": str(dest),
                }
            ), 409

        buf.seek(0)
        # Write next to it first: a failed write never damages an existing file.
        part = dest.with_name(f".{dest.name}.part")
        try:
            with open(part, "wb") as fh:
                fh.write(buf.read())
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[{_ts()}] SAVE    FAILED  {exc}")
        return jsonify({"error": str(exc)}), 500

    size_mb = dest.stat().st_size / 1e6
    n_dropped = int(session.drop_mask.sum()) if session.drop_mask is not None else 0
    result = {
        "path": str(dest),
        "size_mb": round(size_mb, 1),
        "n_dropped": n_dropped,
        "classes_path": str(_registry_for(out_dir).path),
    }
    if n_dropped > 0:
        result["drop_classification"] = True
    print(
        f"[{_ts()}] SAVE    {dest}  ({size_mb:.1f} MB, {time.time()-t0:.2f}s)  dropped={n_dropped}"
    )
    return jsonify(result)


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """``pc-labeling [DATA_DIR] [--save-dir DIR] [--port N] [--host H]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="pc-labeling",
        description="Label point clouds in the browser (instance and semantic segmentation).",
    )
    parser.add_argument(
        "data_dir",
        nargs="?",
        help="folder with your point clouds; the file browser starts here "
        "(default: $DATA_DIR or the current folder)",
    )
    parser.add_argument(
        "--save-dir",
        help="where results go (default: $SAVE_DIR or <data_dir>/labels)",
    )
    parser.add_argument("--port", type=int, help="port (default: $PORT or 9090)")
    parser.add_argument(
        "--host",
        help="address to listen on (default: $HOST or 127.0.0.1, this computer only)",
    )
    args = parser.parse_args(argv)
    if args.data_dir:
        os.environ["DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    if args.save_dir:
        os.environ["SAVE_DIR"] = str(Path(args.save_dir).expanduser().resolve())
    from . import operations

    operations.timing_history.path = save_dir() / ".pc_labeling_timings.json"

    port = args.port or int(os.environ.get("PORT", 9090))
    host = args.host or os.environ.get("HOST", "127.0.0.1")
    workers = int(os.environ.get("WORKERS", 1))
    threads = int(os.environ.get("THREADS", 4))
    print(f"[{_ts()}] STARTUP  data: {data_dir()}  results: {save_dir()}")
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host

    def ready() -> None:
        print(
            f"[{_ts()}] READY    open http://{shown}:{port} in your browser", flush=True
        )

    # gunicorn when available (Linux, Docker); Flask's own server otherwise (Windows).
    try:
        from gunicorn.app.base import BaseApplication

        class _App(BaseApplication):
            def load_config(self) -> None:
                self.cfg.set("bind", f"{host}:{port}")
                self.cfg.set("workers", workers)
                self.cfg.set("threads", threads)
                self.cfg.set("worker_class", "gthread")
                self.cfg.set("timeout", 600)  # LAZ decompression can be slow
                self.cfg.set("graceful_timeout", 600)
                self.cfg.set("accesslog", "-")
                # Once the first worker serves requests: the start scripts say to wait for it.
                self.cfg.set(
                    "post_worker_init",
                    lambda worker: ready() if worker.age == 1 else None,
                )

            def load(self) -> Any:
                return app

        _App().run()
    except ImportError:
        ready()
        app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
