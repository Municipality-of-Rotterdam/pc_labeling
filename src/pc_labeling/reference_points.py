"""2D reference locations shown as markers in the 3D view.

A reference file says where objects could or should be (an asset register, an
earlier detection run, a list of places to check). ``PC_REFERENCE_POINTS`` names
the file, in the tiles' coordinate system:

* CSV with ``x`` and ``y`` columns, and optional ``id``, ``label`` and
  ``height_m`` columns;
* GeoJSON (``.geojson`` / ``.json``) with Point or MultiPoint features; ``id``,
  ``label`` and ``height_m`` are read from the properties (``id`` also from the
  feature id).

``PC_REFERENCE_NAME`` names the source in the UI (default "Reference"). The markers
are a hint for where to look; they are never written to the labels.
"""

from __future__ import annotations

import csv
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_NAME = "Reference"
_BASE_RADIUS = 1.5  # m around a marker used to find the ground height
_BASE_QUANTILE = 2  # percentile of z in that disc (robust lowest point)

_lock = threading.Lock()
_cache: dict[str, Any] = {"key": None, "table": None}
_Row = tuple[Any, Any, Any, Any, Any]


def _configured_path() -> str:
    return os.environ.get("PC_REFERENCE_POINTS", "").strip()


def reference_name() -> str | None:
    """Display name of the configured source, or None if none is configured."""
    path = _configured_path()
    if not path or not Path(path).is_file():
        return None
    return os.environ.get("PC_REFERENCE_NAME", "").strip() or DEFAULT_NAME


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _csv_rows(path: str) -> Iterator[_Row]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            yield (
                row.get("x"),
                row.get("y"),
                row.get("id"),
                row.get("label"),
                row.get("height_m"),
            )


def _geojson_rows(path: str) -> Iterator[_Row]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    features = (
        data.get("features", []) if data.get("type") == "FeatureCollection" else [data]
    )
    for feature in features:
        geometry = (feature or {}).get("geometry") or {}
        props = feature.get("properties") or {}
        coords = geometry.get("coordinates")
        if geometry.get("type") == "Point":
            coords = [coords]
        elif geometry.get("type") != "MultiPoint":
            continue
        for point in coords or []:
            if not point or len(point) < 2:
                continue
            yield (
                point[0],
                point[1],
                props.get("id", feature.get("id")),
                props.get("label"),
                props.get("height_m"),
            )


def load_table(path: str | None = None) -> dict[str, Any] | None:
    """Read the reference file once (reloaded when the file changes)."""
    path = path or _configured_path()
    if not path or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    key = (path, stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _cache["key"] == key:
            cached: dict[str, Any] | None = _cache["table"]
            return cached
        rows = (
            _geojson_rows(path)
            if Path(path).suffix.lower() in {".geojson", ".json"}
            else _csv_rows(path)
        )
        xs: list[float] = []
        ys: list[float] = []
        ids: list[str] = []
        labels: list[str] = []
        heights: list[float | None] = []
        for raw_x, raw_y, ident, label, height in rows:
            x, y = _number(raw_x), _number(raw_y)
            if x is None or y is None:
                continue
            xs.append(x)
            ys.append(y)
            ids.append(_text(ident))
            labels.append(_text(label))
            heights.append(_number(height))
        table = {
            "x": np.asarray(xs, dtype=np.float64),
            "y": np.asarray(ys, dtype=np.float64),
            "id": ids,
            "label": labels,
            "height": heights,
        }
        _cache.update(key=key, table=table)
        return table


def markers_for(
    xyz: np.ndarray, origin: np.ndarray, table: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Markers inside the xy extent of ``xyz`` (the viewer subsample).

    Each marker has its position relative to ``origin`` (the viewer frame), with z at
    the local ground: a low percentile of the points within 1.5 m.
    """
    if table is None or not len(table["x"]) or not len(xyz):
        return []
    lo, hi = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    inside = np.flatnonzero(
        (table["x"] >= lo[0])
        & (table["x"] <= hi[0])
        & (table["y"] >= lo[1])
        & (table["y"] <= hi[1])
    )
    if not len(inside):
        return []
    fallback_z = float(np.percentile(xyz[:, 2], _BASE_QUANTILE))
    markers = []
    for i in inside:
        x, y = float(table["x"][i]), float(table["y"][i])
        near = (xyz[:, 0] - x) ** 2 + (xyz[:, 1] - y) ** 2 <= _BASE_RADIUS**2
        z = (
            float(np.percentile(xyz[near, 2], _BASE_QUANTILE))
            if near.any()
            else fallback_z
        )
        markers.append(
            {
                "id": table["id"][i] or str(int(i) + 1),
                "label": table["label"][i],
                "height_m": table["height"][i],
                "xy": [x, y],
                "pos": [
                    x - float(origin[0]),
                    y - float(origin[1]),
                    z - float(origin[2]),
                ],
            }
        )
    return markers
