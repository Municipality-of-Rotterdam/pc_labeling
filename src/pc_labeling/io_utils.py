from typing import Any
import os
import tempfile
from pathlib import Path

import numpy as np


def load_point_cloud(
    file_obj: Any, filename: str, progress: Any = None
) -> dict[str, Any]:
    """Load a point cloud from a file-like object.

    Every source point is loaded in original row order. Display sampling is
    handled separately by the viewer and never changes these editable arrays.
    Optional progress(stage, fraction, completed=None, total=None) reports an
    estimated preparation fraction; completed/total are measured decoded points.

    Returns dict with keys:
        xyz        (N, 3) float64
        colors     (N, 3) uint8 or None
        intensity  (N,)  float32 or None
        raw        original reader object (laspy LasData or open3d PointCloud)
    """
    suffix = Path(filename).suffix.lower()
    if suffix in (".las", ".laz"):
        data = _load_las(file_obj, progress=progress)
    elif suffix == ".pcd":
        data = _load_open3d(file_obj, ".pcd")
    elif suffix == ".ply":
        data = _load_open3d(file_obj, ".ply")
    elif suffix in (".xyz", ".txt"):
        data = _load_xyz(file_obj)
    elif suffix == ".e57":
        data = _load_e57(file_obj)
    else:
        raise ValueError(f"Unsupported point cloud format: {suffix}")
    if progress:
        progress("Preparing working arrays", 0.96)
    if progress:
        progress("Point cloud decoded", 0.98)
    return data


def _load_las(file_obj: Any, progress: Any = None) -> dict[str, Any]:
    import laspy

    if progress is None:
        las = laspy.read(file_obj)
    else:
        # Preallocate once and retain every field, original row order, scales,
        # offsets and VLR/EVLR metadata. Chunking exposes decoded-point progress
        # without concatenating a second full point record in memory.
        progress("Reading LAS/LAZ header", 0.0)
        with laspy.open(file_obj) as reader:
            header = reader.header
            total = header.point_count
            points = laspy.ScaleAwarePointRecord(
                np.empty(total, dtype=header.point_format.dtype()),
                header.point_format,
                header.scales,
                header.offsets,
            )
            count = 0
            progress("Decoding points", 0.0, count, total)
            for chunk in reader.chunk_iterator(1_000_000):
                stop = count + len(chunk)
                points.array[count:stop] = chunk.array
                count = stop
                progress("Decoding points", 0.8 * count / max(total, 1), count, total)
            if count != total:
                raise ValueError(
                    f"Incomplete point cloud: decoded {count} of {total} points"
                )
            las = laspy.LasData(header, points)
        progress("Preparing coordinates", 0.8)
    xyz = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)

    if progress:
        progress("Preparing intensity", 0.87)
    intensity = None
    if hasattr(las, "intensity"):
        raw_i = np.asarray(las.intensity, dtype=np.float32)
        i_max = raw_i.max()
        intensity = raw_i / (i_max if i_max > 0 else 1.0)

    if progress:
        progress("Preparing colours", 0.91)
    colors = None
    if all(hasattr(las, c) for c in ("red", "green", "blue")):
        r = np.asarray(las.red, dtype=np.float32)
        g = np.asarray(las.green, dtype=np.float32)
        b = np.asarray(las.blue, dtype=np.float32)
        scale = 65535.0 if r.max() > 255 else 255.0
        colors = np.stack([r, g, b], axis=1) / scale * 255
        colors = colors.astype(np.uint8)

    return {"xyz": xyz, "colors": colors, "intensity": intensity, "raw": las}


def _load_open3d(file_obj: Any, suffix: str) -> dict[str, Any]:
    import open3d as o3d

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_obj.read())
        tmp_path = tmp.name
    try:
        pcd = o3d.io.read_point_cloud(tmp_path)
    finally:
        os.unlink(tmp_path)

    xyz = np.asarray(pcd.points, dtype=np.float64)
    colors = None
    if pcd.has_colors():
        colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)

    return {"xyz": xyz, "colors": colors, "intensity": None, "raw": pcd}


def _load_xyz(file_obj: Any) -> dict[str, Any]:
    data = np.loadtxt(file_obj)
    xyz = data[:, :3].astype(np.float64)
    colors = None
    if data.shape[1] >= 6:
        colors = np.clip(data[:, 3:6], 0, 255).astype(np.uint8)
    return {"xyz": xyz, "colors": colors, "intensity": None, "raw": None}


def _load_e57(file_obj: Any) -> dict[str, Any]:
    try:
        import pye57
    except ImportError as e:
        raise ImportError("Install pye57 for E57 support: uv add pye57") from e

    with tempfile.NamedTemporaryFile(suffix=".e57", delete=False) as tmp:
        tmp.write(file_obj.read())
        tmp_path = tmp.name
    try:
        e57 = pye57.E57(tmp_path)
        data = e57.read_scan(0, ignore_missing_fields=True)
    finally:
        os.unlink(tmp_path)

    xyz = np.stack(
        [data["cartesianX"], data["cartesianY"], data["cartesianZ"]], axis=1
    ).astype(np.float64)
    colors = None
    if all(k in data for k in ("colorRed", "colorGreen", "colorBlue")):
        colors = np.stack(
            [data["colorRed"], data["colorGreen"], data["colorBlue"]], axis=1
        ).astype(np.uint8)

    return {"xyz": xyz, "colors": colors, "intensity": None, "raw": None}
