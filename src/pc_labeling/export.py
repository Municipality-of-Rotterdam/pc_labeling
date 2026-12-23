"""Write the labeled tile.

The saved tile is the original file with one or more fields rewritten (default:
Segmentation ← class IDs, InstanceId ← object IDs) and every other field kept.
Ignored points get -1, unlabeled points 0. Point clouds that are not LAS/LAZ are
saved as a new LAZ with their coordinates, colours and intensity.
"""

import io as _io
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .session import Session


def class_name_to_id(
    session: "Session", class_map: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Map each class name in the session to its class ID.

    With ``class_map`` (the shared class list, name → ID) the IDs are stable
    across tiles; names missing from it get IDs after the highest one.  Without
    it, IDs are 1..k in order of first appearance (the old per-tile behaviour).
    """
    out = dict(class_map or {})
    next_id = max(out.values(), default=0) + 1
    for lbl in list(session.labels.values()):
        if lbl.class_name not in out:
            out[lbl.class_name] = next_id
            next_id += 1
    return out


def instance_id_values(
    session: "Session", class_map: dict[str, Any] | None = None
) -> np.ndarray:
    """Per-point instance IDs: each label's instance_id, -1 for dropped, 0 unlabeled."""
    vals = np.zeros(session.n_points, dtype=np.int64)
    if session.drop_mask is not None and session.drop_mask.any():
        vals[session.drop_mask] = -1
    for inst_id, lbl in list(session.labels.items()):
        vals[lbl.point_mask] = inst_id
    return vals


def class_id_values(
    session: "Session", class_map: dict[str, Any] | None = None
) -> np.ndarray:
    """Per-point class IDs (see ``class_name_to_id``), -1 for dropped, 0 unlabeled."""
    vals = np.zeros(session.n_points, dtype=np.int64)
    if session.drop_mask is not None and session.drop_mask.any():
        vals[session.drop_mask] = -1
    name_to_id = class_name_to_id(session, class_map)
    for lbl in list(session.labels.values()):
        vals[lbl.point_mask] = name_to_id[lbl.class_name]
    return vals


# Semantic names accepted in a {dim_name: semantic} write spec.
_DIM_SEMANTICS = {
    "instance_id": instance_id_values,
    "class_id": class_id_values,
}

# Default dims rewritten by export_modified_las when no explicit mapping is given:
# the class field + one shared instance namespace (instance segmentation).
DEFAULT_DIM_SPECS = {
    "Segmentation": "class_id",
    "InstanceId": "instance_id",
}


def build_dim_values(
    session: "Session", dims: dict[str, Any], class_map: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve a {dim_name: semantic} spec to {dim_name: per-point int64 array}.

    Semantic is "instance_id" or "class_id".  Raises ValueError on an empty dim
    name or an unknown semantic.
    """
    if not isinstance(dims, dict):
        raise ValueError("dims must be an object mapping dim name → semantic")
    out = {}
    for name, semantic in dims.items():
        name = str(name).strip()
        if not name:
            raise ValueError("Empty dimension name in dims")
        fn = _DIM_SEMANTICS.get(str(semantic).strip())
        if fn is None:
            raise ValueError(
                f"Unknown dim semantic {semantic!r} "
                f"(expected one of: {', '.join(sorted(_DIM_SEMANTICS))})"
            )
        out[name] = fn(session, class_map)
    return out


def _las_from_points(session: "Session") -> Any:
    """A new LAS with the points of a cloud that was not read from LAS/LAZ."""
    import laspy

    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.floor(session.xyz.min(axis=0))
    header.scales = np.full(3, 0.0001)
    las = laspy.LasData(header)
    las.x, las.y, las.z = session.xyz.T
    if session.colors is not None:
        rgb = np.asarray(session.colors).astype(np.uint16) * 257
        las.red, las.green, las.blue = rgb.T
    if session.intensity is not None:
        las.intensity = (np.clip(session.intensity, 0, 1) * 65535).astype(np.uint16)
    return las


def export_modified_las(
    session: "Session",
    dim_values: dict[str, Any] | None = None,
    class_map: dict[str, Any] | None = None,
) -> Any:
    """Write per-point values into one or more LAS dimensions, in place.

    Preserves the *entire* original file (all dimensions/fields) and only rewrites
    the given dimensions.  `dim_values` maps dim name → per-point array; a dim that
    does not exist yet is added as an int32 extra dim, an existing dim keeps its
    dtype.  When `dim_values` is None, defaults to `DEFAULT_DIM_SPECS` — writing
    `Segmentation` (class IDs) and `InstanceId` (instance IDs).  To write corrected
    IDs back into a loaded source dimension instead, pass
    `{session.source_dimension: instance_id_values(session)}` explicitly.
    Note: the source LasData is updated in place, so extra dims added by an
    earlier export on the same session persist in later exports of that session.
    Returns (BytesIO, suffix) where suffix is ".laz" or ".las".
    """
    import laspy

    las = session.raw
    if las is None or not hasattr(las, "header"):
        las = _las_from_points(session)
    if dim_values is None:
        dim_values = build_dim_values(session, DEFAULT_DIM_SPECS, class_map)

    existing = set(las.point_format.dimension_names)
    if len(las.points) != session.n_points:
        raise ValueError(
            "Editing/export requires all source points in original row order"
        )
    # Check every target before touching the source: -1 may encode unsigned
    # ignore, but oversized positive IDs must not wrap into background/objects.
    for dim, values in dim_values.items():
        values = np.asarray(values)
        dtype = np.asarray(las[dim]).dtype if dim in existing else np.dtype(np.int32)
        if values.size and np.issubdtype(dtype, np.integer):
            limits = np.iinfo(dtype)
            lower = -1 if np.issubdtype(dtype, np.unsignedinteger) else limits.min
            if values.min() < lower or values.max() > limits.max:
                raise ValueError(
                    f"Values for {dim!r} do not fit {dtype}; refusing to wrap IDs. "
                    "Preserve the session and recover or renumber oversized instances before saving."
                )
    for dim, vals in dim_values.items():
        vals = np.asarray(vals)
        if vals.shape[0] != session.n_points:
            raise ValueError(
                f"Dimension {dim!r} length {vals.shape[0]} does not match "
                f"point count {session.n_points}"
            )
        if dim in existing:
            las[dim] = vals.astype(np.asarray(las[dim]).dtype)
        else:
            las.add_extra_dim(laspy.ExtraBytesParams(name=dim, type=np.int32))
            las[dim] = vals.astype(np.int32)
            existing.add(dim)

    # Prefer compressed LAZ; fall back to uncompressed LAS if no backend is present.
    buf = _io.BytesIO()
    try:
        las.write(buf, do_compress=True)
        suffix = ".laz"
    except Exception:
        buf = _io.BytesIO()
        las.write(buf)
        suffix = ".las"
    buf.seek(0)
    return buf, suffix
