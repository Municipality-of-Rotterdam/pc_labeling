"""Ground point filtering.

``csf_ground_filter`` runs the Cloth Simulation Filter (CSF, Zhang et al. 2016,
package ``cloth-simulation-filter``): a virtual cloth is dropped onto the
upside-down cloud and points within ``class_threshold`` of where it settles are
ground. If the package isn't installed it falls back to a simple grid filter
(lowest point per cell + threshold).

To remove ground from ONE object, classify the whole tile with CSF and take the
object's points from that result (server: ``_tile_ground``). Two shortcuts don't
work: filtering the object's own points shaves its bottom off (an object has a
"lowest point" in every cell, e.g. under an overhang), and running CSF on a small
area around the object often finds next to no ground — on a street tile 0–6 %
where the whole-tile run finds 18–66 % (the cloth needs a large area to settle).
"""

import numpy as np

# CSF rigidness: how stiff the cloth is. 1 = steep terrain, 2 = relief, 3 = flat.
RIGIDNESS = {"steep": 1, "relief": 2, "flat": 3}


def csf_ground_filter(
    xyz: np.ndarray,
    cloth_resolution: float = 0.5,
    class_threshold: float = 0.15,
    rigidness: int | str = 2,
    slope_smooth: bool = True,
) -> np.ndarray:
    """Return (N,) bool mask where True = ground point.

    Defaults checked on a street tile (17 M points, < 1 s): with slope smoothing
    on, CSF marks ~57 % as ground (a percentile ground estimate gives 59 %) and
    none of the labelled street-furniture points; without it only ~11 % comes out as
    ground, so smoothing stays on by default.
    """
    if len(xyz) == 0:
        return np.zeros(0, dtype=bool)
    if isinstance(rigidness, str):
        rigidness = RIGIDNESS.get(rigidness, 2)
    try:
        import CSF
    except ImportError:
        print(
            "[ground_filter] cloth-simulation-filter not installed — using the grid filter"
        )
        return _grid_filter(xyz, cloth_resolution, class_threshold)

    csf = CSF.CSF()
    csf.params.bSloopSmooth = bool(slope_smooth)
    csf.params.cloth_resolution = float(cloth_resolution)
    csf.params.rigidness = int(rigidness)
    csf.params.class_threshold = float(class_threshold)
    # CSF works in float64 x/y/z; shift to a local origin to keep precision.
    pts = np.ascontiguousarray(xyz - xyz.min(axis=0), dtype=np.float64)
    csf.setPointCloud(pts)
    ground, non_ground = CSF.VecInt(), CSF.VecInt()
    csf.do_filtering(ground, non_ground, exportCloth=False)
    mask = np.zeros(len(xyz), dtype=bool)
    mask[np.asarray(ground, dtype=np.int64)] = True
    print(f"[ground_filter] CSF: {int(mask.sum()):,} ground / {len(xyz):,} total")
    return mask


def _grid_filter(
    xyz: np.ndarray,
    cell_size: float = 0.5,
    threshold: float = 0.1,
) -> np.ndarray:
    """Minimum-height-per-cell ground filter (fallback when CSF unavailable)."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    nx = int((x.max() - x.min()) / cell_size) + 2
    ny = int((y.max() - y.min()) / cell_size) + 2
    xi = np.clip(((x - x.min()) / cell_size).astype(np.int32), 0, nx - 1)
    yi = np.clip(((y - y.min()) / cell_size).astype(np.int32), 0, ny - 1)

    # np.minimum.at holds the GIL and blocks all server threads.
    # Use a lexsort approach instead: sort by (cell, z) so the first
    # occurrence of each cell is its minimum z — all GIL-releasing C ops.
    zf = z.astype(np.float32)
    flat = xi * ny + yi
    order = np.lexsort((zf, flat))  # sort by cell then z
    flat_s, z_s = flat[order], zf[order]
    _, first = np.unique(flat_s, return_index=True)
    grid_flat = np.full(nx * ny, np.inf, dtype=np.float32)
    grid_flat[flat_s[first]] = z_s[first]

    floor_z = grid_flat[flat]
    mask = z <= (floor_z + threshold)
    print(f"[ground_filter] grid: {mask.sum()} ground / {len(xyz)} total")
    return mask
