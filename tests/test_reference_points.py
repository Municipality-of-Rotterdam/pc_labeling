"""Reference markers (PC_REFERENCE_POINTS) and the full-brightness RGB edit context."""
import json

import numpy as np

from pc_labeling import server
from test_full_resolution_io import make_session


def _grid_session(monkeypatch):
    s, client = make_session(monkeypatch, n=400)
    gx, gy = np.meshgrid(np.linspace(1000, 1010, 20), np.linspace(2000, 2010, 20))
    s.xyz = np.column_stack([gx.ravel(), gy.ravel(), np.full(400, 3.0)])
    s.xyz[:5, 2] = 30.0          # a few high points must not lift the base
    return s, client


def test_markers_inside_the_tile_in_the_viewer_frame(monkeypatch, tmp_path):
    csv = tmp_path / "bor.csv"
    csv.write_text("id,label,height_m,x,y\n"
                   "7,80008 MAST 8M,8.0,1005.0,2005.0\n"
                   "8,,,1009.5,2001.0\n"
                   "9,outside,4,1100.0,2005.0\n"
                   "10,bad,4,,2005.0\n")
    monkeypatch.setenv("PC_REFERENCE_POINTS", str(csv))
    monkeypatch.setenv("PC_REFERENCE_NAME", "BOR")
    s, client = _grid_session(monkeypatch)
    assert client.get("/api/config").get_json()["reference_points"] == "BOR"
    res = client.get("/api/reference_points/full").get_json()
    assert res["source"] == "BOR"
    assert [m["id"] for m in res["markers"]] == ["7", "8"]
    first, second = res["markers"]
    assert first["label"] == "80008 MAST 8M" and first["height_m"] == 8.0
    assert second["height_m"] is None and second["label"] == ""
    origin = s.xyz_centroid
    np.testing.assert_allclose(first["pos"], [1005 - origin[0], 2005 - origin[1], 3.0 - origin[2]])
    assert first["xy"] == [1005.0, 2005.0]


def test_no_source_configured(monkeypatch):
    monkeypatch.delenv("PC_REFERENCE_POINTS", raising=False)
    _, client = _grid_session(monkeypatch)
    assert client.get("/api/config").get_json()["reference_points"] is None
    assert client.get("/api/reference_points/full").get_json() == {"source": None, "markers": []}


def test_rgb_edit_context_keeps_full_brightness(monkeypatch):
    s, _ = make_session(monkeypatch, n=50)
    s.colors = np.full((50, 3), 200, np.uint8)
    s.pending_point_mask = np.zeros(50, bool)
    s.pending_point_mask[:3] = True
    idx = np.arange(50)
    rgb = server._point_colors(s, idx, mode="rgb", isolate=True, context="rgb")
    np.testing.assert_array_equal(rgb[3:], s.colors[3:])


def test_geojson_points_with_default_name(monkeypatch, tmp_path):
    path = tmp_path / "trees.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": "T1", "geometry": {"type": "Point", "coordinates": [1002.0, 2002.0]},
         "properties": {"label": "Quercus robur"}},
        {"type": "Feature", "geometry": {"type": "MultiPoint", "coordinates": [[1008.0, 2008.0], [1500.0, 2008.0]]},
         "properties": {"id": 5, "height_m": 12}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[1001, 2001], [1002, 2002]]},
         "properties": {}},
    ]}))
    monkeypatch.setenv("PC_REFERENCE_POINTS", str(path))
    monkeypatch.delenv("PC_REFERENCE_NAME", raising=False)
    _, client = _grid_session(monkeypatch)
    res = client.get("/api/reference_points/full").get_json()
    assert res["source"] == "Reference"
    assert [(m["id"], m["label"], m["height_m"]) for m in res["markers"]] == [
        ("T1", "Quercus robur", None), ("5", "", 12.0)]
