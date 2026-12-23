"""All edits address original rows; viewer sampling never limits the working cloud."""

import io
import time

import laspy
import numpy as np
import pytest

from pc_labeling import server
from pc_labeling.export import export_modified_las
from pc_labeling.io_utils import load_point_cloud
from pc_labeling.session import Label, SessionManager


def source_bytes(n=10):
    raw = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
    raw.x = np.linspace(-0.45, 0.45, n)
    raw.y = np.zeros(n)
    raw.z = np.zeros(n)
    raw.intensity = np.arange(n, dtype=np.uint16)
    raw.red = np.arange(n, dtype=np.uint16)
    raw.green = np.full(n, 100, dtype=np.uint16)
    raw.blue = np.full(n, 200, dtype=np.uint16)
    raw.add_extra_dim(laspy.ExtraBytesParams(name="source_id", type=np.int32))
    raw["source_id"] = np.arange(n, dtype=np.int32)
    raw.classification = np.where(np.arange(n) % 2, 2, 0).astype(np.uint8)
    buf = io.BytesIO()
    raw.write(buf)
    return buf.getvalue()


def make_session(monkeypatch, n=10):
    data = load_point_cloud(io.BytesIO(source_bytes(n)), "tile.las")
    mgr = SessionManager()
    s = mgr.create("full", data, "tile.las")
    monkeypatch.setattr(server, "sessions", mgr)
    return s, server.app.test_client()


def test_loader_preserves_every_source_row_and_attribute(monkeypatch):
    monkeypatch.setenv("PC_MAX_POINTS", "1")  # obsolete environments cannot cap edits
    d = load_point_cloud(io.BytesIO(source_bytes(100)), "tile.las")
    assert len(d["xyz"]) == 100
    assert d["colors"].shape == (100, 3) and d["intensity"].shape == (100,)
    np.testing.assert_allclose(d["xyz"][:, 0], np.asarray(d["raw"].x))
    np.testing.assert_array_equal(d["raw"]["source_id"], np.arange(100))
    assert not hasattr(server, "_MAX_POINTS")


def test_session_rejects_partial_working_arrays():
    d = load_point_cloud(io.BytesIO(source_bytes()), "tile.las")
    d["xyz"] = d["xyz"][:5]
    with pytest.raises(ValueError, match="all source points"):
        SessionManager().create("bad", d, "tile.las")
    with pytest.raises(ValueError, match="all source points"):
        SessionManager().create(
            "bad", {"xyz": np.zeros((5, 3)), "n_total": 10}, "tile.xyz"
        )
    with pytest.raises(ValueError, match="all source points"):
        SessionManager().create(
            "bad", {"xyz": np.zeros((5, 3)), "orig_indices": np.arange(5)}, "tile.xyz"
        )


def test_saved_tile_covers_full_cloud(monkeypatch):
    s, _ = make_session(monkeypatch)
    s.labels[1] = Label("tree", np.ones(10, bool), [1, 2, 3])
    out = laspy.read(export_modified_las(s)[0])
    assert len(out.points) == 10
    np.testing.assert_array_equal(out["InstanceId"], np.ones(10))
    np.testing.assert_array_equal(out["source_id"], np.arange(10))
    np.testing.assert_allclose(out.x, s.xyz[:, 0])


def test_dimensions_and_ground_visibility_cover_all_rows(monkeypatch):
    s, client = make_session(monkeypatch)
    monkeypatch.setattr(server, "_MAX_3D_PTS", 2)
    assert len(server._subsample_idx(s)) == 2
    response = client.post(
        "/api/load_dimension/full", json={"dimension": "source_id", "class_dim": ""}
    )
    assert response.status_code == 200
    assert sum(label["n_points"] for label in response.json["labels"]) == 9
    ground = np.arange(10) % 2 == 1
    monkeypatch.setattr(server, "_tile_ground", lambda *args: ground)
    response = client.post("/api/filter_ground/full", json={})
    assert response.status_code == 200
    np.testing.assert_array_equal(s.ground_mask, ground)


def test_open_ignores_retired_working_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("PC_MAX_POINTS", "1")
    monkeypatch.setattr(server, "_MAX_3D_PTS", 2)
    path = tmp_path / "tile.las"
    path.write_bytes(source_bytes())
    client = server.app.test_client()
    response = client.post("/api/open", json={"path": str(path)})
    task_id = response.json["task_id"]
    for _ in range(200):
        task = client.get("/api/open/status/" + task_id).json
        if task["status"] != "loading":
            break
        time.sleep(0.02)
    assert task["status"] == "done" and task["n_points"] == 10
    assert task["n_points_total"] == 10 and task["downsampled"] is False
    assert len(server._subsample_idx(server.sessions.get(task["session_id"]))) == 2
