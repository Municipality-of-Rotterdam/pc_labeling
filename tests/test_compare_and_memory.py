"""Read-only comparison field view, session memory budget and open de-duplication."""

import struct
import threading
import time

import laspy
import numpy as np

from pc_labeling.session import Label, Session, SessionManager

N = 8


def _las_session():
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    las = laspy.LasData(header)
    las.x = np.arange(N, dtype=np.float64)
    las.y = np.zeros(N)
    las.z = np.arange(N, dtype=np.float64)
    las.add_extra_dim(laspy.ExtraBytesParams(name="InstanceId", type=np.int32))
    las["InstanceId"] = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    las.add_extra_dim(laspy.ExtraBytesParams(name="r3_pred_id", type=np.int32))
    las["r3_pred_id"] = np.array([0, 0, 5, 5, 0, -1, 0, 7], dtype=np.int32)
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
    s = Session(xyz=xyz, colors=None, intensity=None, raw=las, filename="tile.las")
    mask = np.zeros(N, dtype=bool)
    mask[0:2] = True
    s.labels[1] = Label(class_name="streetlight", point_mask=mask, color=[200, 0, 0])
    return s


def test_compare_mode_shows_the_other_field_and_leaves_labels_alone():
    from pc_labeling.server import _compare_values, _point_colors, _value_colors

    s = _las_session()
    idx = np.arange(N)
    values = _compare_values(s, idx, "r3_pred_id")
    np.testing.assert_array_equal(values, [0, 0, 5, 5, 0, -1, 0, 7])
    rgb = _point_colors(s, idx, mode="compare", compare_values=values)
    assert rgb[0].tolist() != [200, 0, 0]                     # editable label not painted
    assert rgb[2].tolist() == rgb[3].tolist() == _value_colors(np.array([5]))[0].tolist()
    assert rgb[5].tolist() == [12, 12, 12]                    # -1 (ignore) near-black
    assert rgb[7].tolist() == _value_colors(np.array([7]))[0].tolist()
    # Labels are untouched and the normal view still shows them.
    assert s.labels[1].point_mask[:2].all()
    assert _point_colors(s, idx)[0].tolist() == [200, 0, 0]


def test_compare_values_are_cached_per_field():
    from pc_labeling.server import _compare_values

    s = _las_session()
    idx = np.array([2, 5])
    np.testing.assert_array_equal(_compare_values(s, idx, "r3_pred_id"), [5, -1])
    assert _compare_values(s, idx, "r3_pred_id") is s._compare_cache[2]
    assert _compare_values(s, idx, "missing") is None


def test_value_colours_are_stable_per_value():
    from pc_labeling.server import _value_colors

    a = _value_colors(np.array([3, 3, 4, 1000]))
    assert a[0].tolist() == a[1].tolist()
    assert _value_colors(np.array([1000]))[0].tolist() == a[3].tolist()


def _manager_with(points_by_id, unsaved=()):
    m = SessionManager()
    for sid, n in points_by_id.items():
        s = m.create(sid, {"xyz": np.zeros((n, 3)), "raw": None}, f"{sid}.las")
        s.unsaved = sid in unsaved
    now = time.monotonic()
    for i, sid in enumerate(points_by_id):            # creation order = access order
        m._last_access[sid] = now + i
    return m


def test_make_room_unloads_saved_tiles_first_then_oldest():
    m = _manager_with({"a": 40, "b": 30, "c": 20}, unsaved={"a"})
    evicted = m.make_room(incoming_points=50, budget_points=120)
    assert evicted == ["b"]                           # "a" is older but has unsaved edits
    assert set(m._sessions) == {"a", "c"}
    evicted = m.make_room(incoming_points=90, budget_points=100)
    assert evicted == ["c", "a"]                      # unsaved only when nothing else is left


def test_make_room_disabled_with_zero_budget():
    m = _manager_with({"a": 40})
    assert m.make_room(incoming_points=10**9, budget_points=0) == []


def _write_tile(path, n=50):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    las = laspy.LasData(header)
    las.x = np.arange(n, dtype=np.float64)
    las.y = np.zeros(n)
    las.z = np.zeros(n)
    las.write(str(path))


def test_open_of_a_tile_already_loading_joins_that_load(tmp_path, monkeypatch):
    from pc_labeling import server

    tile = tmp_path / "tile.las"
    _write_tile(tile)
    release = threading.Event()
    real_load = server.load_point_cloud

    def slow_load(*args, **kwargs):
        release.wait(5)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(server, "load_point_cloud", slow_load)
    client = server.app.test_client()
    first = client.post("/api/open", json={"path": str(tile)}).get_json()
    second = client.post("/api/open", json={"path": str(tile)}).get_json()
    assert second["task_id"] == first["task_id"]
    release.set()
    for _ in range(100):
        status = client.get(f"/api/open/status/{first['task_id']}").get_json()
        if status["status"] != "loading":
            break
        time.sleep(0.05)
    assert status["status"] == "done"
    sid = status["session_id"]

    # Colours in compare mode for a field the tile lacks fall back to the plain base.
    res = client.get(f"/api/colors/{sid}?mode=compare&compare=nope")
    assert res.status_code == 200
    assert struct.unpack("<I", res.data[:4])[0] > 0


def test_label_edits_mark_the_session_unsaved_and_save_clears_it(tmp_path):
    from pc_labeling import server

    s = _las_session()
    server.sessions._sessions["s1"] = s
    server.sessions._last_access["s1"] = time.monotonic()
    try:
        # Drive the hook directly with the endpoint names it keys on.
        for endpoint, expected in (("delete_label", True), ("save_to_disk", False),
                                   ("accept_label", True), ("load_dimension", False)):
            with server.app.test_request_context("/x", method="POST"):
                from flask import request
                request.view_args = {"session_id": "s1"}
                request.url_rule = type("Rule", (), {"endpoint": endpoint})()
                server._track_unsaved_edits(server.app.response_class(status=200))
            assert s.unsaved is expected, endpoint
    finally:
        server.sessions._sessions.pop("s1", None)
        server.sessions._last_access.pop("s1", None)


def test_distinct_values_match_unique():
    from pc_labeling.server import _distinct_values

    for values in (np.array([0, 0, 3, 3, 7], np.uint32), np.array([-1, 0, 2, 2], np.int32),
                   np.array([5, 6], np.int64), np.array([0.0, 1.5, 1.5]), np.array([10**12, 0]),
                   np.array([0, 4294967295, 9], np.uint32), np.array([4294967295], np.uint32)):
        np.testing.assert_array_equal(_distinct_values(values), np.unique(values))


def test_fits_reports_whether_a_tile_fits_without_unloading():
    m = _manager_with({"a": 40, "b": 30})
    assert m.fits(30, 100)
    assert not m.fits(31, 100)
    assert m.fits(10**9, 0)


def test_preload_never_unloads_the_open_tile(tmp_path, monkeypatch):
    from pc_labeling import server

    tile = tmp_path / "tile.las"
    _write_tile(tile, n=50)
    keep = _las_session()
    server.sessions._sessions["current"] = keep
    server.sessions._last_access["current"] = time.monotonic()
    monkeypatch.setattr(server, "_SESSION_POINT_BUDGET", N + 10)   # room for the open tile only
    try:
        client = server.app.test_client()
        task = client.post("/api/open", json={"path": str(tile), "preload": True}).get_json()
        for _ in range(100):
            status = client.get(f"/api/open/status/{task['task_id']}").get_json()
            if status["status"] != "loading":
                break
            time.sleep(0.05)
        assert status["status"] == "error" and "Preload skipped" in status["error"]
        assert "current" in server.sessions._sessions
    finally:
        server.sessions._sessions.pop("current", None)
        server.sessions._last_access.pop("current", None)
