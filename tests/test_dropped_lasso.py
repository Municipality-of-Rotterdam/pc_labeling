"""Dropped points stay visible (painted near-black) and must be registered by the
lasso so they can be annotated again — accepting a selection un-drops its points.
"""

import numpy as np
import laspy

from pc_labeling.export import export_modified_las
from pc_labeling.server import _lasso_full_mask
from pc_labeling.session import SessionManager

# 4 points in a square around the origin; an identity view-projection and a
# full-screen polygon select everything.
XYZ = np.array([
    [-0.5, -0.5, 0.0],
    [ 0.5, -0.5, 0.0],
    [ 0.5,  0.5, 0.0],
    [-0.5,  0.5, 0.0],
])
VP_IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]   # column-major identity
POLY_FULL = [[0, 0], [100, 0], [100, 100], [0, 100]]


def _make_session(with_raw=True):
    mgr = SessionManager()
    raw = None
    if with_raw:
        header = laspy.LasHeader(point_format=0, version="1.2")
        header.scales = [0.01, 0.01, 0.01]
        raw = laspy.LasData(header)
        raw.x = XYZ[:, 0]
        raw.y = XYZ[:, 1]
        raw.z = XYZ[:, 2]
    s = mgr.create("dl", {"xyz": XYZ.copy(), "colors": None, "intensity": None,
                          "raw": raw}, "t.las")
    return mgr, s


def _client(monkeypatch, mgr, sid="dl"):
    from pc_labeling import server
    monkeypatch.setattr(server, "sessions", mgr)
    return server.app.test_client()


# -----------------------------------------------------------------------
# Lasso registration
# -----------------------------------------------------------------------

def test_lasso_full_mask_registers_dropped_points():
    mgr, s = _make_session(with_raw=False)
    s.drop_mask = np.array([True, True, False, False])
    mask = _lasso_full_mask(s, POLY_FULL, VP_IDENTITY, 100, 100, candidates=np.arange(4))
    assert mask.tolist() == [True, True, True, True]


def test_lasso_full_mask_still_excludes_ground():
    mgr, s = _make_session(with_raw=False)
    s.ground_mask = np.array([True, False, False, False])
    mask = _lasso_full_mask(s, POLY_FULL, VP_IDENTITY, 100, 100, candidates=np.arange(4))
    assert mask.tolist() == [False, True, True, True]


def test_select_points_registers_dropped_points(monkeypatch):
    mgr, s = _make_session(with_raw=False)
    s.drop_mask = np.array([True, True, False, False])
    client = _client(monkeypatch, mgr)

    resp = client.post("/api/select_points/dl", json={
        "polygon": POLY_FULL, "vp": VP_IDENTITY,
        "width": 100, "height": 100, "req_seq": 1,
    })
    assert resp.status_code == 200
    assert s.pending_point_mask.tolist() == [True, True, True, True]


# -----------------------------------------------------------------------
# Accept un-drops; undo/redo restores the drop state
# -----------------------------------------------------------------------

def test_accept_undrops_points(monkeypatch):
    mgr, s = _make_session(with_raw=True)
    s.drop_mask = np.array([True, True, False, False])
    s.pending_point_mask = np.array([True, True, True, False])
    client = _client(monkeypatch, mgr)

    resp = client.post("/api/label/dl", json={"class": "streetlight"})
    assert resp.status_code == 200
    assert resp.json["instance_id"] == 1
    # Dropped points covered by the accepted selection are un-dropped.
    assert s.drop_mask.tolist() == [False, False, False, False]
    # Export: instance id at the labeled points, no -1 left.
    buf, _ = export_modified_las(s)
    out = laspy.read(buf)
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), [1, 1, 1, 0])
    np.testing.assert_array_equal(np.asarray(out["Segmentation"]), [1, 1, 1, 0])


def test_undo_redo_restores_drop_state(monkeypatch):
    mgr, s = _make_session(with_raw=False)
    s.drop_mask = np.array([True, True, False, False])
    s.pending_point_mask = np.array([True, True, True, False])
    client = _client(monkeypatch, mgr)

    resp = client.post("/api/label/dl", json={"class": "streetlight"})
    assert resp.status_code == 200
    assert s.drop_mask.tolist() == [False, False, False, False]

    resp = client.post("/api/undo/dl")
    assert resp.status_code == 200 and resp.json["undone"] is True
    assert 1 not in s.labels
    assert s.drop_mask.tolist() == [True, True, False, False]   # re-dropped

    resp = client.post("/api/redo/dl")
    assert resp.status_code == 200 and resp.json["redone"] is True
    assert 1 in s.labels
    assert s.drop_mask.tolist() == [False, False, False, False]  # un-dropped again
