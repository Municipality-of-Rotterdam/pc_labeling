"""Ground filtering (CSF, per-object) and the start-up settings."""

import builtins

import numpy as np

from pc_labeling.ground_filter import csf_ground_filter


def _street():
    """Flat ground (0.1 m grid over 10×10 m) + a 5 m pole at (5, 5) with a 1.5 m
    arm at 4.5 m height (nothing under the arm except ground far below)."""
    gx, gy = np.meshgrid(np.arange(0, 10, 0.1), np.arange(0, 10, 0.1))
    ground = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    zs = np.arange(0.0, 5.0, 0.02)
    pole = np.c_[np.full(zs.size, 5.0), np.full(zs.size, 5.0), zs]
    xs = np.arange(5.0, 6.5, 0.02)
    arm = np.c_[xs, np.full(xs.size, 5.0), np.full(xs.size, 4.5)]
    xyz = np.vstack([ground, pole, arm])
    n_g = len(ground)
    parts = {"ground": np.arange(n_g), "pole": np.arange(n_g, n_g + len(pole)),
             "arm": np.arange(n_g + len(pole), len(xyz))}
    return xyz, parts


def test_tile_filter_finds_the_ground():
    xyz, parts = _street()
    g = csf_ground_filter(xyz, class_threshold=0.15)
    assert g[parts["ground"]].mean() > 0.95
    assert not g[parts["arm"]].any()


def test_grid_fallback_when_csf_is_missing(monkeypatch):
    real_import = builtins.__import__

    def no_csf(name, *a, **k):
        if name == "CSF":
            raise ImportError("not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_csf)
    xyz, parts = _street()
    g = csf_ground_filter(xyz, class_threshold=0.15)
    assert g[parts["ground"]].mean() > 0.95


def test_object_ground_removal_keeps_the_object():
    """Ground for an object comes from the whole-tile CSF: the arm and the pole
    stay, ground mixed into the object goes (the old per-object filter removed
    the arm's points; a CSF on a small area often found no ground at all)."""
    from pc_labeling.server import _tile_ground
    from pc_labeling.session import Session

    xyz, parts = _street()
    s = Session(xyz=xyz, colors=None, intensity=None, raw=None, filename="t.las")
    near_pole = parts["ground"][np.hypot(xyz[parts["ground"], 0] - 5, xyz[parts["ground"], 1] - 5) < 0.5]
    obj = np.concatenate([parts["pole"], parts["arm"], near_pole])
    is_ground = _tile_ground(s, 0.5, 0.15)[obj]
    by_index = dict(zip(obj.tolist(), is_ground.tolist()))
    assert not any(by_index[i] for i in parts["arm"])                       # arm kept
    assert all(by_index[i] for i in near_pole)                              # ground ring removed
    pole_high = [i for i in parts["pole"] if xyz[i, 2] > 0.3]
    assert not any(by_index[i] for i in pole_high)                          # pole kept
    # Cached per setting: the same call returns the same array without re-running CSF.
    assert _tile_ground(s, 0.5, 0.15) is _tile_ground(s, 0.5, 0.15)


def test_object_ground_endpoint_uses_threshold(monkeypatch):
    from pc_labeling import server
    from pc_labeling.session import Label, Session, SessionManager

    xyz, parts = _street()
    s = Session(xyz=xyz, colors=None, intensity=None, raw=None, filename="t.las")
    m = np.zeros(len(xyz), bool)
    m[parts["pole"]] = True
    m[parts["arm"]] = True
    s.labels[1] = Label(class_name="streetlight", point_mask=m, color=[1, 2, 3])
    mgr = SessionManager()
    mgr._sessions["g"] = s
    monkeypatch.setattr(server, "sessions", mgr)
    c = server.app.test_client()
    low = c.post("/api/filter_ground_accepted/g/1", json={"class_threshold": 0.1}).get_json()
    high = c.post("/api/filter_ground_accepted/g/1", json={"class_threshold": 1.0}).get_json()
    assert 0 < low["n_removed"] < high["n_removed"]        # higher threshold → more removed
    assert high["n_removed"] < len(parts["pole"])          # never the whole object


def test_clear_ground(monkeypatch):
    from pc_labeling import server
    from pc_labeling.session import Session, SessionManager

    xyz, _ = _street()
    s = Session(xyz=xyz, colors=None, intensity=None, raw=None, filename="t.las")
    mgr = SessionManager()
    mgr._sessions["c"] = s
    monkeypatch.setattr(server, "sessions", mgr)
    c = server.app.test_client()
    r = c.post("/api/filter_ground/c", json={"class_threshold": 0.15, "rigidness": "flat"}).get_json()
    assert r["n_ground"] > 0 and s.ground_mask is not None
    c.post("/api/clear_ground/c")
    assert s.ground_mask is None


def test_config(monkeypatch):
    from pc_labeling import server
    monkeypatch.delenv("PC_REFERENCE_POINTS", raising=False)
    cfg = server.app.test_client().get("/api/config").get_json()
    assert cfg == {"ground_filter_enabled": True,
                   "edit_region_margin": server.DEFAULT_EDIT_REGION_MARGIN,
                   "reference_points": None}
