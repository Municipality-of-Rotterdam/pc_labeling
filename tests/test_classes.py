"""Tests for the shared class list (classes.json) and its use in exports."""

import json

import laspy
import numpy as np
import pytest

from pc_labeling.classes import ClassRegistry, classes_path, normalize_class_name
from pc_labeling.export import class_id_values, class_name_to_id
from pc_labeling.session import Label, Session


def test_normalize_class_name():
    assert normalize_class_name("  Traffic   Sign ") == "traffic_sign"
    assert normalize_class_name("Streetlight") == "streetlight"
    assert normalize_class_name(None) == ""


def test_ids_are_stable_and_persisted(tmp_path):
    path = tmp_path / "classes.json"
    reg = ClassRegistry(path)
    assert reg.add("streetlight") == 1
    assert reg.add("sign") == 2
    assert reg.add("Streetlight ") == 1          # normalized → same class
    # A fresh registry on the same file sees the same IDs.
    assert ClassRegistry(path).mapping() == {"streetlight": 1, "sign": 2}
    data = json.loads(path.read_text())
    assert data["classes"] == [{"id": 1, "name": "streetlight"}, {"id": 2, "name": "sign"}]


def test_add_with_requested_id(tmp_path):
    reg = ClassRegistry(tmp_path / "classes.json")
    assert reg.add("class_5", class_id=5) == 5
    assert reg.add("bench") == 6               # next after the highest
    assert reg.add("pole", class_id=5) == 7    # 5 is taken → next free


def test_add_many(tmp_path):
    reg = ClassRegistry(tmp_path / "classes.json")
    reg.add("tree")
    assert reg.add_many(["sign", "Tree", "bench"]) == {"sign": 2, "tree": 1, "bench": 3}


def test_rename_keeps_id_and_alias(tmp_path):
    reg = ClassRegistry(tmp_path / "classes.json")
    reg.add("class_1", class_id=1)
    reg.add("sign")
    assert reg.rename(1, "Streetlight") == "class_1"
    assert reg.name_for(1) == "streetlight"
    # Labels saved under the old name still resolve to ID 1.
    assert reg.canonical("class_1") == "streetlight"
    assert reg.mapping()["class_1"] == 1
    assert reg.add("class_1") == 1             # not re-added as a new class
    with pytest.raises(ValueError):
        reg.rename(2, "streetlight")              # name taken by another class
    with pytest.raises(KeyError):
        reg.rename(99, "x")
    # Renaming back drops the alias.
    reg.rename(1, "class_1")
    assert reg.name_for(1) == "class_1"
    assert reg.canonical("streetlight") == "class_1"    # now an alias of 1
    assert reg.mapping()["streetlight"] == 1


def test_classes_path(monkeypatch, tmp_path):
    monkeypatch.delenv("CLASSES_FILE", raising=False)
    monkeypatch.delenv("SAVE_DIR", raising=False)
    monkeypatch.setenv("LABELS_DIR", str(tmp_path / "labels"))
    assert classes_path("/out") == classes_path("/out/")
    assert str(classes_path("/out")).endswith("/out/classes.json")
    assert classes_path(None) == tmp_path / "labels" / "classes.json"
    monkeypatch.setenv("CLASSES_FILE", str(tmp_path / "x.json"))
    assert classes_path("/out") == tmp_path / "x.json"


N = 8


def _session(order):
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)
    las.x = np.arange(N, dtype=np.float64)
    las.y = np.zeros(N)
    las.z = np.zeros(N)
    las.classification = np.full(N, 1, dtype=np.uint8)
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
    s = Session(xyz=xyz, colors=None, intensity=None, raw=las, filename="t.las")
    for i, name in enumerate(order, start=1):
        m = np.zeros(N, dtype=bool)
        m[2 * (i - 1): 2 * i] = True
        s.labels[i] = Label(class_name=name, point_mask=m, color=[1, 2, 3])
    return s


def test_class_ids_follow_the_list_not_label_order():
    class_map = {"streetlight": 1, "sign": 2}
    a = class_id_values(_session(["streetlight", "sign"]), class_map)
    b = class_id_values(_session(["sign", "streetlight"]), class_map)
    assert a[:4].tolist() == [1, 1, 2, 2]
    assert b[:4].tolist() == [2, 2, 1, 1]      # same names → same IDs


def test_unknown_names_get_ids_after_the_list():
    s = _session(["bench", "streetlight"])
    assert class_name_to_id(s, {"streetlight": 4}) == {"streetlight": 4, "bench": 5}


def test_without_list_first_appearance_order():
    assert class_name_to_id(_session(["sign", "tree"])) == {"sign": 1, "tree": 2}


# -----------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------

def _client(monkeypatch, session, sid="cls"):
    from pc_labeling import server
    from pc_labeling.session import SessionManager

    manager = SessionManager()
    manager._sessions[sid] = session
    monkeypatch.setattr(server, "sessions", manager)
    monkeypatch.setattr(server, "_autosave_labels", lambda s: None)
    return server.app.test_client()


def _tile_with_dims():
    """Two objects: InstanceId 1 (Segmentation 1) and 2 (Segmentation 3)."""
    header = laspy.LasHeader(point_format=3, version="1.2")
    las = laspy.LasData(header)
    las.x = np.arange(N, dtype=np.float64)
    las.y = np.zeros(N)
    las.z = np.zeros(N)
    las.add_extra_dim(laspy.ExtraBytesParams(name="Segmentation", type=np.uint16))
    las.add_extra_dim(laspy.ExtraBytesParams(name="InstanceId", type=np.uint32))
    las["InstanceId"] = np.array([1, 1, 1, 2, 2, 0, 0, 0], dtype=np.uint32)
    las["Segmentation"] = np.array([1, 1, 0, 3, 3, 0, 0, 0], dtype=np.uint16)
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
    return Session(xyz=xyz, colors=None, intensity=None, raw=las, filename="t.las")


def test_load_dimension_reads_classes_and_rename(monkeypatch):
    s = _tile_with_dims()
    client = _client(monkeypatch, s)
    from pc_labeling.classes import get_registry
    get_registry().add("streetlight", class_id=3)

    res = client.post("/api/load_dimension/cls", json={"dimension": "InstanceId"}).get_json()
    assert res["class_dim"] == "Segmentation"
    assert {lbl["instance_id"]: lbl["class"] for lbl in res["labels"]} == {1: "class_1", 2: "streetlight"}

    # Rename the unknown class 1 → sign; the session's labels follow.
    res = client.post("/api/classes/rename",
                      json={"id": 1, "name": "Sign", "session_id": "cls"}).get_json()
    assert (res["old"], res["new"]) == ("class_1", "sign")
    assert s.labels[1].class_name == "sign"
    assert {c["name"]: c["id"] for c in res["classes"]} == {"sign": 1, "streetlight": 3}

    # Curated export writes the list's IDs back.
    from pc_labeling.export import class_id_values
    from pc_labeling.server import _class_map
    assert class_id_values(s, _class_map(s))[:5].tolist() == [1, 1, 1, 3, 3]


def test_classes_endpoints(monkeypatch):
    client = _client(monkeypatch, _session([]))
    assert client.get("/api/classes").get_json()["classes"] == []
    res = client.post("/api/classes", json={"names": ["Bench", "pole"]}).get_json()
    assert [(c["id"], c["name"]) for c in res["classes"]] == [(1, "bench"), (2, "pole")]
    r = client.post("/api/classes/rename", json={"id": 2, "name": "bench"})
    assert r.status_code == 409


def test_accept_normalizes_class_name(monkeypatch):
    s = _session([])
    s.pending_point_mask = np.zeros(N, dtype=bool)
    s.pending_point_mask[:3] = True
    client = _client(monkeypatch, s)
    res = client.post("/api/label/cls", json={"class": " Traffic Sign"}).get_json()
    assert res["class"] == "traffic_sign"


def test_load_dimension_class_dim_choice(monkeypatch):
    s = _tile_with_dims()
    client = _client(monkeypatch, s)
    # Explicitly no class field → objects are named "object", class_dim is None.
    res = client.post("/api/load_dimension/cls",
                      json={"dimension": "InstanceId", "class_dim": ""}).get_json()
    assert res["class_dim"] is None
    assert {lbl["class"] for lbl in res["labels"]} == {"object"}
    # A field that doesn't exist is ignored the same way.
    res = client.post("/api/load_dimension/cls",
                      json={"dimension": "InstanceId", "class_dim": "NoSuchDim"}).get_json()
    assert res["class_dim"] is None
    # ... unless the caller names another field to use instead.
    res = client.post("/api/load_dimension/cls",
                      json={"dimension": "InstanceId", "class_dim": "NoSuchDim",
                            "class_dim_fallback": "Segmentation"}).get_json()
    assert res["class_dim"] == "Segmentation"
