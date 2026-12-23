"""Tests for the multi-dim curated export (export_modified_las with dim_values)."""

import io

import numpy as np
import laspy
import pytest

from pc_labeling.export import (
    build_dim_values,
    class_id_values,
    export_modified_las,
    instance_id_values,
)
from pc_labeling.session import Label, Session

N = 10


def _make_las(with_instance_dim=None):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    las = laspy.LasData(header)
    las.x = np.arange(N, dtype=np.float64)
    las.y = np.zeros(N)
    las.z = np.zeros(N)
    las.add_extra_dim(laspy.ExtraBytesParams(name="source_id", type=np.int32))
    las["source_id"] = np.arange(N, dtype=np.int32)
    las.add_extra_dim(laspy.ExtraBytesParams(name="keep_me", type=np.int32))
    las["keep_me"] = np.full(N, 42, dtype=np.int32)
    if with_instance_dim is not None:
        las.add_extra_dim(laspy.ExtraBytesParams(name="InstanceId", type=with_instance_dim))
        las["InstanceId"] = np.zeros(N, dtype=with_instance_dim)
    return las


def _make_session(with_instance_dim=None, source_dimension="source_id"):
    las = _make_las(with_instance_dim=with_instance_dim)
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
    s = Session(xyz=xyz, colors=None, intensity=None, raw=las, filename="tile.las")
    mask1 = np.zeros(N, dtype=bool)
    mask1[0:3] = True
    mask2 = np.zeros(N, dtype=bool)
    mask2[3:6] = True
    s.labels[1] = Label(class_name="streetlight", point_mask=mask1, color=[255, 0, 0])
    s.labels[2] = Label(class_name="traffic_sign", point_mask=mask2, color=[0, 255, 0])
    s._next_id = 3
    s.drop_mask = np.zeros(N, dtype=bool)
    s.drop_mask[9] = True
    s.source_dimension = source_dimension
    return s


# points: 0-2 streetlight (inst 1), 3-5 traffic_sign (inst 2), 6-8 unlabeled, 9 dropped
EXPECTED_INSTANCE = np.array([1, 1, 1, 2, 2, 2, 0, 0, 0, -1])
EXPECTED_CLASS = np.array([1, 1, 1, 2, 2, 2, 0, 0, 0, -1])


def test_instance_id_values():
    s = _make_session()
    np.testing.assert_array_equal(instance_id_values(s), EXPECTED_INSTANCE)


def test_class_id_values_first_appearance_order():
    s = _make_session()
    np.testing.assert_array_equal(class_id_values(s), EXPECTED_CLASS)


def test_class_id_values_follow_label_insertion_order():
    s = _make_session()
    # Re-insert traffic_sign first: it must get class id 1.
    s.labels = {2: s.labels[2], 1: s.labels[1]}
    expected = np.array([2, 2, 2, 1, 1, 1, 0, 0, 0, -1])
    np.testing.assert_array_equal(class_id_values(s), expected)


def test_export_multidim_writes_new_dims_and_preserves_rest():
    s = _make_session()
    dim_values = build_dim_values(s, {"InstanceId": "instance_id", "Segmentation": "class_id"})
    buf, suffix = export_modified_las(s, dim_values)
    assert suffix == ".laz"

    out = laspy.read(buf)
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), EXPECTED_INSTANCE)
    np.testing.assert_array_equal(np.asarray(out["Segmentation"]), EXPECTED_CLASS)
    # Untouched dims and geometry are preserved.
    np.testing.assert_array_equal(np.asarray(out["keep_me"]), np.full(N, 42))
    np.testing.assert_array_equal(np.asarray(out["source_id"]), np.arange(N))
    np.testing.assert_allclose(np.asarray(out.x), np.arange(N))
    assert len(out.points) == N


def test_export_multidim_existing_dim_keeps_dtype():
    s = _make_session(with_instance_dim=np.int16)
    dim_values = build_dim_values(s, {"InstanceId": "instance_id"})
    buf, _ = export_modified_las(s, dim_values)

    out = laspy.read(buf)
    assert np.asarray(out["InstanceId"]).dtype == np.int16
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), EXPECTED_INSTANCE)


def test_export_default_writes_segmentation_and_instance_id():
    # dim_values=None → default write set: Segmentation ← class IDs,
    # InstanceId ← instance IDs.  No source dimension required.
    s = _make_session(source_dimension=None)
    buf, suffix = export_modified_las(s)
    assert suffix == ".laz"

    out = laspy.read(buf)
    np.testing.assert_array_equal(np.asarray(out["Segmentation"]), EXPECTED_CLASS)
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), EXPECTED_INSTANCE)
    # The source dim is NOT rewritten by the default.
    np.testing.assert_array_equal(np.asarray(out["source_id"]), np.arange(N))
    np.testing.assert_array_equal(np.asarray(out["keep_me"]), np.full(N, 42))


def test_export_explicit_source_dim_write():
    # Legacy batch-review behaviour, requested explicitly: write corrected
    # instance IDs back into the loaded source dimension only.
    s = _make_session()
    buf, _ = export_modified_las(s, {"source_id": instance_id_values(s)})

    out = laspy.read(buf)
    np.testing.assert_array_equal(np.asarray(out["source_id"]), EXPECTED_INSTANCE)
    extra = set(out.point_format.extra_dimension_names)
    assert "InstanceId" not in extra
    assert "Segmentation" not in extra
    np.testing.assert_array_equal(np.asarray(out["keep_me"]), np.full(N, 42))


def test_build_dim_values_rejects_bad_specs():
    s = _make_session()
    with pytest.raises(ValueError, match="Unknown dim semantic"):
        build_dim_values(s, {"InstanceId": "bogus"})
    with pytest.raises(ValueError, match="Empty dimension name"):
        build_dim_values(s, {"  ": "instance_id"})
    with pytest.raises(ValueError, match="must be an object"):
        build_dim_values(s, ["InstanceId"])


def test_export_rejects_length_mismatch():
    s = _make_session()
    with pytest.raises(ValueError, match="does not match"):
        export_modified_las(s, {"InstanceId": np.zeros(N + 1, dtype=np.int64)})


# -----------------------------------------------------------------------
# Endpoint level (Flask test client)
# -----------------------------------------------------------------------

def _client_with_session(monkeypatch, session):
    from pc_labeling import server
    from pc_labeling.session import SessionManager

    manager = SessionManager()
    manager._sessions[session_id] = session
    monkeypatch.setattr(server, "sessions", manager)
    return server.app.test_client()


session_id = "multidim"


def test_save_to_disk_curated_with_dims(monkeypatch, tmp_path):
    s = _make_session()
    client = _client_with_session(monkeypatch, s)

    resp = client.post(
        f"/api/save_to_disk/{session_id}",
        json={
            "out_dir": str(tmp_path),
            "dims": {"InstanceId": "instance_id", "Segmentation": "class_id"},
        },
    )
    assert resp.status_code == 200
    assert resp.json["drop_classification"] is True

    out = laspy.read(resp.json["path"])
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), EXPECTED_INSTANCE)
    np.testing.assert_array_equal(np.asarray(out["Segmentation"]), EXPECTED_CLASS)
    np.testing.assert_array_equal(np.asarray(out["keep_me"]), np.full(N, 42))
    np.testing.assert_array_equal(np.asarray(out["source_id"]), np.arange(N))


def test_save_to_disk_curated_with_dims_needs_no_source_dim(monkeypatch, tmp_path):
    # Label-from-scratch workflow: no dimension was loaded, the export adds
    # Segmentation + InstanceId as new extra dims.
    s = _make_session(source_dimension=None)
    client = _client_with_session(monkeypatch, s)

    resp = client.post(
        f"/api/save_to_disk/{session_id}",
        json={
            "out_dir": str(tmp_path),
            "dims": {"InstanceId": "instance_id", "Segmentation": "class_id"},
        },
    )
    assert resp.status_code == 200
    out = laspy.read(resp.json["path"])
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), EXPECTED_INSTANCE)
    np.testing.assert_array_equal(np.asarray(out["Segmentation"]), EXPECTED_CLASS)
    np.testing.assert_array_equal(np.asarray(out["keep_me"]), np.full(N, 42))


def test_save_to_disk_curated_default_dims(monkeypatch, tmp_path):
    # No dims in the body → default write set (Segmentation + InstanceId),
    # no source dimension required.
    s = _make_session(source_dimension=None)
    client = _client_with_session(monkeypatch, s)

    resp = client.post(
        f"/api/save_to_disk/{session_id}",
        json={"out_dir": str(tmp_path)},
    )
    assert resp.status_code == 200
    out = laspy.read(resp.json["path"])
    np.testing.assert_array_equal(np.asarray(out["Segmentation"]), EXPECTED_CLASS)
    np.testing.assert_array_equal(np.asarray(out["InstanceId"]), EXPECTED_INSTANCE)
    np.testing.assert_array_equal(np.asarray(out["source_id"]), np.arange(N))


def test_save_to_disk_curated_explicit_source_dim_write(monkeypatch, tmp_path):
    # Batch review: dims={"source_id": "instance_id"} writes the corrected IDs
    # back into the loaded source dimension only.
    s = _make_session()
    client = _client_with_session(monkeypatch, s)

    resp = client.post(
        f"/api/save_to_disk/{session_id}",
        json={"out_dir": str(tmp_path),
              "dims": {"source_id": "instance_id"}},
    )
    assert resp.status_code == 200
    out = laspy.read(resp.json["path"])
    np.testing.assert_array_equal(np.asarray(out["source_id"]), EXPECTED_INSTANCE)
    extra = set(out.point_format.extra_dimension_names)
    assert "InstanceId" not in extra
    assert "Segmentation" not in extra


def test_save_to_disk_rejects_unknown_semantic(monkeypatch, tmp_path):
    s = _make_session()
    client = _client_with_session(monkeypatch, s)

    resp = client.post(
        f"/api/save_to_disk/{session_id}",
        json={"out_dir": str(tmp_path),
              "dims": {"InstanceId": "bogus"}},
    )
    assert resp.status_code == 400
    assert "Unknown dim semantic" in resp.json["error"]
