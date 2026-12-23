"""Lasso add/remove, background, CSF and reload cover even undisplayed points."""

import json

import laspy
import numpy as np

from pc_labeling import server
from pc_labeling.session import Label
from test_full_resolution_io import make_session

POLY = [[0, 0], [100, 0], [100, 100], [0, 100]]
LEFT = [[0, 0], [50, 0], [50, 100], [0, 100]]
VP = np.eye(4).ravel().tolist()


def request(polygon=POLY, seq=1):
    return {"polygon": polygon, "vp": VP, "width": 100, "height": 100, "req_seq": seq}


def test_lasso_add_subtract_and_background_include_invisible_points(
    monkeypatch, tmp_path
):
    s, client = make_session(monkeypatch)
    monkeypatch.setattr(server, "_MAX_3D_PTS", 2)
    displayed = server._subsample_idx(s)
    assert len(displayed) == 2 and s.n_points == 10
    response = client.post("/api/select_points/full", json=request())
    assert response.status_code == 200
    assert response.json["n_points"] == 10
    assert client.post("/api/label/full", json={"class": "streetlight"}).status_code == 200
    iid = next(iter(s.labels))
    response = client.post(
        "/api/refine_selection/full",
        json={**request(LEFT, 2), "mode": "subtract", "instance_id": iid},
    )
    assert response.status_code == 200
    expected = s.xyz[:, 0] > 0
    np.testing.assert_array_equal(s.pending_point_mask, expected)
    assert np.any(
        ~expected[np.setdiff1d(np.arange(10), displayed)]
    ), "removal must reach undisplayed points"
    response = client.post(
        "/api/refine_selection/full",
        json={**request(POLY, 3), "mode": "add", "instance_id": iid},
    )
    assert response.status_code == 200 and s.pending_point_mask.all()
    response = client.post("/api/set_background/full")
    assert response.status_code == 200 and not any(
        label.point_mask.any() for label in s.labels.values()
    )
    saved = client.post(
        "/api/save_to_disk/full", json={"out_dir": str(tmp_path)}
    )
    assert saved.status_code == 200
    out = laspy.read(saved.json["path"])
    assert len(out.points) == 10
    np.testing.assert_array_equal(out["InstanceId"], np.zeros(10))
    np.testing.assert_array_equal(out["source_id"], np.arange(10))


def test_csf_removes_all_matching_object_points_not_just_displayed(monkeypatch):
    s, client = make_session(monkeypatch)
    monkeypatch.setattr(server, "_MAX_3D_PTS", 2)
    s.labels[1] = Label("streetlight", np.ones(10, bool), [1, 2, 3])

    def full_ground(session, *args):
        assert session.n_points == 10
        return np.arange(10) % 2 == 0

    monkeypatch.setattr(server, "_tile_ground", full_ground)
    response = client.post("/api/filter_ground_label/full", json={"instance_id": 1})
    assert response.status_code == 200 and response.json["n_removed"] == 5
    np.testing.assert_array_equal(s.pending_point_mask, np.arange(10) % 2 == 1)


def test_sampled_index_only_lasso_is_rejected_without_changing_selection(monkeypatch):
    s, client = make_session(monkeypatch)
    monkeypatch.setattr(server, "_MAX_3D_PTS", 2)
    s.pending_point_mask = np.ones(10, bool)
    for endpoint in ["select_points", "refine_selection"]:
        response = client.post(
            "/api/" + endpoint + "/full", json={"indices": [0, 1], "mode": "subtract"}
        )
        assert response.status_code == 400
        assert "polygon and camera" in response.json["error"]
        assert s.pending_point_mask.all()


def test_legacy_json_original_indices_restore_all_points(monkeypatch, tmp_path):
    s, client = make_session(monkeypatch)
    monkeypatch.setattr(server, "_MAX_3D_PTS", 2)
    path = tmp_path / "legacy_labels.json"
    path.write_text(
        json.dumps(
            {
                "n_points_total": 10,
                "labels": [
                    {
                        "instance_id": 1,
                        "class": "streetlight",
                        "color": [1, 2, 3],
                        "point_indices": list(range(10)),
                    }
                ],
            }
        )
    )
    response = client.post("/api/load_labels/full", json={"path": str(path)})
    assert response.status_code == 200
    assert s.labels[1].point_mask.all() and s.n_points == 10
