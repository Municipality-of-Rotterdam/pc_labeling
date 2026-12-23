import base64

import numpy as np

from pc_labeling import server
from pc_labeling.session import Label, SessionManager


def _make_session():
    manager = SessionManager()
    session = manager.create(
        "seqtest",
        {
            "xyz": np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                dtype=np.float64,
            ),
            "colors": None,
            "intensity": None,
            "raw": None,
        },
        "test.las",
    )
    session._subsample_cache = np.arange(3)
    return manager, session


def _decode_pending(payload):
    return np.frombuffer(base64.b64decode(payload["pending_idx"]), dtype=np.uint32)


def test_duplicate_and_stale_lasso_return_completed_authoritative_response(monkeypatch):
    manager, session = _make_session()
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()

    first = client.post(
        "/api/select_points/seqtest",
        json={"req_seq": 10, "indices": [0]},
    )
    assert first.status_code == 200
    assert first.json["seq"] == 10
    assert _decode_pending(first.json).tolist() == [0]

    # A tunnel retry carries the same sequence. Its different body must not be
    # applied, and it must receive the complete cached response (including indices).
    duplicate = client.post(
        "/api/select_points/seqtest",
        json={"req_seq": 10, "indices": [1]},
    )
    assert duplicate.status_code == 200
    assert duplicate.json["retry"] is True
    assert duplicate.json["seq"] == 10
    assert _decode_pending(duplicate.json).tolist() == [0]
    assert np.flatnonzero(session.pending_point_mask).tolist() == [0]

    # An older request gets the authoritative sequence, allowing the browser to
    # reject it instead of interpreting a missing pending_idx as an empty selection.
    stale = client.post(
        "/api/select_points/seqtest",
        json={"req_seq": 9, "indices": [2]},
    )
    assert stale.status_code == 200
    assert stale.json["seq"] == 10
    assert "pending_idx" in stale.json
    assert _decode_pending(stale.json).tolist() == [0]


def test_higher_sequence_applies_after_previous_edit(monkeypatch):
    manager, session = _make_session()
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()

    client.post("/api/select_points/seqtest", json={"req_seq": 20, "indices": [0]})
    second = client.post(
        "/api/select_points/seqtest",
        json={"req_seq": 21, "indices": [1, 2]},
    )

    assert second.status_code == 200
    assert second.json["seq"] == 21
    assert _decode_pending(second.json).tolist() == [1, 2]
    assert np.flatnonzero(session.pending_point_mask).tolist() == [1, 2]


def test_reentering_edit_mode_uses_next_sequence_and_keeps_cyan_indices(monkeypatch):
    manager, session = _make_session()
    session.labels[1] = Label(
        class_name="tree",
        point_mask=np.array([True, True, False]),
        color=[65, 105, 225],
    )
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()

    assert client.post("/api/load_label/seqtest/1").status_code == 200
    first_edit = client.post(
        "/api/refine_selection/seqtest",
        json={"req_seq": 30, "instance_id": 1, "mode": "subtract", "indices": [0]},
    )
    assert first_edit.json["seq"] == 30
    assert _decode_pending(first_edit.json).tolist() == [1]

    # Simulate leaving and selecting the same tree again without discarding. The
    # browser-level counter advances and the instance-scoped staged edit survives.
    assert client.post("/api/load_label/seqtest/1").status_code == 200
    second_edit = client.post(
        "/api/refine_selection/seqtest",
        json={"req_seq": 31, "instance_id": 1, "mode": "add", "indices": [2]},
    )
    assert second_edit.json["seq"] == 31
    assert _decode_pending(second_edit.json).tolist() == [1, 2]


def test_accept_uses_edited_instance_mask_after_another_instance_load(monkeypatch):
    manager, session = _make_session()
    session.labels[4] = Label(
        class_name="source_id_4",
        point_mask=np.array([True, True, False]),
        color=[65, 105, 225],
    )
    session.labels[5] = Label(
        class_name="source_id_5",
        point_mask=np.array([False, False, True]),
        color=[50, 205, 50],
    )
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()

    client.post("/api/load_label/seqtest/4")
    refined = client.post(
        "/api/refine_selection/seqtest",
        json={"req_seq": 40, "instance_id": 4, "mode": "subtract", "indices": [0]},
    )
    assert refined.status_code == 200
    assert _decode_pending(refined.json).tolist() == [1]

    # Reproduce the tunnel race from the production log: a delayed load for #5
    # becomes the shared pending owner immediately before Accept #4 arrives.
    client.post("/api/load_label/seqtest/5")
    assert session._pending_owner == 5

    accepted = client.post(
        "/api/label/seqtest",
        json={"instance_id": 4, "class": "source_id_4"},
    )
    assert accepted.status_code == 200
    assert accepted.json["instance_id"] == 4
    assert np.flatnonzero(session.labels[4].point_mask).tolist() == [1]
    assert np.flatnonzero(session.labels[5].point_mask).tolist() == [2]


def test_add_unclaimed_excludes_other_instances_and_dropped_points(monkeypatch):
    manager, session = _make_session()
    session.labels[1] = Label("tree", np.array([True, False, False]), [1, 2, 3])
    session.labels[2] = Label("tree", np.array([False, True, False]), [4, 5, 6])
    session.drop_mask = np.array([False, False, True])
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()

    client.post("/api/load_label/seqtest/1")
    response = client.post(
        "/api/refine_selection/seqtest",
        json={"req_seq": 50, "instance_id": 1, "mode": "add_unclaimed", "indices": [0, 1, 2]},
    )

    assert response.status_code == 200
    assert _decode_pending(response.json).tolist() == [0]


def test_commit_invalidates_other_staged_masks(monkeypatch):
    manager, session = _make_session()
    session.labels[1] = Label("tree", np.array([True, False, False]), [1, 2, 3])
    session.labels[2] = Label("tree", np.array([False, True, False]), [4, 5, 6])
    session._pending_edits[2] = np.array([False, True, True])
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()

    client.post("/api/load_label/seqtest/1")
    accepted = client.post("/api/label/seqtest", json={"instance_id": 1, "class": "tree"})

    assert accepted.status_code == 200
    assert session._pending_edits == {}
