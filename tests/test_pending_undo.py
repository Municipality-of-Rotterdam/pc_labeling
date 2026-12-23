"""Step-wise undo of an open selection / object edit (one lasso per Ctrl+Z)."""
import numpy as np

from pc_labeling import server
from pc_labeling.session import Label, SessionManager


def _client(monkeypatch, sid="pu"):
    manager = SessionManager()
    session = manager.create(sid, {"xyz": np.arange(15, dtype=np.float64).reshape(5, 3),
                                   "colors": None, "intensity": None, "raw": None}, "t.las")
    session._subsample_cache = np.arange(5)
    monkeypatch.setattr(server, "sessions", manager)
    return server.app.test_client(), session


def _sel(session):
    return np.flatnonzero(session.pending_point_mask).tolist() if session.pending_point_mask is not None else None


def test_edit_undo_steps_back_one_lasso_at_a_time(monkeypatch):
    client, session = _client(monkeypatch)
    session.labels[1] = Label(class_name="streetlight", point_mask=np.array([1, 1, 0, 0, 0], bool), color=[1, 2, 3])
    client.post("/api/load_label/pu/1")
    r1 = client.post("/api/refine_selection/pu", json={"req_seq": 1, "instance_id": 1, "mode": "add", "indices": [2]})
    r2 = client.post("/api/refine_selection/pu", json={"req_seq": 2, "instance_id": 1, "mode": "subtract", "indices": [0]})
    assert r1.json["pending_steps"] == 1 and r2.json["pending_steps"] == 2
    assert _sel(session) == [1, 2]

    u = client.post("/api/pending_undo/pu").json
    assert u["undone"] and u["n_points"] == 3 and u["pending_steps"] == 1 and u["instance_id"] == 1
    assert _sel(session) == [0, 1, 2]
    assert np.flatnonzero(session._pending_edits[1]).tolist() == [0, 1, 2]

    u = client.post("/api/pending_undo/pu").json
    assert u["undone"] and _sel(session) == [0, 1] and u["pending_steps"] == 0
    assert client.post("/api/pending_undo/pu").json["undone"] is False

    # The committed object was never touched; accept commits the restored state.
    assert np.flatnonzero(session.labels[1].point_mask).tolist() == [0, 1]
    client.post("/api/refine_selection/pu", json={"req_seq": 3, "instance_id": 1, "mode": "add", "indices": [4]})
    client.post("/api/label/pu", json={"class": "streetlight", "instance_id": 1})
    assert np.flatnonzero(session.labels[1].point_mask).tolist() == [0, 1, 4]
    assert session._pending_history == []


def test_new_selection_undo_returns_to_previous_lasso_then_nothing(monkeypatch):
    client, session = _client(monkeypatch)
    client.post("/api/select_points/pu", json={"req_seq": 1, "indices": [0, 1]})
    client.post("/api/refine_selection/pu", json={"req_seq": 2, "mode": "add", "indices": [3]})
    assert _sel(session) == [0, 1, 3]
    assert client.post("/api/pending_undo/pu").json["n_points"] == 2
    u = client.post("/api/pending_undo/pu").json
    assert u["undone"] and u["n_points"] == 0 and session.pending_point_mask is None


def test_discard_and_delete_clear_step_history(monkeypatch):
    client, session = _client(monkeypatch)
    client.post("/api/select_points/pu", json={"req_seq": 1, "indices": [0]})
    client.delete("/api/pending/pu")
    assert client.post("/api/pending_undo/pu").json["undone"] is False
