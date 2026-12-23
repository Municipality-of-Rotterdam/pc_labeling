"""Accept runs as an operation: a resent request (same ID) saves the object once."""
import time

import numpy as np

from test_full_resolution_io import make_session

VP = np.eye(4).ravel().tolist()
POLY = [[0, 0], [100, 0], [100, 100], [0, 100]]


def _wait(client, op):
    for _ in range(200):
        task = client.get(f"/api/operations/{op}").get_json()
        if task["status"] == "done":
            return task
        time.sleep(0.02)
    raise AssertionError("operation did not finish")


def test_resent_accept_with_same_operation_id_saves_once(monkeypatch):
    s, client = make_session(monkeypatch)
    sel = client.post("/api/select_points/full",
                      json={"polygon": POLY, "vp": VP, "width": 100, "height": 100, "req_seq": 1})
    assert sel.status_code == 200 and sel.json["n_points"] == 10
    body = {"class": "streetlight", "operation_id": "accept-1"}
    assert client.post("/api/label/full", json=body).status_code == 202
    task = _wait(client, "accept-1")
    assert task["http_status"] == 200 and task["result"]["n_points"] == 10
    # The reply was lost in the tunnel: the client sends the same request again.
    again = client.post("/api/label/full", json=body)
    assert again.status_code == 202 and again.json["operation_id"] == "accept-1"
    assert _wait(client, "accept-1")["result"]["instance_id"] == task["result"]["instance_id"]
    assert len(s.labels) == 1


def test_accept_without_pending_selection_reports_the_error(monkeypatch):
    s, client = make_session(monkeypatch)
    assert client.post("/api/label/full", json={"class": "streetlight", "operation_id": "accept-2"}).status_code == 202
    task = _wait(client, "accept-2")
    assert task["http_status"] == 400 and "No pending selection" in task["result"]["error"]
    assert not s.labels
