"""Loading a field as objects runs as an operation; a resent request runs once."""
import time

from test_full_resolution_io import make_session


def _wait(client, op):
    for _ in range(200):
        task = client.get(f"/api/operations/{op}").get_json()
        if task["status"] == "done":
            return task
        time.sleep(0.02)
    raise AssertionError("operation did not finish")


def test_load_dimension_as_operation_and_resend(monkeypatch):
    s, client = make_session(monkeypatch)
    body = {"dimension": "source_id", "class_dim": "", "operation_id": "dim-1"}
    assert client.post("/api/load_dimension/full", json=body).status_code == 202
    task = _wait(client, "dim-1")
    assert task["http_status"] == 200 and task["result"]["dimension"] == "source_id"
    labels = dict(s.labels)
    again = client.post("/api/load_dimension/full", json=body)   # reply lost: sent again
    assert again.status_code == 202 and _wait(client, "dim-1")["result"] == task["result"]
    assert s.labels.keys() == labels.keys()


def test_load_dimension_operation_reports_errors(monkeypatch):
    s, client = make_session(monkeypatch)
    client.post("/api/load_dimension/full", json={"dimension": "", "operation_id": "dim-2"})
    task = _wait(client, "dim-2")
    assert task["http_status"] == 400 and "dimension required" in task["result"]["error"]
