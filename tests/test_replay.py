"""Edits resent with the same X-Request-Id are applied once."""

import threading
import time

import numpy as np

from pc_labeling import server
from pc_labeling.session import Label
from test_full_resolution_io import make_session


def test_resent_delete_replays_the_first_reply(monkeypatch, capsys):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label("streetlight", np.ones(s.n_points, bool), [1, 2, 3])
    first = client.delete("/api/label/full/1", headers={"X-Request-Id": "del-1"})
    assert first.status_code == 200 and 1 not in s.labels
    again = client.delete("/api/label/full/1", headers={"X-Request-Id": "del-1"})
    assert again.status_code == 200 and again.headers["X-Replayed"] == "1"
    assert again.data == first.data
    assert capsys.readouterr().out.count("LABEL   delete") == 1  # ran once
    client.delete(
        "/api/label/full/1", headers={"X-Request-Id": "del-2"}
    )  # a new ID runs
    assert capsys.readouterr().out.count("LABEL   delete") == 1


def test_resend_while_running_answers_request_running(monkeypatch):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label("streetlight", np.ones(s.n_points, bool), [1, 2, 3])
    s._lasso_lock.acquire()  # hold the tile so the first copy waits inside
    result = {}
    worker = threading.Thread(
        target=lambda: result.setdefault(
            "r", client.delete("/api/label/full/1", headers={"X-Request-Id": "del-3"})
        )
    )
    worker.start()
    try:
        time.sleep(0.3)
        busy = server.app.test_client().delete(
            "/api/label/full/1", headers={"X-Request-Id": "del-3"}
        )
        assert busy.status_code == 409 and busy.json["code"] == "request_running"
    finally:
        s._lasso_lock.release()
    worker.join(10)
    assert result["r"].status_code == 200
    replay = client.delete("/api/label/full/1", headers={"X-Request-Id": "del-3"})
    assert replay.status_code == 200 and replay.headers["X-Replayed"] == "1"


def test_busy_reply_is_not_stored(monkeypatch):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label("streetlight", np.ones(s.n_points, bool), [1, 2, 3])
    monkeypatch.setattr("pc_labeling.operations.WRITE_WAIT_SECONDS", 0.1)
    s._lasso_lock.acquire()
    try:
        busy = []
        t = threading.Thread(
            target=lambda: busy.append(
                client.delete("/api/label/full/1", headers={"X-Request-Id": "del-4"})
            )
        )
        t.start()
        t.join(10)
    finally:
        s._lasso_lock.release()
    assert busy[0].status_code == 409 and busy[0].json["code"] == "tile_busy"
    again = client.delete("/api/label/full/1", headers={"X-Request-Id": "del-4"})
    assert (
        again.status_code == 200
        and "X-Replayed" not in again.headers
        and 1 not in s.labels
    )


def test_requests_without_id_are_untouched(monkeypatch, capsys):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label("streetlight", np.ones(s.n_points, bool), [1, 2, 3])
    for _ in range(2):
        response = client.delete("/api/label/full/1")
        assert response.status_code == 200 and "X-Replayed" not in response.headers
    assert capsys.readouterr().out.count("LABEL   delete") == 2
