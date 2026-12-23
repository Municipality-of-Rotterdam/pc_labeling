"""Edits wait for a running read and take priority over new reads of the same tile."""

import threading
import time

import numpy as np

from pc_labeling import server
from pc_labeling.session import Session


def _session():
    xyz = np.zeros((4, 3))
    return Session(xyz=xyz, colors=None, intensity=None, raw=None, filename="t.las")


def test_edit_waits_for_a_running_read_and_blocks_new_reads():
    s = _session()
    server.sessions._sessions["prio"] = s
    server.sessions._last_access["prio"] = time.monotonic()
    client = server.app.test_client()
    try:
        s._lasso_lock.acquire()                     # a read in progress
        result = {}

        def edit():
            result["status"] = client.delete("/api/pending/prio").status_code

        worker = threading.Thread(target=edit)
        worker.start()
        time.sleep(0.3)                             # the edit is now waiting
        read = client.get("/api/labels/prio")
        assert read.status_code == 409               # new reads step aside
        s._lasso_lock.release()                      # the read finishes
        worker.join(5)
        assert result["status"] == 200               # the edit ran instead of failing
        assert client.get("/api/labels/prio").status_code == 200
    finally:
        server.sessions._sessions.pop("prio", None)
        server.sessions._last_access.pop("prio", None)
