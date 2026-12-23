"""Colour refreshes send only changed points; point instances are gzipped."""

import gzip
import struct

import numpy as np

from pc_labeling import server
from pc_labeling.session import Label
from test_full_resolution_io import make_session


def _parse(payload):
    magic, token, base, n, k = struct.unpack_from("<5I", payload)
    assert magic == server.COLORS_MAGIC
    if base == 0:
        return (
            token,
            base,
            np.frombuffer(payload, np.uint8, n * 3, 20).reshape(n, 3),
            None,
        )
    idx = np.frombuffer(payload, "<u4", k, 20)
    vals = np.frombuffer(payload, np.uint8, k * 3, 20 + 4 * k).reshape(k, 3)
    return token, base, vals, idx


def test_refresh_after_an_edit_sends_only_the_changed_points(monkeypatch):
    s, client = make_session(monkeypatch, n=200)
    first = client.get("/api/colors/full?mode=height&delta=1")
    token, base, full, _ = _parse(first.data)
    assert base == 0 and len(full) == 200
    mask = np.zeros(200, bool)
    mask[:5] = True
    s.labels[1] = Label("streetlight", mask, [255, 0, 0])
    second = client.get(f"/api/colors/full?mode=height&delta=1&base={token}")
    token2, base2, vals, idx = _parse(second.data)
    assert base2 == token and token2 != token
    assert len(idx) == 5 and len(second.data) < len(first.data) / 5
    patched = full.copy()
    patched[idx] = vals
    plain = client.get(
        "/api/colors/full?mode=height"
    )  # the old full format is unchanged
    np.testing.assert_array_equal(
        patched, np.frombuffer(plain.data, np.uint8, 600, 4).reshape(200, 3)
    )


def test_unknown_base_and_large_changes_get_the_full_array(monkeypatch):
    s, client = make_session(monkeypatch, n=200)
    assert (
        _parse(client.get("/api/colors/full?mode=height&delta=1&base=999999").data)[1]
        == 0
    )
    token = _parse(client.get("/api/colors/full?mode=height&delta=1").data)[0]
    s.labels[1] = Label(
        "streetlight", np.ones(200, bool), [255, 0, 0]
    )  # every point changes
    assert (
        _parse(client.get(f"/api/colors/full?mode=height&delta=1&base={token}").data)[1]
        == 0
    )
    for _ in range(server._SENT_COLORS_KEPT + 1):  # old tokens are dropped
        client.get("/api/colors/full?mode=height&delta=1")
    assert (
        _parse(client.get(f"/api/colors/full?mode=height&delta=1&base={token}").data)[1]
        == 0
    )
    assert len(s._sent_colors) == server._SENT_COLORS_KEPT


def test_point_instances_are_gzipped_when_accepted(monkeypatch):
    s, client = make_session(monkeypatch, n=20_000)
    mask = np.zeros(20_000, bool)
    mask[:100] = True
    s.labels[3] = Label("streetlight", mask, [1, 2, 3])
    plain = client.get("/api/point_instances/full")
    zipped = client.get(
        "/api/point_instances/full", headers={"Accept-Encoding": "gzip"}
    )
    assert "Content-Encoding" not in plain.headers
    assert (
        zipped.headers["Content-Encoding"] == "gzip"
        and len(zipped.data) < len(plain.data) / 10
    )
    assert gzip.decompress(zipped.data) == plain.data
