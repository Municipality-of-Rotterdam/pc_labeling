"""A tile without objects can be saved as background only; ignored points stay ignored."""

import subprocess
from pathlib import Path

import laspy
import numpy as np
import pytest

from pc_labeling import server
from pc_labeling.session import SessionManager


def test_background_save_needs_a_field_and_a_second_click_on_the_same_tile():
    source = (Path(__file__).parents[1] / "src/pc_labeling/static/app.js").read_text()
    start = source.index("const BACKGROUND_SAVE_CONFIRM_MS")
    end = source.index("\n}\n", source.index("function backgroundSaveDecision")) + 3
    checks = r"""
const assert = require('node:assert/strict');
// Objects present: save at once.
assert.deepEqual(backgroundSaveDecision(null, 'a', 2, true, 0), {save: true, armed: null});
// No field loaded: refuse, so ignored points are never overwritten.
assert.equal(backgroundSaveDecision(null, 'a', 0, false, 0).needsField, true);
assert.equal(backgroundSaveDecision({tile: 'a', at: 0}, 'a', 0, false, 1).save, false);
// First click arms, second click on the same tile saves.
const first = backgroundSaveDecision(null, 'a', 0, true, 1000);
assert.equal(first.save, false);
assert.deepEqual(first.armed, {tile: 'a', at: 1000});
assert.deepEqual(backgroundSaveDecision(first.armed, 'a', 0, true, 2000), {save: true, armed: null});
// Another tile or a late second click asks again.
assert.equal(backgroundSaveDecision(first.armed, 'b', 0, true, 2000).save, false);
assert.equal(backgroundSaveDecision(first.armed, 'a', 0, true, 1000 + BACKGROUND_SAVE_CONFIRM_MS).save, false);
"""
    subprocess.run(["node", "-e", source[start:end] + checks], check=True)


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_background_only_save_keeps_ignored_points(monkeypatch, tmp_path, dtype):
    las = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
    las.x = np.arange(4, dtype=float)
    las.y = np.zeros(4)
    las.z = np.ones(4)
    las.add_extra_dim(laspy.ExtraBytesParams(name="r3_pred_id", type=dtype))
    ignore = -1 if np.issubdtype(dtype, np.signedinteger) else np.iinfo(dtype).max
    las.r3_pred_id = np.array([0, ignore, 0, ignore], dtype=dtype)
    source = tmp_path / "bg.las"
    las.write(source)
    las = laspy.read(source)
    manager = SessionManager()
    session = manager.create(
        "bg", {"xyz": las.xyz, "colors": None, "intensity": None, "raw": las}, "bg.las"
    )
    session.source_path = str(source)
    monkeypatch.setattr(server, "sessions", manager)
    client = server.app.test_client()
    loaded = client.post("/api/load_dimension/bg", json={"dimension": "r3_pred_id"})
    assert loaded.status_code == 200
    assert loaded.json["labels"] == [] and loaded.json["n_ignored"] == 2

    saved = client.post(
        "/api/save_to_disk/bg",
        json={
            "out_dir": str(tmp_path / "out"),
            "stem": "bg",
            "dims": {"r3_pred_id": "instance_id"},
        },
    )
    assert saved.status_code == 200, saved.json
    out = laspy.read(saved.json["path"])
    np.testing.assert_array_equal(out.r3_pred_id, [0, ignore, 0, ignore])
