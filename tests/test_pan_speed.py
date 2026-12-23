"""Right-drag panning moves the point under the cursor along with the mouse."""

import subprocess
from pathlib import Path

APP = Path(__file__).parents[1] / "src/pc_labeling/static/app.js"


def _function(source: str, name: str) -> str:
    start = source.index(f"function {name}")
    return source[start : source.index("\n}\n", start) + 3]


def test_pan_speed_follows_the_grabbed_point():
    source = APP.read_text()
    checks = r"""
const assert = require('node:assert/strict');
// OrbitControls pans in proportion to the orbit-centre distance; the factor turns
// that into the depth of the grabbed point.
assert.equal(panSpeedFor(60, 60), 1);
assert.equal(panSpeedFor(30, 1), 30);   // zoomed through: centre 1 m ahead, wall 30 m away
assert.equal(panSpeedFor(2, 40), 0.05); // grabbing something close: slow
assert.equal(panSpeedFor(0, 5), 1);     // nothing under the cursor: OrbitControls' own
"""
    subprocess.run(["node", "-e", _function(source, "panSpeedFor") + checks], check=True)


def test_nearest_depth_on_ray():
    source = APP.read_text()
    checks = r"""
const assert = require('node:assert/strict');
const o = {x: 0, y: 0, z: 0}, d = {x: 0, y: 1, z: 0};
// a point 10 m ahead on the ray, one 5 m ahead but far off to the side, one behind
const pos = new Float32Array([0, 10, 0.05,   3, 5, 0,   0, -2, 0]);
assert.ok(Math.abs(nearestDepthOnRay(pos, o, d) - 10) < 1e-6);
assert.equal(nearestDepthOnRay(new Float32Array([5, 5, 0]), o, d), 0);   // nothing in the cone
// the nearest of several points on the ray wins
assert.ok(Math.abs(nearestDepthOnRay(new Float32Array([0, 20, 0, 0, 7, 0]), o, d) - 7) < 1e-6);
"""
    subprocess.run(
        ["node", "-e", _function(source, "nearestDepthOnRay") + checks], check=True
    )


def test_pan_speed_is_set_at_each_drag_start_from_the_point_under_the_cursor():
    source = APP.read_text()
    assert 'controls.addEventListener("start"' in source
    assert "controls.panSpeed = panSpeedFor(depth" in source
    assert "{ capture: true }" in source
