"""3D colours: height vs RGB mode, tinting, and per-object colours."""

import numpy as np

from pc_labeling.session import Label, Session, SessionManager

N = 6


def _session(with_colors=True):
    xyz = np.zeros((N, 3))
    xyz[:, 2] = np.arange(N)
    colors = np.full((N, 3), 100, dtype=np.uint8) if with_colors else None
    s = Session(xyz=xyz, colors=colors, intensity=None, raw=None, filename="t.las")
    m = np.zeros(N, dtype=bool)
    m[0:2] = True
    s.labels[1] = Label(class_name="streetlight", point_mask=m, color=[200, 0, 0])
    s.pending_point_mask = np.zeros(N, dtype=bool)
    s.pending_point_mask[2] = True
    return s


def test_rgb_mode_tints_unchecked_objects_and_selection():
    from pc_labeling.server import _point_colors
    s = _session()
    rgb = _point_colors(s, np.arange(N), mode="rgb")
    # Imported, not validated: 65% real (100) + 35% class colour (200, 0, 0).
    assert rgb[0].tolist() == [135, 65, 65]
    assert rgb[2].tolist() == [50, 160, 178]     # selection: half real, half cyan
    assert rgb[3].tolist() == [100, 100, 100]    # unlabeled → real colour


def test_rgb_mode_solid_for_validated_or_your_objects():
    from pc_labeling.server import _point_colors
    s = _session()
    assert _point_colors(s, np.arange(N), mode="rgb", validated_ids={1})[0].tolist() == [200, 0, 0]
    s.touched.add(1)
    assert _point_colors(s, np.arange(N), mode="rgb")[0].tolist() == [200, 0, 0]


def test_height_mode_unchanged_and_rgb_fallback():
    from pc_labeling.server import _point_colors
    s = _session()
    height = _point_colors(s, np.arange(N))
    assert height[0].tolist() == [200, 0, 0]     # solid label colour
    assert height[2].tolist() == [0, 220, 255]   # solid cyan
    # A cloud without colours falls back to height colours in RGB mode.
    s2 = _session(with_colors=False)
    assert np.array_equal(_point_colors(s2, np.arange(N), mode="rgb"),
                          _point_colors(s2, np.arange(N)))


def test_show_pending_false_leaves_selection_out():
    from pc_labeling.server import _point_colors
    s = _session()
    rgb = _point_colors(s, np.arange(N), mode="rgb", show_pending=False)
    assert rgb[2].tolist() == [100, 100, 100]


def test_every_object_gets_a_distinct_colour():
    import colorsys
    import itertools
    from pc_labeling.classes import object_color

    cols = [object_color(i) for i in range(1, 13)]
    assert len({tuple(c) for c in cols}) == len(cols)
    # Clearly different, not just different: no two closer than ~60 (RGB distance).

    def dist(a: tuple[int, ...], b: tuple[int, ...]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

    assert min(dist(a, b) for a, b in itertools.combinations(cols, 2)) > 60
    # Never cyan (that's the selection colour).
    for i in range(1, 200):
        h = colorsys.rgb_to_hls(*(c / 255 for c in object_color(i)))[0] * 360
        assert not 165 <= h <= 215


def test_new_object_gets_its_object_colour(monkeypatch):
    from pc_labeling import server
    from pc_labeling.classes import get_registry, object_color
    mgr = SessionManager()
    monkeypatch.setattr(server, "sessions", mgr)
    monkeypatch.setattr(server, "_autosave_labels", lambda s: None)
    s = _session()
    s.labels.clear()
    mgr._sessions["c"] = s
    get_registry().add("car")
    client = server.app.test_client()
    res = client.post("/api/label/c", json={"class": "car"}).get_json()   # pending = point 2
    assert res["color"] == object_color(res["instance_id"])
    assert res["instance_id"] in s.touched


def test_semantic_rgb_blends_class_color_for_all_instances():
    from pc_labeling.server import _point_colors
    from pc_labeling.classes import semantic_color
    s = _session()
    s.labels[2] = Label('streetlight', np.array([0, 0, 0, 1, 0, 0], dtype=bool), [0, 0, 200])
    s.touched.add(1)
    expected = np.rint(np.array([100, 100, 100]) * .65 + np.array(semantic_color('streetlight')) * .35).astype(np.uint8)
    colors = _point_colors(s, np.arange(N), mode='semantic_rgb', validated_ids={2})
    assert colors[0].tolist() == colors[3].tolist() == expected.tolist()
    assert colors[4].tolist() == [100, 100, 100]
    assert colors[2].tolist() == [50, 160, 178]
    s.colors[3] = [200, 120, 40]
    colors = _point_colors(s, np.arange(N), mode='semantic_rgb', show_pending=False)
    assert colors[3].tolist() == np.rint(s.colors[3] * .65 + np.array(semantic_color('streetlight')) * .35).astype(np.uint8).tolist()


def test_semantic_rgb_without_rgb_uses_solid_semantic_colors():
    from pc_labeling.server import _point_colors
    s = _session(with_colors=False)
    assert np.array_equal(_point_colors(s, np.arange(N), mode='semantic_rgb'),
                          _point_colors(s, np.arange(N), mode='semantic'))


def test_semantic_rgb_hidden_labels_and_edit_context():
    from pc_labeling.server import _point_colors
    s = _session()
    hidden = _point_colors(s, np.arange(N), mode='semantic_rgb', hidden_ids={1})
    assert hidden[0].tolist() == [100, 100, 100]
    isolated = _point_colors(s, np.arange(N), mode='semantic_rgb', isolate=True, context='rgb')
    assert isolated[0].tolist() == [100, 100, 100]   # RGB context: full brightness
    assert isolated[2].tolist() == [50, 160, 178]


def test_browser_semantic_rgb_tint_and_validation_behavior():
    import subprocess
    from pathlib import Path
    source = (Path(__file__).parents[1] / 'src/pc_labeling/static/app.js').read_text()
    start = source.index('function _rgbTintReady(')
    end = source.index('/** Paint the pending selection', start)
    setup = """
const assert = require('node:assert/strict');
const state = {colorMode: 'semantic_rgb', subRgb: new Uint8Array([100,100,100]),
  touched: new Set([1]), validated: new Set([1])};
"""
    checks = """
const colors = new Float32Array(3);
assert(_rgbTintReady(colors));
assert.equal(_isConfirmed(1), false);
_paintPoint(colors, 0, 1, 0, 0, true, TINT_UNCHECKED);
assert(Math.abs(colors[0] - (100 * .65 + 255 * .35) / 255) < 1e-6);
state.hasColors = false;
assert.equal(_rgbTintReady(colors), false);
state.hasColors = true;
state.colorMode = 'rgb';
assert.equal(_isConfirmed(1), true);
state.colorMode = 'semantic';
assert.equal(_rgbTintReady(colors), false);
"""
    subprocess.run(['node', '-e', setup + source[start:end] + checks], check=True)


def test_rgb_overview_can_hide_segments_without_changing_labels(monkeypatch):
    from pc_labeling import server
    import struct
    s = _session()
    manager = SessionManager()
    manager._sessions['overlay'] = s
    monkeypatch.setattr(server, 'sessions', manager)
    client = server.app.test_client()
    original_mask = s.labels[1].point_mask.copy()
    for endpoint, offset in [('colors', 4), ('points', 4 + N * 12)]:
        response = client.get(f'/api/{endpoint}/overlay?mode=rgb_raw&pending=0')
        assert response.status_code == 200
        assert struct.unpack('<I', response.data[:4])[0] == N
        colors = np.frombuffer(response.data[offset:], dtype=np.uint8).reshape(N, 3)
        assert colors[0].tolist() == [100, 100, 100]
        assert colors[3].tolist() == [100, 100, 100]
        # The full points route includes a cyan pending-selection preview.
        if endpoint == 'points':
            assert colors[2].tolist() == [50, 160, 178]
    assert np.array_equal(s.labels[1].point_mask, original_mask)
    restored = server._point_colors(s, np.arange(N), mode='semantic_rgb')
    assert restored[0].tolist() != [100, 100, 100]


def test_segment_visibility_only_affects_rgb_views():
    import subprocess
    from pathlib import Path
    source = (Path(__file__).parents[1] / 'src/pc_labeling/static/app.js').read_text()
    start = source.index('function segmentsHidden()')
    end = source.index('// Keep this palette/hash', start)
    harness = """
const assert = require('node:assert/strict');
const state = {hideSegments: true, colorMode: 'rgb'};
"""
    checks = """
for (const mode of ['rgb', 'semantic_rgb']) {
  state.colorMode = mode;
  assert.equal(effectiveColorMode(), 'rgb_raw');
  state.hideSegments = false;
  assert.equal(effectiveColorMode(), mode);
  state.hideSegments = true;
}
for (const mode of ['height', 'semantic']) {
  state.colorMode = mode;
  assert.equal(segmentsHidden(), false);
  assert.equal(effectiveColorMode(), mode);
}
"""
    subprocess.run(['node', '-e', harness + source[start:end] + checks], check=True)
