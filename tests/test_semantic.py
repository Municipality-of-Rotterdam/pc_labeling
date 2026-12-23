"""Semantic edits transfer ownership across classes and round-trip through undo/export."""
import numpy as np
import pytest
from pc_labeling.session import SessionManager, Label
from pc_labeling import server
from pc_labeling.classes import semantic_color


@pytest.fixture
def semantic_session(monkeypatch):
    manager = SessionManager()
    session = manager.create("semantic", {
        "xyz": np.array([[i, 0, i] for i in range(6)], dtype=float),
        "colors": None, "intensity": None, "raw": None,
    }, "test.laz")
    session.labels[1] = Label("road", np.array([1, 1, 0, 0, 0, 0], dtype=bool), [255, 0, 0])
    session.labels[2] = Label("sidewalk", np.array([0, 0, 1, 1, 0, 0], dtype=bool), [0, 255, 0])
    session._next_id = 3
    session.pending_point_mask = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    session.drop_mask = np.array([0, 0, 0, 0, 1, 0], dtype=bool)
    monkeypatch.setattr(server, "sessions", manager)
    monkeypatch.setattr(server, "_autosave_labels", lambda s: None)
    monkeypatch.setattr(server, "_undo_stacks", {})
    monkeypatch.setattr(server, "_redo_stacks", {})
    return server.app.test_client(), session


def test_transfer_preserves_other_points_and_undo_redo(semantic_session):
    client, s = semantic_session
    response = client.post("/api/semantic_label/semantic", json={"class": "main road"})
    assert response.status_code == 200
    assert s.labels[1].point_mask.tolist() == [True, False, False, False, False, False]
    assert s.labels[2].point_mask.tolist() == [False, False, False, True, False, False]
    assert s.labels[3].class_name == "main_road"
    assert s.labels[3].point_mask.tolist() == [False, True, True, False, True, False]
    assert not s.drop_mask.any()
    assert s.pending_point_mask is None
    assert client.post("/api/undo/semantic").status_code == 200
    assert 3 not in s.labels
    assert s.labels[1].point_mask.sum() == s.labels[2].point_mask.sum() == 2
    assert s.drop_mask[4]
    assert client.post("/api/redo/semantic").status_code == 200
    assert 3 in s.labels and not s.drop_mask.any()


def test_unlabel_across_classes_and_delete_empty(semantic_session):
    client, s = semantic_session
    s.pending_point_mask[:] = [1, 1, 1, 0, 0, 0]
    response = client.post("/api/set_background/semantic")
    assert response.status_code == 200
    assert response.json["instances_affected"] == 2
    assert 1 not in s.labels
    assert s.labels[2].point_mask.tolist() == [False, False, False, True, False, False]
    client.post("/api/undo/semantic")
    assert s.labels[1].point_mask.sum() == 2
    assert s.labels[2].point_mask.sum() == 2


def test_semantic_colors_match_across_instances(semantic_session):
    _, s = semantic_session
    s.labels[2].class_name = "road"
    colors = server._point_colors(s, np.arange(6), mode="semantic", show_pending=False)
    assert colors[0].tolist() == colors[2].tolist() == semantic_color("road")
    assert not np.array_equal(server._point_colors(s, np.arange(6), show_pending=False)[0],
                              server._point_colors(s, np.arange(6), show_pending=False)[2])


def test_requires_new_nonempty_selection(semantic_session):
    client, s = semantic_session
    s._pending_owner = 1
    assert client.post("/api/semantic_label/semantic", json={"class": "road"}).status_code == 400
    assert s.labels[1].point_mask.sum() == 2
    s._pending_owner = None
    s.pending_point_mask[:] = False
    assert client.post("/api/semantic_label/semantic", json={"class": "road"}).status_code == 400


def test_curated_export_after_transfer_and_removal(semantic_session):
    import laspy
    from pc_labeling.export import export_modified_las
    client, s = semantic_session
    raw = laspy.LasData(laspy.LasHeader(point_format=0, version="1.2"))
    raw.x, raw.y, raw.z = s.xyz.T
    raw.intensity = np.arange(6, dtype=np.uint16) + 40
    s.raw = raw
    client.post("/api/semantic_label/semantic", json={"class": "road"})
    s.pending_point_mask = np.array([1, 0, 1, 0, 0, 0], dtype=bool)
    client.post("/api/set_background/semantic")
    mapping = server._class_map(s)
    buffer, _ = export_modified_las(s, class_map=mapping)
    result = laspy.read(buffer)
    assert list(result["Segmentation"]) == [0, mapping["road"], 0, mapping["sidewalk"], mapping["road"], 0]
    assert list(result["InstanceId"]) == [0, 3, 0, 2, 3, 0]
    assert list(result.intensity) == list(raw.intensity)


def test_transfer_deletes_emptied_instances(semantic_session):
    client, s = semantic_session
    s.pending_point_mask[:] = [1, 1, 1, 1, 0, 0]
    response = client.post("/api/semantic_label/semantic", json={"class": "road"})
    assert response.status_code == 200
    assert set(s.labels) == {3}
    client.post("/api/undo/semantic")
    assert set(s.labels) == {1, 2}
    client.post("/api/redo/semantic")
    assert set(s.labels) == {3}


def test_browser_and_server_semantic_color_parity():
    import json
    import subprocess
    from pathlib import Path
    script = (Path(server.STATIC_DIR) / "app.js").read_text()
    start = script.index("const semanticPalette =")
    end = script.index("// -----------------------------------------------------------------------", start)
    names = ["road", "sidewalk", "main_road", "tree", "éclairage", "道路"]
    code = ("const state = {colorMode: 'semantic'};"
            "const normalizeClassName = s => s.trim().toLowerCase().replace(/\\s+/g, '_');"
            + script[start:end]
            + "console.log(JSON.stringify(" + json.dumps(names)
            + ".map(name => displayColor({class: name, color: [1,2,3]}))));")
    result = subprocess.run(["node", "-e", code], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == [semantic_color(name) for name in names]


def test_class_only_unlabel_preserves_other_classes_and_supports_undo(semantic_session):
    import base64
    client, s = semantic_session
    s.labels[3] = Label("road", np.array([0, 0, 0, 0, 0, 1], dtype=bool), [0, 0, 255])
    s._next_id = 4
    s.pending_point_mask[:] = True  # deliberately imprecise: the whole cloud
    response = client.post("/api/set_background/semantic", json={"class": "road"})
    assert response.status_code == 200
    assert response.json["instances_affected"] == 2
    assert response.json["n_removed"] == 3
    assert set(s.labels) == {2}
    assert s.labels[2].point_mask.tolist() == [False, False, True, True, False, False]
    assert s.drop_mask[4]
    removed = np.frombuffer(base64.b64decode(response.json["removed_subsample_indices"]), dtype=np.uint32)
    assert set(removed) == {0, 1, 5}
    client.post("/api/undo/semantic")
    assert set(s.labels) == {1, 2, 3}
    client.post("/api/redo/semantic")
    assert set(s.labels) == {2}


def test_class_only_unlabel_nonmatch_is_noop_and_blank_is_rejected(semantic_session):
    client, s = semantic_session
    response = client.post("/api/set_background/semantic", json={"class": "tree"})
    assert response.status_code == 200
    assert response.json["changed"] is False
    assert response.json["n_removed"] == 0
    assert s.labels[1].point_mask.sum() == s.labels[2].point_mask.sum() == 2
    s.pending_point_mask = np.ones(6, dtype=bool)
    assert client.post("/api/set_background/semantic", json={"class": ""}).status_code == 400
    assert s.labels[1].point_mask.sum() == s.labels[2].point_mask.sum() == 2


def test_class_only_unlabel_resolves_aliases(semantic_session):
    client, s = semantic_session
    registry = server._registry_for()
    registry.add("road")
    registry.rename(registry.mapping()["road"], "main_road")
    response = client.post("/api/set_background/semantic", json={"class": "main_road"})
    assert response.status_code == 200
    assert response.json["n_removed"] == 1
    assert s.labels[1].point_mask.tolist() == [True, False, False, False, False, False]
    assert s.labels[2].point_mask.sum() == 2


def test_semantic_edit_toggle_restores_instance_colors():
    import subprocess
    script = (server.STATIC_DIR / "app.js").read_text()
    start = script.index('const semanticEdit = document.getElementById("semantic-edit");')
    end = script.index('const btnNewInstance =', start)
    harness = r"""
const assert = require('node:assert/strict');
const state = {accepting: false, semanticEdit: false, colorMode: 'rgb', instanceColorMode: 'height', hasColors: true};
let callback;
const checkbox = {checked: false, addEventListener: (_, fn) => callback = fn};
const document = {getElementById: () => checkbox};
const localStorage = {setItem: () => {}};
const discardSelection = async () => {};
const setLabelingMode = () => {};
const updateColorModeButton = () => {};
const updateLabelsUI = () => {};
const render = () => {};
let applied;
const applyColorMode = async () => {applied = state.colorMode;};
"""
    checks = r"""
(async () => {
  for (const mode of ['rgb', 'height']) {
    state.colorMode = mode;
    checkbox.checked = true;
    await callback();
    assert.equal(applied, mode === 'rgb' ? 'semantic_rgb' : 'semantic');
    checkbox.checked = false;
    await callback();
    assert.equal(state.colorMode, mode);
    assert.equal(applied, mode);
  }
  state.colorMode = 'semantic';
  state.instanceColorMode = 'rgb';
  state.hasColors = false;
  checkbox.checked = true;
  await callback();
  checkbox.checked = false;
  await callback();
  assert.equal(applied, 'height');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
    subprocess.run(['node', '-e', harness + script[start:end] + checks], check=True)


@pytest.mark.parametrize('protect,expected', [(True, [4, 5]), (False, [0, 1, 2, 3, 4, 5])])
def test_new_lasso_ownership_option(semantic_session, protect, expected):
    client, s = semantic_session
    response = client.post('/api/select_points/semantic', json={
        'indices': list(range(6)), 'protect_existing': protect,
    })
    assert response.status_code == 200
    assert np.flatnonzero(s.pending_point_mask).tolist() == expected
    assert s.labels[1].point_mask.sum() == s.labels[2].point_mask.sum() == 2


def test_accept_rechecks_protected_owners(semantic_session):
    client, s = semantic_session
    response = client.post('/api/label/semantic', json={'class': 'tree', 'protect_existing': True})
    assert response.status_code == 200
    new_id = response.json['instance_id']
    assert np.flatnonzero(s.labels[new_id].point_mask).tolist() == [4]
    assert s.labels[1].point_mask.sum() == s.labels[2].point_mask.sum() == 2


def test_refine_add_all_respects_protection(semantic_session):
    client, s = semantic_session
    s.pending_point_mask = np.array([0, 0, 0, 0, 0, 1], dtype=bool)
    response = client.post('/api/refine_selection/semantic', json={
        'mode': 'add', 'indices': [0, 1, 2, 3, 4], 'protect_existing': True,
    })
    assert response.status_code == 200
    assert np.flatnonzero(s.pending_point_mask).tolist() == [4, 5]


def test_protected_edit_keeps_own_points_and_excludes_neighbors(semantic_session):
    client, s = semantic_session
    client.post('/api/load_label/semantic/1')
    response = client.post('/api/refine_selection/semantic', json={
        'mode': 'add', 'instance_id': 1, 'indices': [0, 1, 2, 3, 5], 'protect_existing': True,
    })
    assert response.status_code == 200
    response = client.post('/api/label/semantic', json={'class': 'road', 'instance_id': 1, 'protect_existing': True})
    assert response.status_code == 200
    assert np.flatnonzero(s.labels[1].point_mask).tolist() == [0, 1, 5]
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2, 3]


def test_protected_accept_with_no_free_points_is_rejected(semantic_session):
    client, s = semantic_session
    s.pending_point_mask[:] = [1, 1, 0, 0, 0, 0]
    response = client.post('/api/label/semantic', json={'class': 'tree', 'protect_existing': True})
    assert response.status_code == 400
    assert set(s.labels) == {1, 2}


@pytest.mark.parametrize('protect,eligible', [(True, [0, 1, 4, 5]), (False, list(range(6)))])
def test_semantic_selection_protects_other_classes(semantic_session, protect, eligible):
    client, s = semantic_session
    response = client.post('/api/select_points/semantic', json={
        'indices': list(range(6)), 'class': 'road', 'protect_other_classes': protect,
    })
    assert response.status_code == 200
    assert np.flatnonzero(s.pending_point_mask).tolist() == eligible


def test_protected_semantic_assignment_rechecks_class_and_undo(semantic_session):
    client, s = semantic_session
    response = client.post('/api/semantic_label/semantic', json={
        'class': 'road', 'protect_other_classes': True,
    })
    assert response.status_code == 200
    assert np.flatnonzero(s.labels[3].point_mask).tolist() == [1, 4]
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2, 3]
    client.post('/api/undo/semantic')
    assert np.flatnonzero(s.labels[1].point_mask).tolist() == [0, 1]
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2, 3]
    client.post('/api/redo/semantic')
    assert np.flatnonzero(s.labels[3].point_mask).tolist() == [1, 4]
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2, 3]


def test_protected_semantic_refinement_across_instances(semantic_session):
    client, s = semantic_session
    s.labels[3] = Label('road', np.array([0, 0, 0, 0, 0, 1], dtype=bool), [0, 0, 255])
    s.pending_point_mask[:] = [1, 0, 0, 0, 0, 0]
    response = client.post('/api/refine_selection/semantic', json={
        'mode': 'add', 'indices': [1, 2, 3, 5], 'class': 'road', 'protect_other_classes': True,
    })
    assert response.status_code == 200
    assert np.flatnonzero(s.pending_point_mask).tolist() == [0, 1, 5]


def test_protected_semantic_assignment_rejects_only_other_classes(semantic_session):
    client, s = semantic_session
    s.pending_point_mask[:] = [0, 0, 1, 1, 0, 0]
    response = client.post('/api/semantic_label/semantic', json={
        'class': 'road', 'protect_other_classes': True,
    })
    assert response.status_code == 400
    assert set(s.labels) == {1, 2}
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2, 3]
