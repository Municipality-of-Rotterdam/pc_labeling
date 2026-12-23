"""Regression coverage for long requests, shared masks and map-coordinate lassos."""
import threading
import time

import numpy as np
import pytest

from pc_labeling import server
from pc_labeling.session import Label, SessionManager


def make_session(monkeypatch):
    manager = SessionManager()
    s = manager.create('jobs', {'xyz': np.array([[88350., 437700., 0.], [88351., 437700., 0.], [88352., 437700., 0.]]), 'colors': None, 'intensity': None, 'raw': None}, 'test.las')
    s._subsample_cache = np.arange(3)
    monkeypatch.setattr(server, 'sessions', manager)
    return s, server.app.test_client()


def result(client, token):
    for _ in range(200):
        response = client.get('/api/operations/' + token)
        assert response.status_code == 200
        if response.json['status'] == 'done':
            return response.json
        time.sleep(.01)
    raise AssertionError('job did not finish')


def test_retry_running_job_once_and_block_conflicting_edits(monkeypatch):
    s, client = make_session(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = server._select_points_locked
    calls = []
    def slow(*args):
        server.report_operation("Preparing test spatial index — once per loaded tile")
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(server, '_select_points_locked', slow)
    body = {'operation_id': 'slow-unique-job', 'req_seq': 1, 'indices': [0, 2]}
    assert client.post('/api/select_points/jobs', json=body).status_code == 202
    assert entered.wait(2)
    try:
        # Simulates the connection disappearing: the start request is repeated.
        assert client.post('/api/select_points/jobs', json=body).status_code == 202
        assert client.post('/api/select_points/jobs', json={**body, 'indices': [1]}).status_code == 409
        assert client.delete('/api/pending/jobs').status_code == 409
        assert client.post('/api/select_points/jobs', json={'operation_id': 'different-job', 'indices': [1]}).status_code == 409
        status = client.get('/api/operations/slow-unique-job').json
        assert status['status'] == 'running'
        assert 'once per loaded tile' in status['message']
    finally:
        release.set()
    done = result(client, body['operation_id'])
    assert done['http_status'] == 200
    assert done['result']['n_points'] == 2
    assert len(calls) == 1
    assert np.flatnonzero(s.pending_point_mask).tolist() == [0, 2]
    assert client.post('/api/select_points/jobs', json=body).status_code == 202
    assert len(calls) == 1


def test_csf_loads_target_and_retains_cleaned_mask_across_other_load(monkeypatch):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label('streetlight', np.array([True, True, False]), [1, 2, 3])
    s.labels[2] = Label('streetlight', np.array([False, False, True]), [4, 5, 6])
    monkeypatch.setattr(server, '_tile_ground', lambda *args: np.array([True, False, False]))
    # No load_label yet: this used to error, or filter the previously selected object.
    response = client.post('/api/filter_ground_label/jobs', json={'instance_id': 1})
    assert response.status_code == 200
    assert response.json['n_removed'] == 1
    assert response.json['pending_idx']
    client.post('/api/load_label/jobs/2')
    accepted = client.post('/api/label/jobs', json={'instance_id': 1, 'class': 'streetlight'})
    assert accepted.status_code == 200
    assert np.flatnonzero(s.labels[1].point_mask).tolist() == [1]
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2]


def test_csf_preview_survives_refinement_and_does_not_restore_ground(monkeypatch):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label('streetlight', np.array([True, True, True]), [1, 2, 3])
    s._pending_edits[1] = s.labels[1].point_mask.copy()
    monkeypatch.setattr(server, '_tile_ground', lambda *args: np.array([True, False, False]))
    assert client.post('/api/filter_ground_accepted/jobs/1', json={'preview': True}).status_code == 200
    refined = client.post('/api/refine_selection/jobs', json={'instance_id': 1, 'mode': 'subtract', 'indices': [2], 'req_seq': 10})
    assert refined.json['n_points'] == 1
    assert np.flatnonzero(s.pending_point_mask).tolist() == [1]


def test_map_frame_prefilter_matches_full_projection(monkeypatch):
    s, _ = make_session(monkeypatch)
    rng = np.random.default_rng(42)
    s.xyz = rng.uniform(-4, 4, (20000, 3)) + [88350, 437700, 3]
    s.xyz_centroid = np.array([88350., 437700., 3.])
    # Camera tilted in both axes, with perspective depth varying across cells.
    matrix = np.array([[.8, .1, .2, 0], [.2, .9, -.1, 0], [0, 0, .1, 0], [.03, -.02, .05, 1.]])
    vp = matrix.T.ravel().tolist()
    polygon = [[44, 44], [56, 44], [56, 56], [44, 56]]
    expected = server._project_points_mask(s.xyz, s.xyz_centroid, polygon, vp, 100, 100)
    actual = server._lasso_full_mask(s, polygon, vp, 100, 100)
    assert expected.any()
    np.testing.assert_array_equal(actual, expected)
    pre = server._preselect_grid_cells(s._lasso_grid, vp, polygon, 100, 100, s.xyz_centroid)
    assert len(pre) < len(s.xyz) // 3


def test_edit_region_limits_changes_without_cropping_or_touching_other_labels(monkeypatch):
    s, client = make_session(monkeypatch)
    s.labels[1] = Label('streetlight', np.array([True, False, False]), [1, 2, 3])
    s.labels[2] = Label('streetlight', np.array([False, False, True]), [4, 5, 6])
    xyz_before = s.xyz.copy()
    region = client.post('/api/edit_region/jobs', json={'instance_id': 1, 'margin': .25})
    assert region.status_code == 200
    response = client.post('/api/select_points/jobs', json={'indices': [0, 1, 2], 'edit_bounds': region.json['bounds'], 'req_seq': 1})
    assert response.status_code == 200
    assert np.flatnonzero(s.pending_point_mask).tolist() == [0]
    np.testing.assert_array_equal(s.xyz, xyz_before)
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [2]
    bad = client.post('/api/select_points/jobs', json={'indices': [1], 'edit_bounds': [[0, 0, 0], [-1, -1, -1]], 'req_seq': 2})
    assert bad.status_code == 400
    assert np.flatnonzero(s.pending_point_mask).tolist() == [0]


def test_region_projection_equals_clipped_full_resolution_lasso(monkeypatch):
    s, _ = make_session(monkeypatch)
    s.xyz_centroid = s.xyz.mean(axis=0)
    vp = np.eye(4).T.ravel().tolist()
    polygon = [[0, 0], [100, 0], [100, 100], [0, 100]]
    region = np.array([[88350.5, 437699., -1.], [88351.5, 437701., 1.]])
    actual = server._lasso_full_mask(s, polygon, vp, 100, 100, region=region)
    expected = server._project_points_mask(s.xyz, s.xyz_centroid, polygon, vp, 100, 100)
    expected &= np.all((s.xyz >= region[0]) & (s.xyz <= region[1]), axis=1)
    np.testing.assert_array_equal(actual, expected)


def test_busy_reads_are_explicitly_retriable_then_succeed(monkeypatch):
    s, client = make_session(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    def hold_lock():
        with s._lasso_lock:
            entered.set()
            assert release.wait(5)
    worker = threading.Thread(target=hold_lock)
    worker.start()
    assert entered.wait(2)
    try:
        busy = client.get('/api/points/jobs')
        assert busy.status_code == 409
        assert busy.json['code'] == 'tile_busy'
        assert busy.headers['Retry-After'] == '1'
    finally:
        release.set()
        worker.join(2)
    assert client.get('/api/points/jobs').status_code == 200


def test_real_threaded_http_releases_read_locks(monkeypatch):
    """Exercise request teardown on different HTTP threads, not just test_client."""
    import json
    import urllib.request
    import urllib.error
    from werkzeug.serving import make_server
    s, _ = make_session(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = server._point_colors
    calls = []
    def slow(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            entered.set()
            assert release.wait(8)
        return original(*args, **kwargs)
    monkeypatch.setattr(server, '_point_colors', slow)
    http = make_server('127.0.0.1', 0, server.app, threaded=True)
    serving = threading.Thread(target=http.serve_forever, daemon=True)
    serving.start()
    url = 'http://127.0.0.1:' + str(http.server_port)
    responses = []
    def get_points():
        with urllib.request.urlopen(url + '/api/points/jobs', timeout=8) as response:
            responses.append(response.status)
    first = threading.Thread(target=get_points)
    first.start()
    try:
        assert entered.wait(3)
        try:
            urllib.request.urlopen(url + '/api/labels/jobs', timeout=3)
            raise AssertionError('busy request should not observe a half-written sample')
        except urllib.error.HTTPError as error:
            assert error.code == 409
            assert json.loads(error.read())['code'] == 'tile_busy'
        release.set()
        first.join(5)
        assert responses == [200]
        with urllib.request.urlopen(url + '/api/points/jobs', timeout=5) as response:
            assert response.status == 200
    finally:
        release.set()
        first.join(5)
        http.shutdown()
        serving.join(3)
        http.server_close()


def test_boxed_lasso_skips_tile_index_and_reuses_candidates(monkeypatch):
    s, _ = make_session(monkeypatch)
    s.xyz_centroid = s.xyz.mean(axis=0)
    bounds = np.array([[88350.5, 437699., -1.], [88351.5, 437701., 1.]])
    builds = []
    monkeypatch.setattr(server, '_build_grid', lambda _: builds.append(True))
    polygon = [[0, 0], [100, 0], [100, 100], [0, 100]]
    vp = np.eye(4).T.ravel().tolist()
    first = server._lasso_full_mask(s, polygon, vp, 100, 100, region=bounds)
    cached = s._edit_region_candidates['indices']
    second = server._lasso_full_mask(s, polygon, vp, 100, 100, region=bounds)
    assert builds == []
    assert s._edit_region_candidates['indices'] is cached
    np.testing.assert_array_equal(first, second)
    assert np.flatnonzero(first).tolist() == [1]
    changed = bounds.copy()
    changed[0, 0] -= 1
    assert server._region_candidates(s, changed) is not cached


def test_full_tile_index_message_only_on_first_preparation(monkeypatch):
    s, _ = make_session(monkeypatch)
    s.xyz_centroid = s.xyz.mean(axis=0)
    messages, builds = [], []
    monkeypatch.setattr(server, 'report_operation', messages.append)
    original = server._build_grid
    def build(session):
        builds.append(True)
        return original(session)
    monkeypatch.setattr(server, '_build_grid', build)
    args = ([[0, 0], [100, 0], [100, 100], [0, 100]], np.eye(4).T.ravel().tolist(), 100, 100)
    server._lasso_full_mask(s, *args)
    server._lasso_full_mask(s, *args)
    assert len(builds) == 1
    assert sum('once per loaded tile' in message for message in messages) == 1


def test_sparse_owner_protection_matches_dense_reference(monkeypatch):
    s, _ = make_session(monkeypatch)
    rng = np.random.default_rng(13)
    n = 10000
    mask = rng.random(n) < .03
    for iid in range(1, 20):
        s.labels[iid] = Label('streetlight', rng.random(n) < .02, [1, 2, 3])
    expected = mask.copy()
    for iid, label in s.labels.items():
        if iid != 7:
            expected &= ~label.point_mask
    original = mask.copy()
    actual = server._without_other_owners(s, mask, 7)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(mask, original)


def test_camera_cell_bounds_cache_invalidates_on_camera_change(monkeypatch):
    s, _ = make_session(monkeypatch)
    s.xyz_centroid = s.xyz.mean(axis=0)
    grid = server._build_grid(s)
    vp = np.eye(4).T.ravel().tolist()
    polygon = [[0, 0], [100, 0], [100, 100], [0, 100]]
    calls = []
    original = server._project_grid_bounds
    def project(*args):
        calls.append(True)
        return original(*args)
    monkeypatch.setattr(server, '_project_grid_bounds', project)
    first = server._preselect_grid_cells(grid, vp, polygon, 100, 100, s.xyz_centroid)
    second = server._preselect_grid_cells(grid, vp, polygon, 100, 100, s.xyz_centroid)
    np.testing.assert_array_equal(first, second)
    assert len(calls) == 1
    changed = list(vp)
    changed[12] = .1
    server._preselect_grid_cells(grid, changed, polygon, 100, 100, s.xyz_centroid)
    assert len(calls) == 2


def test_ground_job_publishes_remaining_time_estimate(monkeypatch):
    from pc_labeling import ground_filter
    s, client = make_session(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    def csf(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return np.array([True, False, False])
    monkeypatch.setattr(ground_filter, 'csf_ground_filter', csf)
    token = 'ground-estimate-job'
    assert client.post('/api/filter_ground/jobs', json={'operation_id': token}).status_code == 202
    try:
        assert entered.wait(2)
        task = client.get('/api/operations/' + token).json
        assert 'Finding ground' in task['message']
        assert task['estimated_seconds'] > 0
        assert task['estimated_progress'] < 1
        assert task['estimate_source'] == 'initial estimate'
    finally:
        release.set()
    assert result(client, token)['http_status'] == 200


@pytest.mark.parametrize('history_seconds,expected_overrun', [(5.,False), (1e-9,True)])
def test_polling_learned_numpy_index_estimate_never_returns_500(monkeypatch, history_seconds, expected_overrun):
    from pc_labeling import operations
    s, client = make_session(monkeypatch)
    history = operations.TimingHistory()
    history.record('tile_index', np.float64(2_000_000), history_seconds)
    monkeypatch.setattr(operations, 'timing_history', history)
    entered, release = threading.Event(), threading.Event()
    original = server._select_points_locked
    def index_then_select(*args):
        with operations.timed_operation('tile_index', np.float64(4_000_000), 20., 'Preparing spatial index'):
            entered.set()
            assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(server, '_select_points_locked', index_then_select)
    token = 'numpy-index-' + str(expected_overrun)
    assert client.post('/api/select_points/jobs',json={'operation_id':token,'req_seq':1,'indices':[0]}).status_code == 202
    try:
        assert entered.wait(2)
        if expected_overrun:
            # Learned estimates have a 0.1 s floor; let that real stage elapse.
            time.sleep(.15)
        response = client.get('/api/operations/' + token)
        assert response.status_code == 200
        assert response.json['estimate_overrun'] is expected_overrun
        assert response.json['estimate_source'] == 'previous runs (1 samples)'
    finally:
        release.set()
    assert result(client, token)['http_status'] == 200


def test_edit_region_from_cached_box_matches_server_region(monkeypatch):
    """G draws the box from /api/bboxes (viewer coordinates); edit_bounds_rel selects the same."""
    s, client = make_session(monkeypatch)
    s.labels[1] = Label('streetlight', np.array([True, False, False]), [1, 2, 3])
    s.labels[2] = Label('streetlight', np.array([False, False, True]), [4, 5, 6])
    region = client.post('/api/edit_region/jobs', json={'instance_id': 1, 'margin': .25}).json
    box = next(b for b in client.get('/api/bboxes/jobs').json['boxes'] if b['instance_id'] == 1)
    rel = [[v - .25 for v in box['min']], [v + .25 for v in box['max']]]
    np.testing.assert_allclose(rel, [region['min'], region['max']])
    response = client.post('/api/select_points/jobs', json={'indices': [0, 1, 2], 'edit_bounds_rel': rel, 'req_seq': 1})
    assert response.status_code == 200
    assert np.flatnonzero(s.pending_point_mask).tolist() == [0]
