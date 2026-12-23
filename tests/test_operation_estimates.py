from pc_labeling.operations import TimingHistory, stage_estimate


def test_estimates_learn_workload_rate_and_persist(tmp_path):
    path = tmp_path / 'timings.json'
    history = TimingHistory(path)
    assert history.estimate('index', 100, 8) == (8., 'initial estimate')
    history.record('index', 100, 4)
    history.record('index', 200, 10)
    duration, source = TimingHistory(path).estimate('index', 400, 99)
    assert duration == 18
    assert '2 samples' in source
    assert history.estimate('ground', 100, 5)[0] == 5


def test_estimate_overrun_never_reports_completion_or_zero_remaining():
    task = {'status': 'running', 'estimated_seconds': 10, 'stage_started': 100}
    current = stage_estimate(task, 105)
    assert current['estimated_remaining_seconds'] == 5
    assert current['estimated_progress'] == .5
    late = stage_estimate(task, 120)
    assert late['estimated_progress'] == .95
    assert late['estimated_remaining_seconds'] is None
    assert late['estimate_overrun'] is True
    assert stage_estimate({**task, 'status': 'done'}, 120) == {}


def test_failed_stage_does_not_train_estimate(monkeypatch):
    import pytest
    from pc_labeling import operations
    history = TimingHistory()
    monkeypatch.setattr(operations, 'timing_history', history)
    with pytest.raises(ValueError):
        with operations.timed_operation('ground', 2_000_000, 8, 'Ground'):
            raise ValueError('CSF failed')
    assert history.samples == []


def test_malformed_history_does_not_prevent_startup(tmp_path):
    path = tmp_path / 'history.json'
    path.write_text('[]')
    assert TimingHistory(path).estimate('ground', 10, 5)[0] == 5


def test_numpy_workload_history_and_status_are_json_serializable(tmp_path):
    import json
    import numpy as np
    history = TimingHistory(tmp_path / 'timings.json')
    history.record('tile_index', np.float64(2_000_000), np.float64(5))
    duration, _ = history.estimate('tile_index', np.float64(4_000_000), np.float64(20))
    assert type(duration) is float
    task = {'status':'running', 'estimated_seconds':np.float64(duration), 'stage_started':100.}
    for now, expected_overrun in [(105., False), (120., True)]:
        estimate = stage_estimate(task, now)
        assert type(estimate['estimate_overrun']) is bool
        assert estimate['estimate_overrun'] is expected_overrun
        json.dumps(estimate, allow_nan=False)
    persisted = json.loads(history.path.read_text())
    assert persisted['samples'][0]['work'] == 2_000_000
