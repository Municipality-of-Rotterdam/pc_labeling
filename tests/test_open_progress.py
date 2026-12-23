"""Chunked open progress must preserve complete point records and metadata."""
import io
import threading
import time

import laspy
import numpy as np
import pytest
from laspy.vlrs.vlrlist import VLRList

from pc_labeling.io_utils import load_point_cloud
from pc_labeling import server
from pc_labeling.session import SessionManager


@pytest.mark.parametrize('compressed', [False, True])
def test_chunked_load_progress_preserves_all_fields_and_metadata(compressed):
    header = laspy.LasHeader(point_format=3, version='1.4')
    header.scales = [.001, .002, .003]
    header.offsets = [88000, 437000, -5]
    header.evlrs = VLRList([laspy.VLR(user_id='progress-test', record_id=7, record_data=b'keep EVLR')])
    las = laspy.LasData(header)
    n = 2_000_003
    las.x = 88350 + np.arange(n) * .001
    las.y = np.full(n, 437700.02)
    las.z = np.arange(n) % 150 * .003
    las.intensity = np.arange(n) % 1024
    las.red = np.full(n, 60000, dtype=np.uint16)
    las.green = np.full(n, 30000, dtype=np.uint16)
    las.blue = np.full(n, 15000, dtype=np.uint16)
    las.add_extra_dim(laspy.ExtraBytesParams(name='InstanceId', type=np.uint32))
    las.InstanceId = np.arange(n) % 19
    output = io.BytesIO()
    las.write(output, do_compress=compressed)
    blob = output.getvalue()
    reference = load_point_cloud(io.BytesIO(blob), 'tile.laz' if compressed else 'tile.las')
    events = []
    result = load_point_cloud(io.BytesIO(blob), 'tile.laz' if compressed else 'tile.las', progress=lambda *args: events.append(args))
    fractions = [event[1] for event in events]
    assert fractions == sorted(fractions)
    decoded = [event[2] for event in events if len(event) == 4]
    assert decoded == [0, 1_000_000, 2_000_000, n]
    np.testing.assert_array_equal(result['raw'].points.array, reference['raw'].points.array)
    for field in ['xyz', 'colors', 'intensity']:
        np.testing.assert_array_equal(result[field], reference[field])
    np.testing.assert_array_equal(result['raw'].header.scales, reference['raw'].header.scales)
    np.testing.assert_array_equal(result['raw'].header.offsets, reference['raw'].header.offsets)
    assert result['raw'].header.evlrs[0].record_data_bytes() == b'keep EVLR'


def test_open_status_reports_progress_before_completion(monkeypatch, tmp_path):
    manager = SessionManager()
    monkeypatch.setattr(server, 'sessions', manager)
    source = tmp_path / 'progress.laz'
    source.write_bytes(b'placeholder')
    entered, release = threading.Event(), threading.Event()
    def fake_loader(file_obj, filename, max_points=0, progress=None):
        progress('Decoding points', .4, 500, 1000)
        entered.set()
        assert release.wait(5)
        return {'xyz': np.array([[0., 0., 0.], [1., 1., 1.]]), 'colors': None, 'intensity': None, 'raw': None}
    monkeypatch.setattr(server, 'load_point_cloud', fake_loader)
    client = server.app.test_client()
    task_id = client.post('/api/open', json={'path': str(source)}).json['task_id']
    try:
        assert entered.wait(2)
        status = client.get('/api/open/status/' + task_id).json
        assert status['status'] == 'loading'
        assert status['progress'] == .4
        assert status['progress_estimated'] is True
        assert status['points_read'] == 500
        assert status['points_total'] == 1000
    finally:
        release.set()
    for _ in range(100):
        status = client.get('/api/open/status/' + task_id).json
        if status['status'] == 'done':
            break
        time.sleep(.01)
    assert status['status'] == 'done'
    assert status['progress'] == 1
    assert status['progress_estimated'] is False
