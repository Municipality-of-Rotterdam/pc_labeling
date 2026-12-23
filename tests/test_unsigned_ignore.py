import io

import laspy
import numpy as np
import pytest

from pc_labeling import server
from pc_labeling.classes import get_registry
from pc_labeling.export import export_modified_las
from pc_labeling.session import SessionManager


@pytest.mark.parametrize('dtype', [np.int32, np.uint16, np.uint32])
def test_ignore_import_and_export_preserve_sentinel_and_normal_ids(monkeypatch, dtype):
    las = laspy.LasData(laspy.LasHeader(point_format=3, version='1.2'))
    las.x = np.arange(5, dtype=float)
    las.y = np.zeros(5)
    las.z = np.ones(5)
    las.add_extra_dim(laspy.ExtraBytesParams(name='InstanceId', type=dtype))
    las.add_extra_dim(laspy.ExtraBytesParams(name='Segmentation', type=np.uint16))
    sentinel = -1 if np.issubdtype(dtype, np.signedinteger) else np.iinfo(dtype).max
    las.InstanceId = np.array([0, 1, 1, sentinel, 2], dtype=dtype)
    las.Segmentation = [0, 1, 1, 65535, 1]
    manager = SessionManager()
    s = manager.create('ignore', {'xyz': las.xyz, 'colors': None, 'intensity': None, 'raw': las}, 'ignore.las')
    monkeypatch.setattr(server, 'sessions', manager)
    registry = get_registry()
    registry.add('streetlight', class_id=1)
    registry.add('class_65535', class_id=65535)
    client = server.app.test_client()
    response = client.post('/api/load_dimension/ignore', json={'dimension':'InstanceId'})
    assert response.status_code == 200
    assert response.json['n_ignored'] == 1
    assert [label['instance_id'] for label in response.json['labels']] == [1, 2]
    assert s._next_id == 3
    assert registry.name_for(65535) is None
    assert registry.path.with_name(registry.path.name + '.before_ignore_fix.json').exists()
    assert registry.add('new_real_class') == 2
    assert s.drop_mask.tolist() == [False, False, False, True, False]
    dimensions = client.get('/api/dimensions/ignore').json['dimensions']
    instance = next(d for d in dimensions if d['name'] == 'InstanceId')
    assert instance['n_instances'] == 2
    original = las.points.array.copy()
    buf, _ = export_modified_las(s, class_map={'streetlight':1})
    out = laspy.read(io.BytesIO(buf.getvalue()))
    np.testing.assert_array_equal(out.points.array, original)


def test_named_class_is_never_removed_by_legacy_ignore_repair(tmp_path):
    from pc_labeling.classes import ClassRegistry
    registry = ClassRegistry(tmp_path / 'classes.json')
    registry.add('custom_name', class_id=65535)
    assert registry.discard_auto_ignore(65535) is False
    assert registry.name_for(65535) == 'custom_name'


def test_legacy_large_membership_ids_download_without_int32_overflow(monkeypatch):
    import struct
    from pc_labeling.session import Label
    manager = SessionManager()
    s = manager.create('large', {'xyz':np.zeros((3,3)), 'colors':None,'intensity':None,'raw':None}, 'large.las')
    s._subsample_cache = np.arange(3)
    s.labels[4294967295] = Label('class_65535', np.array([True,False,False]), [1,2,3])
    s.labels[4294967296] = Label('streetlight', np.array([False,True,False]), [4,5,6])
    s.labels[4294967297] = Label('streetlight', np.array([False,False,True]), [7,8,9])
    monkeypatch.setattr(server, 'sessions', manager)
    response = server.app.test_client().get('/api/point_instances/large')
    assert response.status_code == 200
    assert struct.unpack('<I', response.data[:4]) == (3,)
    assert np.frombuffer(response.data[4:], dtype='<f8').tolist() == [4294967295,4294967296,4294967297]


def test_curated_export_rejects_oversized_ids_before_mutating_any_field():
    from pc_labeling.session import Label
    las = laspy.LasData(laspy.LasHeader(point_format=3, version='1.2'))
    las.x = np.arange(3, dtype=float)
    las.y = np.zeros(3)
    las.z = np.zeros(3)
    las.add_extra_dim(laspy.ExtraBytesParams(name='InstanceId',type=np.uint32))
    las.add_extra_dim(laspy.ExtraBytesParams(name='Segmentation',type=np.uint16))
    las.InstanceId = [1,0,0]
    las.Segmentation = [1,0,0]
    original = las.points.array.copy()
    s = SessionManager().create('oversized',{'xyz':las.xyz,'colors':None,'intensity':None,'raw':las},'oversized.las')
    s.labels[4294967296] = Label('streetlight',np.array([False,True,False]),[1,2,3])
    with pytest.raises(ValueError, match='refusing to wrap IDs'):
        export_modified_las(s,class_map={'streetlight':1})
    np.testing.assert_array_equal(las.points.array,original)
