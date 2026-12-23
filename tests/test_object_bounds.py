"""Object bounds track full-resolution edits, including unseen viewer points."""
import numpy as np

from pc_labeling import server
from pc_labeling.session import Label, SessionManager


def setup_bounds(monkeypatch):
    manager = SessionManager()
    s = manager.create('bounds', {'xyz':np.array([[0.,0.,0.],[1.,0.,5.],[9.,2.,8.],[20.,4.,10.]]),
                                'colors':None,'intensity':None,'raw':None}, 'bounds.las')
    s.xyz_centroid = np.zeros(3)
    s._subsample_cache = np.array([0,1]) # The added extreme point is absent from the viewer.
    s.labels[1] = Label('streetlight',np.array([True,True,False,False]),[1,2,3])
    s.labels[2] = Label('streetlight',np.array([False,False,False,True]),[4,5,6])
    monkeypatch.setattr(server,'sessions',manager)
    return s,server.app.test_client()


def test_bounds_expand_before_accept_and_survive_accept(monkeypatch):
    s,client = setup_bounds(monkeypatch)
    client.post('/api/load_label/bounds/1')
    matrix = np.diag([.05,.05,.05,1.]).ravel().tolist()
    preview = client.post('/api/refine_selection/bounds',json={
        'instance_id':1,'req_seq':1,'mode':'add_unclaimed','protect_existing':True,
        'polygon':[[0,0],[100,0],[100,100],[0,100]],'vp':matrix,'width':100,'height':100})
    assert preview.status_code == 200
    assert preview.json['bbox_max'] == [9.,2.,8.]
    committed = client.get('/api/bboxes/bounds').json['boxes']
    assert next(b for b in committed if b['instance_id']==1)['max'] == [1.,0.,5.]
    accepted = client.post('/api/label/bounds',json={'instance_id':1,'class':'streetlight'})
    assert accepted.json['bbox_max'] == preview.json['bbox_max']
    committed = client.get('/api/bboxes/bounds').json['boxes']
    assert next(b for b in committed if b['instance_id']==1)['max'] == [9.,2.,8.]
    assert np.flatnonzero(s.labels[2].point_mask).tolist() == [3]


def test_ground_preview_bounds_discard_and_accept(monkeypatch):
    s,client = setup_bounds(monkeypatch)
    monkeypatch.setattr(server,'_tile_ground',lambda *args:np.array([True,False,False,False]))
    preview = client.post('/api/filter_ground_accepted/bounds/1',json={'preview':True})
    assert preview.status_code == 200
    assert preview.json['bbox_min'] == [1.,0.,5.]
    assert preview.json['bbox_max'] == [1.,0.,5.]
    client.delete('/api/pending/bounds')
    original = client.get('/api/bboxes/bounds').json['boxes']
    assert next(b for b in original if b['instance_id']==1)['min'] == [0.,0.,0.]
    preview = client.post('/api/filter_ground_label/bounds',json={'instance_id':1})
    assert preview.json['bbox_min'] == [1.,0.,5.]
    accepted = client.post('/api/label/bounds',json={'instance_id':1,'class':'streetlight'})
    assert accepted.json['bbox_min'] == [1.,0.,5.]
    client.post('/api/undo/bounds')
    restored = client.get('/api/bboxes/bounds').json['boxes']
    assert next(b for b in restored if b['instance_id']==1)['min'] == [0.,0.,0.]


def test_empty_pending_bounds_do_not_create_a_zero_origin_box(monkeypatch):
    s,client = setup_bounds(monkeypatch)
    client.post('/api/load_label/bounds/1')
    preview = client.post('/api/refine_selection/bounds',json={'instance_id':1,'mode':'subtract','req_seq':1,
        'polygon':[[0,0],[100,0],[100,100],[0,100]],
        'vp':np.diag([.05,.05,.05,1.]).ravel().tolist(),'width':100,'height':100})
    assert preview.status_code == 200
    assert preview.json['n_points'] == 0
    assert preview.json['bbox_min'] is None
    assert preview.json['bbox_max'] is None


def test_new_object_fits_on_first_accept_without_a_second_accept(monkeypatch):
    s,client = setup_bounds(monkeypatch)
    s.labels.clear()
    s._next_id = 1
    # The rest of the tile is much wider than this newly selected mast.
    s.pending_point_mask = np.array([True,True,False,False])
    first = client.post('/api/label/bounds',json={'class':'streetlight'})
    assert first.status_code == 200
    assert first.json['bbox_min'] == [0.,0.,0.]
    assert first.json['bbox_max'] == [1.,0.,5.]
    boxes = client.get('/api/bboxes/bounds').json['boxes']
    assert boxes[0]['max'] == first.json['bbox_max']
    client.post('/api/load_label/bounds/1')
    second = client.post('/api/label/bounds',json={'instance_id':1,'class':'streetlight'})
    assert second.status_code == 200
    assert second.json['bbox_min'] == first.json['bbox_min']
    assert second.json['bbox_max'] == first.json['bbox_max']
    assert second.json['n_points'] == first.json['n_points']
