"""Opening tiles: the file browser (/api/browse) and the one Open box (/api/tiles)."""

import json
import time

from pc_labeling import server
from pc_labeling.config import data_dir, save_dir

from test_full_resolution_io import source_bytes


def _tiles(tmp_path, names=("b10.las", "b2.las", "a1.laz")):
    folder = tmp_path / "tiles"
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(source_bytes())
    (folder / "notes.md").write_text("not a tile")
    return folder


def test_browse_lists_folders_clouds_and_lists_within_the_data_folder(tmp_path):
    folder = _tiles(tmp_path)
    (folder / "sub").mkdir()
    (folder / "todo.txt").write_text("a1.laz\n")
    client = server.app.test_client()

    root = client.get("/api/browse").json
    assert root["path"] == str(tmp_path.resolve()) and root["parent"] is None
    assert "tiles" in root["dirs"]

    res = client.get(f"/api/browse?path={folder}").json
    assert res["dirs"] == ["sub"]
    assert [f["name"] for f in res["files"]] == ["a1.laz", "b2.las", "b10.las", "todo.txt"]
    assert {f["name"]: f["kind"] for f in res["files"]}["todo.txt"] == "list"
    assert res["parent"] == str(tmp_path.resolve())

    outside = client.get(f"/api/browse?path={tmp_path.parent}")
    assert outside.status_code == 403


def test_browse_hides_the_results_folder(tmp_path):
    save_dir().mkdir(parents=True)
    res = server.app.test_client().get("/api/browse").json
    assert save_dir().name not in res["dirs"]


def test_open_folder_lists_every_cloud_in_natural_order(tmp_path):
    folder = _tiles(tmp_path)
    res = server.app.test_client().post("/api/tiles", json={"path": str(folder)}).json
    assert [f["name"] for f in res["files"]] == ["a1", "b2", "b10"]
    assert res["kind"] == "folder" and res["current_index"] == 0 and res["n_done"] == 0


def test_open_file_starts_at_that_file_among_its_neighbours(tmp_path):
    folder = _tiles(tmp_path)
    res = server.app.test_client().post("/api/tiles", json={"path": str(folder / "b2.las")}).json
    assert [f["name"] for f in res["files"]][res["current_index"]] == "b2"


def test_open_relative_path_is_inside_the_data_folder(tmp_path):
    _tiles(tmp_path)
    res = server.app.test_client().post("/api/tiles", json={"path": "tiles"}).json
    assert res["n"] == 3


def test_open_list_resolves_lines_against_its_folder_and_resumes(tmp_path):
    folder = _tiles(tmp_path)
    (folder / "todo.txt").write_text("# review\nb2.las\n\n" + str(folder / "a1.laz") + "\nmissing.las\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "b2_curated.laz").write_bytes(b"saved")
    res = server.app.test_client().post(
        "/api/tiles", json={"path": str(folder / "todo.txt"), "save_dir": str(out)}
    ).json
    names = [f["name"] for f in res["files"]]
    assert names == ["b2", "a1", "missing"] and res["kind"] == "list"
    assert res["files"][0]["done"] and res["files"][0]["curated_path"] == str(out / "b2_curated.laz")
    assert res["files"][2]["exists"] is False
    assert res["current_index"] == 1 and res["n_done"] == 1   # first tile not saved yet


def test_open_list_uses_base_dir_when_set(tmp_path, monkeypatch):
    folder = _tiles(tmp_path)
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "todo.txt").write_text("b2.las\n")
    monkeypatch.setenv("BASE_DIR", str(folder))
    res = server.app.test_client().post("/api/tiles", json={"path": str(lists / "todo.txt")}).json
    assert res["files"][0]["path"] == str(folder / "b2.las") and res["files"][0]["exists"]


def test_open_rejects_other_files_and_empty_folders(tmp_path):
    folder = _tiles(tmp_path)
    client = server.app.test_client()
    assert client.post("/api/tiles", json={"path": str(folder / "notes.md")}).status_code == 400
    (tmp_path / "empty").mkdir()
    assert client.post("/api/tiles", json={"path": str(tmp_path / "empty")}).status_code == 404
    assert client.post("/api/tiles", json={"path": str(tmp_path / "nope")}).status_code == 404


def test_settings_prefill_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TILE_LIST", "/somewhere/tiles.txt")
    res = server.app.test_client().get("/api/save_dir").json
    assert res == {
        "save_dir": str(save_dir()),
        "save_suffix": "", "data_dir": str(data_dir()),
        "open_path": "/somewhere/tiles.txt",
    }


def test_data_folder_falls_back_to_base_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("DATA_DIR")
    monkeypatch.setenv("BASE_DIR", str(tmp_path / "dataset"))
    monkeypatch.delenv("SAVE_DIR")
    assert data_dir() == tmp_path / "dataset"
    assert save_dir() == tmp_path / "dataset" / "labels"


def test_autosave_goes_to_the_save_folder_not_beside_the_tile(tmp_path):
    folder = _tiles(tmp_path)
    out = tmp_path / "out"
    client = server.app.test_client()
    response = client.post(
        "/api/open", json={"path": str(folder / "a1.laz"), "save_dir": str(out)}
    )
    task_id = response.json["task_id"]
    for _ in range(200):
        task = client.get("/api/open/status/" + task_id).json
        if task["status"] != "loading":
            break
        time.sleep(0.02)
    session = server.sessions.get(task["session_id"])
    assert session.save_dir == str(out)
    server._autosave_labels(session)
    saved = json.loads((out / "autosave" / "a1_labels.json").read_text())
    assert saved["filename"] == "a1.laz"
    assert not (folder / "a1_labels.json").exists()


def test_command_line_sets_the_folders(monkeypatch, tmp_path):
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    ran = {}

    def fake_run(self):
        ran["bind"] = self.cfg.bind

    from gunicorn.app.base import BaseApplication

    monkeypatch.setattr(BaseApplication, "run", fake_run)
    server.main([str(tmp_path / "clouds"), "--save-dir", str(tmp_path / "res"), "--port", "9123"])
    assert data_dir() == (tmp_path / "clouds").resolve()
    assert save_dir() == (tmp_path / "res").resolve()
    assert ran["bind"] == ["127.0.0.1:9123"]


def _saved(folder, out, name, **extra):
    body = {"path": str(folder / name), "save_dir": str(out), **extra}
    files = server.app.test_client().post("/api/tiles", json=body).json["files"]
    path = next(f["curated_path"] for f in files if f["path"].endswith("/" + name))
    return path and path.rsplit("/", 1)[1]


def _write(path, seconds):
    import os

    path.write_bytes(b"x")
    os.utime(path, (seconds, seconds))


def test_last_saved_copy_opens_whatever_suffix_it_has(tmp_path):
    folder = _tiles(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    assert _saved(folder, out, "a1.laz") is None
    _write(out / "a1_curated.laz", 100)
    assert _saved(folder, out, "a1.laz") == "a1_curated.laz"
    _write(out / "a1.laz", 200)
    assert _saved(folder, out, "a1.laz", suffix="_curated") == "a1.laz"
    _write(out / "a1_done.laz", 300)
    assert _saved(folder, out, "a1.laz") == "a1.laz"
    assert _saved(folder, out, "a1.laz", suffix="_done") == "a1_done.laz"


def test_original_in_the_save_folder_is_not_a_saved_copy(tmp_path):
    folder = _tiles(tmp_path, ("a1.laz", "b_curated.laz"))
    assert _saved(folder, folder, "a1.laz") is None
    assert _saved(folder, folder, "b_curated.laz", suffix="_curated") is None


def _las_file(path, instance, segmentation=None):
    import laspy
    import numpy as np

    las = laspy.create(point_format=6, file_version="1.4")
    las.x = las.y = las.z = np.arange(4.0)
    las.add_extra_dim(laspy.ExtraBytesParams("InstanceId", np.int32))
    las["InstanceId"] = np.asarray(instance, np.int32)
    if segmentation is not None:
        las.add_extra_dim(laspy.ExtraBytesParams("PredClass", np.int32))
        las["PredClass"] = np.asarray(segmentation, np.int32)
    las.add_extra_dim(laspy.ExtraBytesParams("Amplitude", np.int32))   # constant, not labels
    path.parent.mkdir(exist_ok=True)
    las.write(str(path))


def _open(client, path, out):
    import time

    res = client.post("/api/open", json={"path": str(path), "save_dir": str(out)}).json
    while res.get("status") == "loading":
        time.sleep(0.02)
        res = client.get(f"/api/open/status/{res['task_id']}").json
    return res["session_id"]


def test_empty_label_fields_are_offered_but_other_constant_fields_are_not(tmp_path):
    client = server.app.test_client()
    _las_file(tmp_path / "t" / "x.laz", [0, 0, 0, 0], [0, 0, 0, 0])
    sid = _open(client, tmp_path / "t" / "x.laz", tmp_path / "out")
    dims = client.get(f"/api/dimensions/{sid}").json["dimensions"]
    assert {d["name"]: d["n_instances"] for d in dims} == {"InstanceId": 0, "PredClass": 0}


def test_saving_next_to_the_original_asks_first(tmp_path):
    import laspy

    client = server.app.test_client()
    src = tmp_path / "t" / "x.laz"
    _las_file(src, [0, 7, 7, 0])
    before = src.read_bytes()
    sid = _open(client, src, tmp_path / "out")

    other = client.post(f"/api/save_to_disk/{sid}", json={"out_dir": str(tmp_path / "out")})
    assert other.status_code == 200 and other.json["path"] == str(tmp_path / "out" / "x.laz")
    same = {"out_dir": str(src.parent), "dims": {"InstanceId": "instance_id"}}
    refused = client.post(f"/api/save_to_disk/{sid}", json=same)
    assert refused.status_code == 409 and refused.json["code"] == "overwrites_original"
    assert src.read_bytes() == before
    assert client.post(f"/api/save_to_disk/{sid}", json={**same, "overwrite": True}).status_code == 200
    assert laspy.read(str(src))["InstanceId"].tolist() == [0, 0, 0, 0]   # nothing was imported
    assert [p.name for p in src.parent.iterdir()] == ["x.laz"]


def test_suffix_from_setting_or_request_is_added_once(tmp_path, monkeypatch):
    client = server.app.test_client()
    src = tmp_path / "t" / "x.laz"
    _las_file(src, [0, 7, 7, 0])
    sid = _open(client, src, tmp_path / "out")

    def save(**body):
        res = client.post(f"/api/save_to_disk/{sid}", json={"out_dir": str(tmp_path / "out"), **body})
        return res.json["path"].rsplit("/", 1)[1] if res.status_code == 200 else res.status_code

    assert save() == "x.laz"
    assert save(suffix="_done") == "x_done.laz"
    assert save(suffix="../up") == 400
    monkeypatch.setenv("SAVE_SUFFIX", "_curated")
    assert client.get("/api/save_dir").json["save_suffix"] == "_curated"
    assert save() == "x_curated.laz"
    assert save(stem="x_curated") == "x_curated.laz"   # never _curated_curated
    assert save(suffix="") == "x.laz"


def test_resumed_copy_next_to_its_original_never_replaces_the_original(tmp_path):
    client = server.app.test_client()
    src, copy = tmp_path / "t" / "x.laz", tmp_path / "t" / "x_curated.laz"
    _las_file(src, [0, 7, 7, 0])
    _las_file(copy, [0, 8, 8, 0])
    before = src.read_bytes()
    sid = _open(client, copy, src.parent)
    body = {"out_dir": str(src.parent), "stem": "x", "tile_path": str(src), "saved_path": str(copy)}
    assert client.post(f"/api/save_to_disk/{sid}", json={**body, "suffix": ""}).status_code == 409
    assert src.read_bytes() == before
    assert client.post(f"/api/save_to_disk/{sid}", json={**body, "suffix": "_curated"}).status_code == 200


def test_xyz_tile_is_saved_as_laz_with_labels(tmp_path):
    import laspy
    import numpy as np

    client = server.app.test_client()
    xyz = np.array([[90000.1234, 437000.5, 1.5], [90001.0, 437002.25, 2.0], [90003.5, 437001.0, -1.0]])
    src = tmp_path / "t" / "x.xyz"
    src.parent.mkdir()
    np.savetxt(src, xyz, fmt="%.4f")
    sid = _open(client, src, tmp_path / "out")
    assert client.get(f"/api/dimensions/{sid}").json["dimensions"] == []
    res = client.post(f"/api/save_to_disk/{sid}", json={"out_dir": str(tmp_path / "out")})
    assert res.status_code == 200 and res.json["path"].endswith("/x.laz")
    out = laspy.read(res.json["path"])
    np.testing.assert_allclose(np.c_[out.x, out.y, out.z], xyz, atol=6e-5)
    assert out["InstanceId"].tolist() == [0, 0, 0]
