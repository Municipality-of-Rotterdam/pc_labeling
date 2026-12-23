import pytest


@pytest.fixture(autouse=True)
def _isolated_class_list(monkeypatch, tmp_path):
    """Keep every test's shared class list (classes.json) in its own temp folder."""
    from pc_labeling import classes
    monkeypatch.setenv("CLASSES_FILE", str(tmp_path / "classes.json"))
    monkeypatch.setattr(classes, "_registries", {})


@pytest.fixture(autouse=True)
def _isolated_folders(monkeypatch, tmp_path):
    """Data and results folders in a temp folder: autosaves never land in the repo."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SAVE_DIR", str(tmp_path / "results"))
    for name in ("BASE_DIR", "TILE_LIST"):
        monkeypatch.delenv(name, raising=False)


def pytest_collection_modifyitems(config, items):
    """Tests that run app.js snippets need Node.js; skip them where it is missing."""
    import inspect
    import shutil

    if shutil.which("node"):
        return
    skip = pytest.mark.skip(reason="needs Node.js")
    for item in items:
        fn = getattr(item, "function", None)
        try:
            source = inspect.getsource(fn) if fn else ""
        except (OSError, TypeError):
            source = ""
        if '"node"' in source or "'node'" in source:
            item.add_marker(skip)
