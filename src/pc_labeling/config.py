"""Where the app reads tiles and writes results.

``DATA_DIR``: the folder the file browser starts in (in Docker: ``/data``,
the mounted data folder; ``pc-labeling <folder>`` sets it locally).
``SAVE_DIR``: where labeled tiles, the class list and autosaves go
(default ``<DATA_DIR>/labels``). ``SAVE_SUFFIX``: added to the names of saved
tiles (default: nothing). They are read on every call, so tests and
the command line can change them after import.
"""

import os
from pathlib import Path

# Suffix proposed in the app, and the one versions before 1.0.0 always used.
DEFAULT_SUFFIX = "_curated"

# Point cloud files the app opens. ``.txt`` is not listed: in the Open box a
# .txt file is a list of tiles (one path per line).
CLOUD_SUFFIXES = (".las", ".laz", ".ply", ".pcd", ".xyz", ".e57")


def data_dir() -> Path:
    """Folder the file browser starts in: DATA_DIR, else BASE_DIR (the folder
    relative tile-list lines are resolved against), else the current folder."""
    raw = (
        os.environ.get("DATA_DIR", "").strip() or os.environ.get("BASE_DIR", "").strip()
    )
    return Path(raw).expanduser() if raw else Path.cwd()


def save_dir() -> Path:
    """Default folder for results (labeled tiles, classes.json, autosaves)."""
    raw = os.environ.get("SAVE_DIR", "").strip()
    return Path(raw).expanduser() if raw else data_dir() / "labels"


def save_suffix() -> str:
    """Added to the name of a saved tile (``tile_1`` + ``_curated``); default nothing."""
    return os.environ.get("SAVE_SUFFIX", "").strip()


def saved_stem(name: str, suffix: str) -> str:
    """Name (without extension) a tile is saved under; never doubles the suffix."""
    return name if name.endswith(suffix) else f"{name}{suffix}"
