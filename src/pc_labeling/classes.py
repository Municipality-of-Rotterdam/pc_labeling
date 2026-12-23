"""Shared class list: a stable class-name → class-ID mapping kept in a JSON file.

The list only grows. A new class name gets the next free ID, and a rename keeps
the ID, so the same class has the same number in every tile exported against the
same list. ID 0 means unlabeled and -1 means dropped, so class IDs start at 1.
A renamed class keeps its old name as an alias, so labels saved under the old
name still resolve to the same ID.

File format (``classes.json``)::

    {"version": 1, "classes": [{"id": 1, "name": "traffic_sign", "aliases": ["class_1"]}]}

Where the file lives is decided by ``classes_path`` (one list per save folder).
"""

from __future__ import annotations

from typing import Any

import json
import os
import re
import threading
from pathlib import Path

from . import config

CLASSES_FILENAME = "classes.json"


def normalize_class_name(name: Any) -> str:
    """Trim, lowercase and join words with underscores: ' Traffic  Sign' → 'traffic_sign'."""
    return re.sub(r"\s+", "_", str(name or "").strip().lower())


def classes_path(save_dir: str | None) -> Path:
    """Where the class list lives.

    ``CLASSES_FILE`` (env) wins; otherwise ``<save_dir>/classes.json``, with the
    app's default save folder when none is given.
    """
    env = os.environ.get("CLASSES_FILE", "").strip()
    if env:
        return Path(env).expanduser()
    folder = (save_dir or "").strip()
    base = Path(folder).expanduser() if folder else config.save_dir()
    return base / CLASSES_FILENAME


class ClassRegistry:
    """Append-only name ↔ ID mapping backed by a JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._by_name: dict[str, int] = {}
        self._aliases: dict[str, int] = {}  # old name → ID (from renames)
        self._mtime: float | None = None
        self._reload()

    # -- persistence -------------------------------------------------------
    def _reload(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self._by_name, self._aliases, self._mtime = {}, {}, None
            return
        if mtime == self._mtime:
            return
        data = json.loads(self.path.read_text())
        by_name, aliases = {}, {}
        for entry in data.get("classes", []):
            name = normalize_class_name(entry.get("name"))
            cid = int(entry.get("id", 0))
            if name and cid > 0:
                by_name[name] = cid
                for alias in entry.get("aliases", []) or []:
                    alias = normalize_class_name(alias)
                    if alias and alias != name:
                        aliases[alias] = cid
        self._by_name, self._aliases, self._mtime = by_name, aliases, mtime

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"version": 1, "classes": self._entries()}, indent=2) + "\n"
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            tmp.write_text(text)
            os.replace(tmp, self.path)
        except OSError:
            # Some network mounts refuse rename-over; fall back to a direct write.
            self.path.write_text(text)
            try:
                tmp.unlink()
            except OSError:
                pass
        try:
            self._mtime = self.path.stat().st_mtime
        except OSError:
            self._mtime = None

    def _entries(self) -> list[dict[str, Any]]:
        out = []
        for name, cid in sorted(self._by_name.items(), key=lambda kv: kv[1]):
            entry = {"id": cid, "name": name}
            aliases = sorted(a for a, c in self._aliases.items() if c == cid)
            if aliases:
                entry["aliases"] = aliases
            out.append(entry)
        return out

    def _lookup(self, name: str) -> int | None:
        return self._by_name.get(name, self._aliases.get(name))

    # -- queries -----------------------------------------------------------
    def classes(self) -> list[dict[str, Any]]:
        """All classes as ``[{"id", "name", "aliases"?}]``, sorted by ID."""
        with self._lock:
            self._reload()
            return self._entries()

    def mapping(self) -> dict[str, int]:
        """Name → ID for every current name and alias."""
        with self._lock:
            self._reload()
            return {**self._aliases, **self._by_name}

    def canonical(self, name: Any) -> str:
        """The current name for ``name`` (resolves aliases); unknown names are
        returned normalized but not added."""
        key = normalize_class_name(name)
        with self._lock:
            self._reload()
            cid = self._aliases.get(key)
            if cid is None:
                return key
            return next(n for n, c in self._by_name.items() if c == cid)

    def name_for(self, class_id: int) -> str | None:
        with self._lock:
            self._reload()
            for name, cid in self._by_name.items():
                if cid == class_id:
                    return name
            return None

    # -- changes -----------------------------------------------------------
    def add(self, name: Any, class_id: int | None = None) -> int:
        """Return the ID of ``name``, adding it if it is new.

        ``class_id`` asks for a specific ID (used when a file already carries
        IDs); it is ignored when that ID is taken by another class.
        """
        name = normalize_class_name(name)
        if not name:
            raise ValueError("Class name is empty")
        with self._lock:
            self._reload()
            known = self._lookup(name)
            if known is not None:
                return known
            used = set(self._by_name.values())
            if class_id is not None and int(class_id) > 0 and int(class_id) not in used:
                cid = int(class_id)
            else:
                cid = max(used, default=0) + 1
            self._by_name[name] = cid
            self._write()
            return cid

    def add_many(self, names: Any) -> dict[str, int]:
        """Add every new name in one write; return name → ID for all of them."""
        with self._lock:
            self._reload()
            changed = False
            for raw in names:
                name = normalize_class_name(raw)
                if name and self._lookup(name) is None:
                    self._by_name[name] = max(self._by_name.values(), default=0) + 1
                    changed = True
            if changed:
                self._write()
            ids: dict[str, int] = {}
            for n in names:
                key = normalize_class_name(n)
                cid = self._lookup(key) if key else None
                if cid is not None:
                    ids[key] = cid
            return ids

    def discard_auto_ignore(self, class_id: Any) -> Any:
        """Repair only an autogenerated unsigned -1 class; back up the old list."""
        with self._lock:
            self._reload()
            name = f"class_{int(class_id)}"
            if self._by_name.get(name) != int(class_id):
                return False
            backup = self.path.with_name(self.path.name + ".before_ignore_fix.json")
            if self.path.exists() and not backup.exists():
                backup.write_bytes(self.path.read_bytes())
            del self._by_name[name]
            self._aliases = {
                n: cid for n, cid in self._aliases.items() if cid != int(class_id)
            }
            self._write()
            return True

    def rename(self, class_id: int, new_name: Any) -> str:
        """Give class ``class_id`` a new name, keeping its ID and remembering the
        old name as an alias. Returns the old name."""
        new_name = normalize_class_name(new_name)
        if not new_name:
            raise ValueError("Class name is empty")
        with self._lock:
            self._reload()
            old = next(
                (n for n, c in self._by_name.items() if c == int(class_id)), None
            )
            if old is None:
                raise KeyError(f"No class with ID {class_id}")
            if new_name == old:
                return old
            other = self._lookup(new_name)
            if other is not None and other != int(class_id):
                raise ValueError(f"'{new_name}' already exists as class {other}")
            del self._by_name[old]
            self._aliases.pop(new_name, None)  # renaming back to an old name
            self._aliases[old] = int(class_id)
            self._by_name[new_name] = int(class_id)
            self._write()
            return old


_registries: dict[str, ClassRegistry] = {}
_registries_lock = threading.Lock()


def get_registry(save_dir: str | None = None) -> ClassRegistry:
    """Return the (cached) registry for a save folder."""
    path = classes_path(save_dir).resolve()
    with _registries_lock:
        reg = _registries.get(str(path))
        if reg is None:
            reg = _registries[str(path)] = ClassRegistry(path)
        return reg


# -----------------------------------------------------------------------
# Object colours: every object its own, clearly different colour
# -----------------------------------------------------------------------

# Selection is painted cyan (~190°); object colours stay out of this band.
_RESERVED_HUES = (165, 215)
_LIGHTNESS = (0.55, 0.40, 0.70)


def object_color(instance_id: int) -> list[int]:
    """[r, g, b] 0-255 for an object, from its ID: hues step by the golden angle,
    so consecutive IDs get very different colours; lightness cycles over three
    levels so IDs whose hues come out close still differ. Never cyan."""
    import colorsys

    i = max(int(instance_id), 0)
    lo, hi = _RESERVED_HUES
    # Golden-angle step on a wheel with the cyan band cut out, then mapped back
    # (keeps the even spacing instead of pushing hues onto each other).
    hue = (i * 137.508) % 360 * (360 - (hi - lo)) / 360
    if hue >= lo:
        hue += hi - lo
    light = _LIGHTNESS[i % len(_LIGHTNESS)]
    r, g, b = colorsys.hls_to_rgb(hue / 360.0, light, 0.85)
    return [int(round(r * 255)), int(round(g * 255)), int(round(b * 255))]


# Shared by the browser: stable semantic colours independent of instance IDs.
SEMANTIC_PALETTE = [
    [230, 80, 70],
    [70, 180, 90],
    [245, 185, 55],
    [110, 120, 235],
    [215, 95, 190],
    [60, 170, 190],
    [235, 140, 60],
    [160, 110, 210],
    [150, 185, 65],
    [210, 130, 150],
    [80, 145, 210],
    [170, 150, 90],
]


def semantic_color(class_name: str) -> list[int]:
    """Stable class colour; use the same hash and palette in app.js."""
    value = 0
    for char in normalize_class_name(class_name):
        value = (value * 31 + ord(char)) & 0xFFFFFFFF
    return SEMANTIC_PALETTE[value % len(SEMANTIC_PALETTE)].copy()
