# SPDX-License-Identifier: GPL-3.0-or-later

"""Persist the accepted, project-local stem-map snapshot and its alignment.

Restore the exact parsed measurements the operator accepted, not whatever an
external CSV at the old path happens to contain next time. The editable
point cloud's current coordinate shift must still match the saved frame.
The progress sidecar also contains review marks and manual links; preserve
those and every unrelated key when changing this snapshot.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from .inventory import Alignment, Stem


def _path(cloud_path):
    return Path(f"{cloud_path}.segfix.json")


def read_progress(path):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Progress sidecar is not a JSON object")
    return data


def progress_fields(data):
    """Read legacy review fields without accepting malformed structures."""
    done, links = data.get("done", []), data.get("inventory", {})
    if not isinstance(done, list) or not isinstance(links, dict):
        raise ValueError("Invalid review marks or inventory links")
    def tree_id(value):
        if type(value) is int:
            return value
        if isinstance(value, str):
            try:
                parsed = int(value)
            except ValueError:
                pass
            else:
                if str(parsed) == value:
                    return parsed
        raise ValueError("Invalid tree ID in review progress")

    if any(not isinstance(stem, str) or not stem for stem in links.values()):
        raise ValueError("Invalid stem ID in manual links")
    return {tree_id(t) for t in done}, {tree_id(tree): stem for tree, stem in links.items()}


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Stem-map coordinates and measurements must be numbers")
    if not math.isfinite(value):
        raise ValueError("Stem-map coordinates and measurements must be finite")
    return float(value)


def _frame(shift):
    if shift is None:
        return None
    if len(shift) != 3:
        raise ValueError("Invalid cloud coordinate shift")
    return [_finite(v) for v in shift]


def _decode(snapshot, shift):
    if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
        raise ValueError("Unsupported saved stem-map snapshot")
    if _frame(snapshot.get("cloud_shift")) != _frame(shift):
        raise ValueError("Cloud coordinate shift has changed; load and align the stem map again")
    name = snapshot.get("source_name")
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid saved stem-map name")
    rows = snapshot.get("stems")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Saved stem map has no measurements")
    stems = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid saved stem measurement")
        stem_id, species = row.get("stem_id"), row.get("species", "")
        if not isinstance(stem_id, str) or not stem_id or not isinstance(species, str):
            raise ValueError("Invalid saved stem ID or species")
        stems.append(Stem(
            stem_id=stem_id, x=_finite(row.get("x")), y=_finite(row.get("y")),
            dbh=None if row.get("dbh") is None else _finite(row["dbh"]),
            height=None if row.get("height") is None else _finite(row["height"]),
            species=species,
        ))
    if len({stem.stem_id for stem in stems}) != len(stems):
        raise ValueError("Duplicate stem IDs; use a unique field ID for each stem")
    raw_alignment = snapshot.get("alignment")
    if not isinstance(raw_alignment, dict):
        raise ValueError("Invalid saved stem-map alignment")
    alignment = Alignment(dx=_finite(raw_alignment.get("dx")), dy=_finite(raw_alignment.get("dy")))
    return name, stems, alignment


def load_snapshot(cloud_path, shift):
    """Return (source name, measurements, accepted XY shift), if present."""
    saved = read_progress(_path(cloud_path))
    progress_fields(saved)
    snapshot = saved.get("stem_map")
    if snapshot is None:
        return None
    return _decode(snapshot, shift)


def save_snapshot(cloud_path, shift, source_name, stems, alignment):
    snapshot = {
        "version": 1, "source_name": source_name, "cloud_shift": _frame(shift),
        "stems": [asdict(stem) for stem in stems],
        "alignment": {"dx": alignment.dx, "dy": alignment.dy},
    }
    _decode(snapshot, shift)  # never persist a state that cannot restore
    _update(cloud_path, snapshot)


def clear_snapshot(cloud_path):
    _update(cloud_path, None)


def _update(cloud_path, snapshot):
    path = _path(cloud_path)
    saved = read_progress(path)
    if snapshot is None:
        if "stem_map" not in saved:
            return
        del saved["stem_map"]
    else:
        saved["stem_map"] = snapshot
    write_progress(path, saved)


def write_progress(path, saved):
    """Atomically replace one well-formed progress record, preserving any
    prior contents on failure; used by inventory and review-mark writers."""
    path = Path(path)
    progress_fields(saved)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", delete=False) as f:
            temporary = Path(f.name)
            json.dump(saved, f, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
