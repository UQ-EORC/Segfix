# SPDX-License-Identifier: GPL-3.0-or-later

"""Test the accepted stem-map snapshot, not a live external CSV."""
import json
from pathlib import Path
import pytest
from segfix.inventory import Stem, Alignment
from segfix import inventory_state

STEMS = [Stem("A1", 501000., 7223250., .4, 20., "gum"), Stem("A2", 501010., 7223260.)]
SHIFT = [-501000., -7223250., -100.]
ALIGN = Alignment(-501000., -7223250.)


def test_snapshot_round_trip_and_clear_preserve_review(tmp_path):
    cloud = tmp_path / "plot.ply"
    sidecar = Path(str(cloud) + ".segfix.json")
    prior = {"done": [7], "inventory": {"7": "A1"}, "unrelated": {"key": 9}}
    sidecar.write_text(json.dumps(prior))
    inventory_state.save_snapshot(cloud, SHIFT, "stems.csv", STEMS, ALIGN)
    name, stems, align = inventory_state.load_snapshot(cloud, SHIFT)
    assert name == "stems.csv" and stems == STEMS
    assert (align.dx, align.dy) == (ALIGN.dx, ALIGN.dy)
    assert {k:v for k,v in json.loads(sidecar.read_text()).items() if k != "stem_map"} == prior
    inventory_state.clear_snapshot(cloud)
    assert inventory_state.load_snapshot(cloud, SHIFT) is None
    assert json.loads(sidecar.read_text()) == prior


def test_changed_cloud_frame_refuses_without_modifying_saved_state(tmp_path):
    cloud = tmp_path / "plot.ply"
    inventory_state.save_snapshot(cloud, SHIFT, "stems.csv", STEMS, ALIGN)
    sidecar = Path(str(cloud) + ".segfix.json")
    original = sidecar.read_bytes()
    with pytest.raises(ValueError, match="coordinate shift has changed"):
        inventory_state.load_snapshot(cloud, None)
    assert sidecar.read_bytes() == original


def test_bad_sidecar_is_never_overwritten(tmp_path):
    cloud = tmp_path / "plot.ply"
    sidecar = Path(str(cloud) + ".segfix.json")
    sidecar.write_bytes(b"[broken")
    with pytest.raises(ValueError):
        inventory_state.save_snapshot(cloud, SHIFT, "stems.csv", STEMS, ALIGN)
    assert sidecar.read_bytes() == b"[broken"


def test_nonfinite_measurement_refused(tmp_path):
    cloud = tmp_path / "plot.ply"
    with pytest.raises(ValueError, match="finite"):
        inventory_state.save_snapshot(cloud, SHIFT, "stems.csv", [Stem("bad", float("nan"), 1.)], ALIGN)
    assert inventory_state.load_snapshot(cloud, SHIFT) is None


def test_failed_atomic_write_preserves_progress(tmp_path, monkeypatch):
    cloud = tmp_path / "plot.ply"
    sidecar = Path(str(cloud) + ".segfix.json")
    sidecar.write_text('{"done": [7]}')
    original = sidecar.read_bytes()
    def fail(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(inventory_state.os, "replace", fail)
    with pytest.raises(OSError):
        inventory_state.save_snapshot(cloud, SHIFT, "stems.csv", STEMS, ALIGN)
    assert sidecar.read_bytes() == original
    assert list(tmp_path.iterdir()) == [sidecar]


@pytest.mark.parametrize("invalid", [{"done":[float('inf')]}, {"done":[True]}, {"done":[1.9]}, {"inventory":{"3":None}}, {"inventory":{"9":{"id":"A"}}}])
def test_invalid_ids_refused_without_coercion(invalid):
    with pytest.raises(ValueError):
        inventory_state.progress_fields(invalid)
