# segfix — fix instance segmentation of tree point clouds.
# Copyright (C) 2026 Tim Devereux, The University of Queensland
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The inventory panel: candidates for the tree under review, and the links.

A link is a claim about field data that outlives the session, so the things
worth pinning are that it survives a reopen, that one stem can't be the
match for two trees at once, and that the table follows the tree under
review rather than whatever it was showing when the map was loaded.

Builds the real panel on a real (offscreen) vispy canvas; skipped where no
canvas can be created.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("qtpy")
from qtpy.QtWidgets import QApplication  # noqa: E402

from segfix.inventory import Alignment, Stem  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _qapp():
    yield QApplication.instance() or QApplication([])


def tree_points(centre, height, diameter, n=900, seed=0):
    """A trunk plus a crown, so the DBH fit has something to find."""
    rng = np.random.default_rng(seed)
    angle = rng.random(n) * 2 * np.pi
    z = rng.random(n) * min(3.0, height)
    stem = np.column_stack([
        centre[0] + diameter / 2 * np.cos(angle),
        centre[1] + diameter / 2 * np.sin(angle),
        z,
    ])
    crown = np.column_stack([
        rng.normal(centre[0], 1.0, n),
        rng.normal(centre[1], 1.0, n),
        rng.random(n) * (height - 3.0) + 3.0,
    ])
    return np.vstack([stem, crown]).astype(np.float32)


#: Two trees, deliberately confusable by position alone: 1 is tall and fat,
#: 2 is short and thin, and they stand 3 m apart.
TREES = {1: ((10.0, 10.0), 24.0, 0.50), 2: ((13.0, 10.0), 11.0, 0.18)}


@pytest.fixture
def panel(tmp_path):
    try:
        from segfix.cloudview import CloudView

        view = CloudView()
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"no vispy canvas available: {exc}")
    from segfix.model import PointCloud
    from segfix.widgets import SegFixController, SegFixWidget

    blocks, labels = [], []
    for tree_id, (centre, height, diameter) in TREES.items():
        points = tree_points(centre, height, diameter, seed=tree_id)
        blocks.append(points)
        labels.append(np.full(len(points), tree_id, dtype=np.int32))
    coords = np.vstack(blocks)
    empty = PointCloud(coords=np.empty((0, 3), np.float32),
                       labels=np.empty(0, np.int32))
    view.load_cloud(empty)
    seg = SegFixController(view, empty)
    p = SegFixWidget(seg)
    cloud = PointCloud(
        coords=coords, labels=np.concatenate(labels),
        source_path=str(tmp_path / "plot.ply"),
    )
    view.load_cloud(cloud)
    seg.set_cloud(cloud)
    p._set_current(1, fly=False)
    yield p, view
    p.deleteLater()


#: A stem map of the same two trees, 5 m off in X — as a GPS stem map is.
STEMS = [
    Stem("A1", 5.0, 10.0, dbh=0.49, height=23.5),
    Stem("A2", 8.0, 10.0, dbh=0.19, height=11.5),
]
SHIFT = Alignment(dx=5.0, dy=0.0)


def test_the_box_stays_hidden_until_a_stem_map_is_loaded(panel):
    p, _ = panel
    assert p.inventory_box.isHidden()
    p.set_stem_map(STEMS, SHIFT)
    assert not p.inventory_box.isHidden()


def test_the_tree_is_measured_from_its_own_points(panel):
    p, _ = panel
    stats = p.tree_stats()
    assert stats.height == pytest.approx(24.0, abs=0.5)
    assert stats.dbh == pytest.approx(0.50, abs=0.03)
    assert (stats.x, stats.y) == pytest.approx((10.0, 10.0), abs=0.2)


def test_size_decides_the_ranking_where_position_cant(panel):
    """Tree 1 is 3 m from both stems once shifted; only height and DBH say
    which is which."""
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    assert [c.stem.stem_id for c in p._candidates][0] == "A1"
    p._set_current(2, fly=False)
    assert [c.stem.stem_id for c in p._candidates][0] == "A2"


def test_the_table_shows_the_differences(panel):
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    row = [p.inventory_table.item(0, c).text() for c in range(5)]
    assert row[0] == "A1"
    assert row[1].endswith("m")
    assert row[2].startswith("+")      # the cloud tree is 0.5 m taller
    assert row[3].endswith("cm")
    assert float(row[4]) < 0.5         # a good match scores low


def test_linking_records_the_match_and_shows_it(panel):
    p, view = panel
    said = []
    view.on_status = said.append
    p.set_stem_map(STEMS, SHIFT)
    p.inventory_table.selectRow(0)
    p.on_link_stem()
    assert p.stem_links == {1: "A1"}
    assert "A1" in said[-1]
    assert "matched to A1" in p.inventory_label.text()


def test_one_stem_cant_match_two_trees(panel):
    """Linking a stem that is already another tree's match moves it, rather
    than leaving the plot double-counted. The candidate list hides taken
    stems, so this is reachable from a project whose links were restored
    from the sidecar after the ranking was built."""
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    p._set_current(2, fly=False)
    p.stem_links = {1: "A1"}  # as a reopened project would have it
    ids = [c.stem.stem_id for c in p._candidates]
    p.inventory_table.selectRow(ids.index("A1"))
    p.on_link_stem()
    assert p.stem_links == {2: "A1"}


def test_a_stem_linked_elsewhere_drops_out_of_the_candidates(panel):
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    p.inventory_table.selectRow(0)
    p.on_link_stem()          # tree 1 -> A1
    p._set_current(2, fly=False)
    assert "A1" not in [c.stem.stem_id for c in p._candidates]


def test_unlinking_puts_the_stem_back(panel):
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    p.inventory_table.selectRow(0)
    p.on_link_stem()
    p.on_unlink_stem()
    assert p.stem_links == {}
    assert p.unlink_btn.isEnabled() is False


def test_links_survive_a_reopen(panel, tmp_path):
    """They are a claim about field data, so they live in the project
    sidecar beside the Done list rather than in the session."""
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    p.inventory_table.selectRow(0)
    p.on_link_stem()
    p.done_ids = {1}
    p._save_progress()

    saved = json.loads((tmp_path / "plot.ply.segfix.json").read_text())
    assert saved["inventory"] == {"1": "A1"}
    assert saved["done"] == [1]

    p.stem_links = {}
    p._load_progress()
    assert p.stem_links == {1: "A1"}
    assert p.done_ids == {1}


def test_marking_a_tree_done_doesnt_drop_the_links(panel, tmp_path):
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    p.inventory_table.selectRow(0)
    p.on_link_stem()
    p.done_ids = {1, 2}
    p._save_progress()
    assert json.loads(
        (tmp_path / "plot.ply.segfix.json").read_text()
    )["inventory"] == {"1": "A1"}


# -- what gets drawn ---------------------------------------------------------
def test_the_stems_are_drawn_where_the_shift_puts_them(panel):
    p, view = panel
    p.set_stem_map(STEMS, SHIFT)
    assert view.stems.visible
    segments, owner = p._stem_geometry
    first = segments[owner == 0]
    assert first[:, 0].mean() == pytest.approx(10.0, abs=0.3)  # 5.0 + the shift
    # and standing on the cloud's floor, not at z=0 in some other datum
    assert first[:, 2].min() == pytest.approx(view.coords[:, 2].min(), abs=0.5)


def test_moving_the_shift_moves_the_cylinders(panel):
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    before = p._stem_geometry[0][:, 0].mean()
    p.set_alignment(Alignment(dx=25.0))
    assert p._stem_geometry[0][:, 0].mean() == pytest.approx(before + 20.0, abs=0.1)


def test_the_matched_stem_is_drawn_in_its_own_colour(panel):
    from segfix.widgets import LINKED_STEM_COLOR, STEM_COLOR

    p, view = panel
    p.set_stem_map(STEMS, SHIFT)
    p.inventory_table.selectRow(0)
    p.on_link_stem()
    assert view.stems.visible
    _, owner = p._stem_geometry
    linked = p._stem_colors[owner == 0]
    assert np.allclose(linked[0], LINKED_STEM_COLOR, atol=0.01)
    other = p._stem_colors[owner == 1]
    assert np.allclose(other[0], STEM_COLOR, atol=0.01)


def test_clearing_the_map_takes_the_cylinders_with_it(panel):
    p, view = panel
    p.set_stem_map(STEMS, SHIFT)
    p.set_stem_map([], Alignment())
    assert not view.stems.visible
    assert p.inventory_box.isHidden()


# -- large coordinates -------------------------------------------------------
def test_matching_a_raw_georeferenced_cloud_warns_first(panel, monkeypatch, tmp_path):
    """Coordinates are float32, so a UTM northing is held to about half a
    metre — coarser than the stem positions and the circle fitted at breast
    height are built out of. Measured on a synthetic UTM plot, DBH came back
    20 cm out unshifted against 1 cm with the shift applied, so matching
    there is matching mush and has to say so."""
    from segfix import inventory_ui
    from segfix.model import PointCloud

    p, view = panel
    utm = view.coords.astype(np.float64) + [204300.0, 7223250.0, 112.0]
    cloud = PointCloud(coords=utm.astype(np.float32), labels=p.c.cloud.labels)
    view.load_cloud(cloud)
    p.c.set_cloud(cloud)

    warned = []
    monkeypatch.setattr(inventory_ui.QMessageBox, "warning",
                        lambda *args, **kw: warned.append(args[2]))
    inventory_ui._warn_if_unshifted(None, p)
    assert warned and "global shift" in warned[0]


def test_a_shifted_cloud_is_not_warned_about(panel, monkeypatch):
    from segfix import inventory_ui

    p, _ = panel
    warned = []
    monkeypatch.setattr(inventory_ui.QMessageBox, "warning",
                        lambda *args, **kw: warned.append(args[2]))
    inventory_ui._warn_if_unshifted(None, p)
    assert warned == []


def test_saved_map_restores_to_real_panel_after_external_map_disappears(panel, tmp_path):
    from types import SimpleNamespace
    from segfix import inventory_state, inventory_ui
    p, view = panel
    path = tmp_path / "plot.ply"
    original = tmp_path / "stems.csv"
    original.write_text("id,x,y\nA1,5,10\nA2,8,10\n")
    p.stem_map_path = str(original)
    p.set_stem_map(STEMS, SHIFT)
    catalog = SimpleNamespace(path=str(path), global_shift=None, records={})
    inventory_ui._persist_snapshot(None, p, catalog)
    original.unlink()
    p.set_stem_map([], Alignment())
    p.stem_map_path = None
    inventory_ui.restore_stem_map(None, p, catalog)
    assert p.stems == STEMS
    assert (p.alignment.dx, p.alignment.dy) == (5., 0.)
    assert view.stems.visible
    inventory_ui.clear_stem_map(None, p, catalog)
    assert not p.stems
    assert inventory_state.load_snapshot(path, None) is None


def test_align_dialog_cloud_shift_is_explicit(panel):
    from segfix.inventory_ui import AlignDialog
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    dialog = AlignDialog(p, [], cloud_shift=(12., -34., 56.))
    assert p.alignment.dx == 5.
    dialog.cloud_shift_btn.click()
    assert (p.alignment.dx, p.alignment.dy) == (12., -34.)
    dialog.reject()
    assert (p.alignment.dx, p.alignment.dy) == (5., 0.)


def test_requested_stem_outside_top_eight_is_selected_not_silently_replaced(panel):
    p, _ = panel
    stats = p.tree_stats()
    others = [Stem(f"other{i}", stats.x + i/100, stats.y, stats.dbh, stats.height)
              for i in range(1, 10)]
    target = Stem("target", stats.x + 5, stats.y, stats.dbh, stats.height)
    p.set_stem_map([*others, target], Alignment())
    assert "target" not in [c.stem.stem_id for c in p._candidates]
    p.focus_inventory_stem("target")
    selected = {item.row() for item in p.inventory_table.selectedItems()}
    assert len(selected) == 1
    assert p._candidates[selected.pop()].stem.stem_id == "target"
    p.on_link_stem()
    assert p.stem_links == {1: "target"}


def test_requested_stem_outside_measured_distance_cannot_default_link(panel):
    p, _ = panel
    stats = p.tree_stats()
    p.set_stem_map([Stem("other", stats.x, stats.y), Stem("far", stats.x+50, stats.y)], Alignment())
    p.focus_inventory_stem("far")
    assert not p.link_btn.isEnabled()
    assert "not an eligible measured candidate" in p.inventory_label.text()
    p.on_link_stem()
    assert p.stem_links == {}
    p.inventory_table.selectRow(0)
    assert p.link_btn.isEnabled()


def test_failed_map_replacement_restores_prior_map_and_sidecar(panel, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from segfix import inventory_state, inventory_ui
    p, _ = panel
    catalog = SimpleNamespace(path=str(tmp_path / "plot.ply"), global_shift=None, records={})
    old_csv = tmp_path / "old.csv"
    p.stem_map_path = str(old_csv)
    p.set_stem_map(STEMS, SHIFT)
    assert inventory_ui._persist_snapshot(None, p, catalog)
    saved = (tmp_path / "plot.ply.segfix.json").read_bytes()
    new_csv = tmp_path / "new.csv"
    new_csv.write_text("id,x,y\nnew,10,10\n")
    monkeypatch.setattr(inventory_ui.QFileDialog, "getOpenFileName", lambda *a: (str(new_csv), ""))
    monkeypatch.setattr(inventory_ui.AlignDialog, "exec", lambda self: inventory_ui.QDialog.Accepted)
    monkeypatch.setattr(inventory_ui.QMessageBox, "warning", lambda *a: None)
    def fail(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(inventory_state.os, "replace", fail)
    inventory_ui.load_stem_map(None, p, catalog)
    assert p.stems == STEMS and p.stem_map_path == str(old_csv)
    assert p.alignment.dx == 5.
    assert (tmp_path / "plot.ply.segfix.json").read_bytes() == saved


def test_malformed_progress_does_not_crash_or_overwrite(panel, tmp_path):
    p, _ = panel
    sidecar = tmp_path / "plot.ply.segfix.json"
    for malformed in (b"[]", b"null", b'{"done": 7}', b'{"inventory": []}'):
        sidecar.write_bytes(malformed)
        p._load_progress()
        assert p.done_ids == set() and p.stem_links == {}
        assert p._save_progress() is None
        assert sidecar.read_bytes() == malformed


def test_link_save_failure_retains_prior_link_and_snapshot(panel, tmp_path, monkeypatch):
    from segfix import inventory_state
    p, _ = panel
    cloud = tmp_path / "plot.ply"
    p.set_stem_map(STEMS, SHIFT)
    inventory_state.save_snapshot(cloud, None, "stems.csv", STEMS, SHIFT)
    sidecar = tmp_path / "plot.ply.segfix.json"
    original = sidecar.read_bytes()
    def fail(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(inventory_state.os, "replace", fail)
    p.inventory_table.selectRow(0)
    p.on_link_stem()
    assert p.stem_links == {}
    assert sidecar.read_bytes() == original


def test_done_next_does_not_advance_if_atomic_review_save_fails(panel, tmp_path, monkeypatch):
    from segfix import inventory_state
    p, _ = panel
    original = p.current
    inventory_state.save_snapshot(tmp_path / "plot.ply", None, "stems.csv", STEMS, SHIFT)
    sidecar = tmp_path / "plot.ply.segfix.json"
    before = sidecar.read_bytes()
    def fail(*args):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(inventory_state.os, "replace", fail)
    p.on_done_next()
    assert p.current == original and original not in p.done_ids
    assert sidecar.read_bytes() == before
    assert p.mark_done(original, True) is None


def test_export_requires_confirmation_and_omits_orphaned_manual_links(panel, tmp_path, monkeypatch):
    import csv
    from segfix import inventory_ui
    from types import SimpleNamespace
    p, _ = panel
    p.set_stem_map(STEMS, SHIFT)
    p.stem_links = {1: "missing", 2: "A2"}
    catalog = SimpleNamespace(records={1: SimpleNamespace(bbox=([0.,0.,0.],[2.,2.,2.]),centroid=[10.,10.,1.]),
                                       2: SimpleNamespace(bbox=([0.,0.,0.],[2.,2.,2.]),centroid=[13.,10.,1.])})
    monkeypatch.setattr(inventory_ui.QMessageBox, "question", lambda *a: inventory_ui.QMessageBox.Cancel)
    monkeypatch.setattr(inventory_ui.QFileDialog,"getSaveFileName",lambda *a: pytest.fail("must not export without confirmation"))
    inventory_ui.export_matches(None,p,catalog)
    out = tmp_path / "matches.csv"
    monkeypatch.setattr(inventory_ui.QMessageBox, "question", lambda *a: inventory_ui.QMessageBox.Yes)
    monkeypatch.setattr(inventory_ui.QFileDialog,"getSaveFileName",lambda *a: (str(out), ""))
    inventory_ui.export_matches(None,p,catalog)
    with out.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    assert [(r["tree_id"], r["stem_id"], r["matched_by"]) for r in rows] == [("2", "A2", "manual")]
    assert p.stem_links == {1: "missing", 2: "A2"}
