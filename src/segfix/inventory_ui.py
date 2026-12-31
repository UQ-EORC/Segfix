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

"""Loading a stem map, and putting it where the trees are.

The alignment dialog is the whole of the coordinate problem: a stem map
arrives in the cloud's CRS, in a local plot frame, or in a global one from a
handheld GPS, and the operator has to be able to see which of those happened
and that the fit landed. So it fits automatically on open, says in metres
how well it did, and lets the shift be nudged by hand with the cylinders
redrawing as it moves.
"""

from __future__ import annotations

import math
from pathlib import Path

from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from . import inventory, inventory_state


class AlignDialog(QDialog):
    """Fit, show and nudge the shift from stem-map to cloud coordinates.

    Live: every change is pushed to the panel as it happens, so the stems
    move over the cloud while the dialog is open. Cancel puts back the
    alignment that was in force when it opened.
    """

    def __init__(self, panel, trees, parent=None, *, cloud_shift=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Align stem map")
        self.panel = panel
        self.trees = list(trees)
        self._original = panel.alignment

        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        form = QFormLayout()
        self.dx = self._spin(panel.alignment.dx)
        self.dy = self._spin(panel.alignment.dy)
        form.addRow("Shift X (m)", self.dx)
        form.addRow("Shift Y (m)", self.dy)
        layout.addLayout(form)

        row = QHBoxLayout()
        self.fit_btn = QPushButton("Fit automatically")
        self.fit_btn.setToolTip(
            "Find the shift from the pattern of stems, ignoring trees that "
            "only one of the two has"
        )
        self.fit_btn.clicked.connect(self.fit)
        row.addWidget(self.fit_btn)
        self.zero_btn = QPushButton("No shift")
        self.zero_btn.setToolTip("For a stem map already in the cloud's CRS")
        self.zero_btn.clicked.connect(
            lambda: (self.dx.setValue(0.0), self.dy.setValue(0.0))
        )
        row.addWidget(self.zero_btn)
        self.cloud_shift_btn = QPushButton("Use cloud shift")
        self.cloud_shift_btn.setToolTip(
            "Use the same XY shift as the points, only for a stem map in the original cloud CRS"
        )
        self.cloud_shift_btn.setEnabled(cloud_shift is not None)
        if cloud_shift is not None:
            self.cloud_shift_btn.clicked.connect(
                lambda: (self.dx.setValue(float(cloud_shift[0])),
                         self.dy.setValue(float(cloud_shift[1])))
            )
        row.addWidget(self.cloud_shift_btn)
        row.addStretch(1)
        layout.addLayout(row)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._apply()

    def _spin(self, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        # Wide enough for a UTM easting: a local stem map's shift is the
        # whole coordinate.
        spin.setRange(-1e9, 1e9)
        spin.setDecimals(2)
        spin.setSingleStep(0.5)
        spin.setValue(value)
        spin.valueChanged.connect(self._apply)
        return spin

    def fit(self) -> None:
        fitted = inventory.fit_shift(self.panel.stems, self.trees)
        self.dx.blockSignals(True)
        self.dy.blockSignals(True)
        self.dx.setValue(fitted.dx)
        self.dy.setValue(fitted.dy)
        self.dx.blockSignals(False)
        self.dy.blockSignals(False)
        self._apply()

    def _apply(self) -> None:
        alignment = inventory.alignment_quality(
            self.panel.stems,
            self.trees,
            inventory.Alignment(dx=self.dx.value(), dy=self.dy.value()),
        )
        self.panel.set_alignment(alignment)
        self.summary.setText(
            f"{len(self.panel.stems)} stems · {len(self.trees)} trees in the "
            f"plot\n{alignment.describe()}"
        )

    def reject(self) -> None:
        self.panel.set_alignment(self._original)
        super().reject()


def _tree_stats(panel, catalog):
    """Stats for every tree in the plot, cheaply.

    From the catalog's per-tree boxes — the alignment needs the whole plot,
    and the loaded working set is one tree and its neighbours. The tree under
    review is measured properly from its points and substituted in, because
    that is the one the operator is looking at.
    """
    stats = inventory.stats_from_records(getattr(catalog, "records", {}))
    measured = panel.tree_stats()
    if measured is not None:
        stats = [measured if s.tree_id == measured.tree_id else s for s in stats]
    return stats


def load_stem_map(win, panel, catalog) -> None:
    """Inventory ▸ Load Stem Map…: read a CSV, align it, draw it."""
    path, _ = QFileDialog.getOpenFileName(
        win, "Load stem map", str(Path.home()), "CSV (*.csv *.txt);;All files (*)"
    )
    if not path:
        return
    try:
        stems, columns = inventory.load_stem_map(path)
    except (OSError, ValueError) as exc:
        QMessageBox.critical(win, "Couldn't read the stem map", str(exc))
        return
    if not stems:
        QMessageBox.warning(
            win, "Empty stem map", f"{path} has no rows with X/Y coordinates."
        )
        return

    if (len({stem.stem_id for stem in stems}) != len(stems) or
            any(not math.isfinite(value) for stem in stems
                for value in (stem.x, stem.y, stem.dbh, stem.height) if value is not None)):
        QMessageBox.warning(win, "Invalid stem map",
                            "Each stem needs a unique ID and finite measurements.")
        return
    # Links are keyed by field ID, not by the CSV path. Never silently reuse
    # them for a different (or legacy unidentifiable) set of measurements.
    if panel.stem_links and stems != panel.stems:
        if QMessageBox.question(
            win, "Reuse existing inventory links?",
            "Existing manual links are keyed by stem ID. This map differs from "
            "the currently loaded snapshot (or no snapshot is loaded). Keep "
            "those links and inspect them against this map? No links will be "
            "deleted. Cancel to leave the previous map as it was.",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
        ) != QMessageBox.Yes:
            return
    _warn_if_unshifted(win, panel, catalog)
    old_map = (panel.stem_map_path, panel.stems, panel.alignment)
    panel.stem_map_path = path
    panel.set_stem_map(stems, inventory.Alignment())
    trees = _tree_stats(panel, catalog)
    dialog = AlignDialog(panel, trees, win, cloud_shift=catalog.global_shift)
    dialog.fit()  # an answer on screen before anything is touched by hand
    used = ", ".join(f"{k}={v}" for k, v in sorted(columns.items()))
    if dialog.exec() != QDialog.Accepted:
        panel.stem_map_path, previous_stems, previous_alignment = old_map
        panel.set_stem_map(previous_stems, previous_alignment)
        return
    if not _persist_snapshot(win, panel, catalog):
        panel.stem_map_path, previous_stems, previous_alignment = old_map
        panel.set_stem_map(previous_stems, previous_alignment)
        return
    if panel.on_inventory_changed is not None:
        panel.on_inventory_changed()
    panel.c.view.status = (
        f"Loaded {len(stems)} stems from {Path(path).name} ({used}). "
        f"{panel.alignment.describe()}"
    )


def _persist_snapshot(win, panel, catalog) -> bool:
    try:
        inventory_state.save_snapshot(catalog.path, catalog.global_shift,
                                      Path(panel.stem_map_path).name,
                                      panel.stems, panel.alignment)
    except (OSError, ValueError, TypeError) as exc:
        QMessageBox.warning(win, "Stem map not saved",
                            f"The previous map and alignment remain in use: {exc}")
        return False
    return True


def restore_stem_map(win, panel, catalog) -> None:
    """Restore when a project opens, without reading the old external CSV."""
    try:
        saved = inventory_state.load_snapshot(catalog.path, catalog.global_shift)
        if saved is None:
            return
        name, stems, alignment = saved
        alignment = inventory.alignment_quality(stems, _tree_stats(panel, catalog), alignment)
    except (OSError, ValueError, TypeError) as exc:
        QMessageBox.warning(win, "Saved stem map not restored", str(exc))
        return
    # Used only as the export dialog's suggested name, not a source to read.
    panel.stem_map_path = str(Path(catalog.path).parent / name)
    panel.set_stem_map(stems, alignment)
    panel.c.view.status = f"Restored saved stem map {name} ({len(stems)} stems). {alignment.describe()}"


def _warn_if_unshifted(win, panel, catalog=None) -> None:
    """Say so when the cloud is still in raw georeferenced coordinates.

    Coordinates are held as float32, which carries about seven digits: a
    northing of 7,223,250 m is then kept to the nearest half metre, and both
    the stem positions and the circle fitted at breast height are built out
    of differences far smaller than that. Matching still runs, but it is
    matching mush — measured on a synthetic UTM plot, DBH came back 20 cm
    out against 1 cm with the shift applied. Reopening and accepting the
    global shift fixes it.
    """
    from .treecatalog import needs_global_shift

    if getattr(catalog, "global_shift", panel.c.cloud.global_shift) is not None:
        return
    # Use the resident catalog's inexpensive bounding boxes; the editing
    # canvas may be empty until the first stem/tree is selected.
    import numpy as np
    boxes = [record.bbox for record in getattr(catalog, "records", {}).values()]
    if boxes:
        mins = np.min([box[0] for box in boxes], axis=0)
        maxs = np.max([box[1] for box in boxes], axis=0)
    else:
        coords = panel.c.view.coords
        if not len(coords):
            return
        mins, maxs = coords.min(axis=0), coords.max(axis=0)
    if not needs_global_shift(mins, maxs):
        return
    QMessageBox.warning(
        win, "Large coordinates",
        "This cloud is still in its original georeferenced coordinates, "
        "which segfix holds to about half a metre.\n\nStem positions, "
        "heights and the DBH fitted at breast height will all be imprecise, "
        "and matching with them is unreliable. Reopen the project and "
        "accept the global shift it offers.",
    )


def align_stem_map(win, panel, catalog) -> None:
    """Inventory ▸ Align to Cloud…: re-open the alignment dialog."""
    if not panel.stems:
        QMessageBox.information(
            win, "No stem map", "Load a stem map first (Inventory ▸ Load Stem Map…)."
        )
        return
    previous = panel.alignment
    dialog = AlignDialog(panel, _tree_stats(panel, catalog), win,
                         cloud_shift=catalog.global_shift)
    if dialog.exec() == QDialog.Accepted and not _persist_snapshot(win, panel, catalog):
        panel.set_alignment(previous)
    if panel.on_inventory_changed is not None:
        panel.on_inventory_changed()


def export_matches(win, panel, catalog) -> None:
    """Inventory ▸ Export Matches…: the whole plot's tree ↔ stem table.

    Links made by hand win; every other tree is filled in by the automatic
    one-to-one matching, with the stems already taken left out of it. The
    file therefore says what the operator decided *and* what the plot looks
    like where nobody has decided yet — and which is which, in the
    ``matched_by`` column.
    """
    if not panel.stems:
        QMessageBox.information(
            win, "No stem map", "Load a stem map first (Inventory ▸ Load Stem Map…)."
        )
        return
    trees = _tree_stats(panel, catalog)
    by_id = {stem.stem_id: stem for stem in panel.stems}
    by_tree = {tree.tree_id: tree for tree in trees}
    if len(by_id) != len(panel.stems):
        QMessageBox.warning(win, "Resolve duplicate stem IDs",
                            "Load a stem map with unique field IDs before exporting matches.")
        return
    # Never silently replace a missing or ambiguous manual link with an
    # automatic match. Exclude its tree and stem from auto matching; let the
    # operator explicitly export the other pairs without altering the links.
    link_counts = {}
    for stem_id in panel.stem_links.values():
        link_counts[stem_id] = link_counts.get(stem_id, 0) + 1
    matches = {}
    for tree_id, stem_id in panel.stem_links.items():
        stem, tree = by_id.get(stem_id), by_tree.get(tree_id)
        if stem is None or tree is None or link_counts[stem_id] != 1:
            continue
        ranked = inventory.candidates(
            tree, [stem], panel.alignment,
            tolerances=inventory.Tolerances(max_distance=float("inf")),
        )
        if ranked:
            matches[tree_id] = ranked[0]
    manual = set(matches)
    invalid = set(panel.stem_links) - manual
    if invalid and QMessageBox.question(
        win, "Omit missing or ambiguous manual links?",
        f"{len(invalid)} saved manual link(s) refer to a missing or ambiguous tree/stem. "
        "Export the remaining pairs without these links? Their tree and stem "
        "IDs will not be automatically matched, and the saved links remain unchanged.",
        QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
    ) != QMessageBox.Yes:
        return
    rest = [t for t in trees if t.tree_id not in panel.stem_links]
    free = [s for s in panel.stems if s.stem_id not in panel.stem_links.values()]
    matches.update(inventory.match_all(rest, free, panel.alignment))

    default = str(Path(panel.stem_map_path or "matches.csv").with_suffix(""))
    path, _ = QFileDialog.getSaveFileName(
        win, "Export inventory matches", f"{default}_matches.csv", "CSV (*.csv)"
    )
    if not path:
        return
    try:
        inventory.write_matches(
            path, matches, trees, panel.alignment, manual=manual
        )
    except OSError as exc:
        QMessageBox.critical(win, "Export failed", str(exc))
        return
    panel.c.view.status = (
        f"Exported {len(matches)} match(es) to {path} "
        f"({len(manual)} linked by hand)"
        + (f"; {len(invalid)} invalid manual links omitted" if invalid else "")
    )


def clear_stem_map(win, panel, catalog) -> None:
    """Inventory ▸ Clear Stem Map: stop drawing it. Links are kept — they
    live in the project sidecar, and reloading the same map brings them
    back."""
    try:
        inventory_state.clear_snapshot(catalog.path)
    except (OSError, ValueError, TypeError) as exc:
        QMessageBox.warning(win, "Stem map not cleared", str(exc))
        return
    panel.set_stem_map([], inventory.Alignment())
    panel.stem_map_path = None
    panel.c.view.status = "Stem map cleared"
