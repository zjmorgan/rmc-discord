"""Data application view."""

import numpy as np
import pyvista as pv
from qtpy.QtCore import Qt
from qtpy.QtGui import QBrush, QColor, QDoubleValidator
from qtpy.QtWidgets import (
    QSpinBox,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from rmc_discord.gui.views.base_view import BaseView, row, scalar_bar, set_icon, short
from rmc_discord.gui.views.plots import (CMAPS, LIMITS, PlotWidget, color_limits, colorbar, integer_ticks, metric_mesh,
                                         minor_ticks, norm)




def _cut_label(origin, direction, letters="hkl"):
    """Mantid-style name of the line ``origin + t direction``, e.g. ``(1,1,l)`` or ``(h,-h,2)``."""
    d = np.asarray(direction, float)
    letter = letters[int(np.flatnonzero(np.abs(d) > 1e-9)[0])]
    parts = []
    for o, c in zip(origin, d):
        o_text = f"{o:g}" if abs(o) > 1e-9 else ""
        if abs(c) < 1e-9:
            parts.append(o_text or "0")
            continue
        term = letter if np.isclose(c, 1) else ("-" + letter if np.isclose(c, -1) else f"{c:g}{letter}")
        parts.append(o_text + ("+" + term if o_text and not term.startswith("-") else term))
    return "(" + ",".join(parts) + ")"


TWIN_COLUMNS = ["Operator (x, y, z; h, k, l; or 60 [0,0,1])", "x, y, z", "h, k, l", "Fraction"]
SYMMETRY_COLUMNS = ["Use", "x, y, z", "h, k, l", "Source"]


def _table(columns):
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    return table


def _line(text, low=-1e6, high=1e6, decimals=5):
    line = QLineEdit(text)
    line.setValidator(QDoubleValidator(low, high, decimals, notation=QDoubleValidator.StandardNotation))
    return line


class DataView(BaseView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.tab_widget = QTabWidget(self)
        self._init_load_tab()
        self._init_slice_tab()
        self._init_cut_tab()
        self._init_symmetry_tab()
        self.add_tools(self.tab_widget)

    def _init_load_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        files_box = QGroupBox("Reduced data (MDHistoWorkspace NeXus)")
        grid = QGridLayout(files_box)  # a true table: label, path, browse
        self.file_lines, self.browse_buttons = {}, {}
        files = [("data", "Data:"), ("norm", "Normalization:"), ("subtract", "Background:"),
                 ("subtract_norm", "Background norm.:")]
        for i, (key, name) in enumerate(files):
            line = QLineEdit()
            line.setPlaceholderText({"data": "intensity, or counts with a normalization",
                                     "norm": "optional (data are then counts)",
                                     "subtract": "optional: subtracted, e.g. empty can or a high-T volume",
                                     "subtract_norm": "optional: normalization of the background counts"}[key])
            button = QPushButton("Browse", self)
            set_icon(button, "folder-open")
            self.file_lines[key], self.browse_buttons[key] = line, button
            grid.addWidget(QLabel(name), i, 0)
            grid.addWidget(line, i, 1)
            grid.addWidget(button, i, 2)
        self.load_button = QPushButton("Load NXS", self)
        set_icon(self.load_button, "file-import")
        self.data_info = QLabel("")
        self.data_info.setWordWrap(True)
        self.background_combo = QComboBox(self)
        self.background_combo.addItems(["Auto", "Normalized: data/norm − bkg", "Counts: (data − bkg)/norm"])
        self.background_combo.setToolTip("How a background without its own normalization is subtracted. Auto "
                                         "compares its scale with the data counts and the normalized data. With a "
                                         "background normalization, data/norm − bkg/bkg_norm is used.")
        self.background_scale_line = short(_line("1.0", 0, 1e6), 70)
        self.background_scale_line.setToolTip("Factor c on the background, e.g. (data − c·bkg)/norm "
                                              "(transmission or counting-time mismatch); 1.0 by default.")
        grid.addLayout(row(QLabel("Background is:"), self.background_combo, QLabel("Background scale:"),
                           self.background_scale_line), 4, 0, 1, 3)
        grid.addWidget(self.data_info, 5, 0, 1, 2)
        grid.addWidget(self.load_button, 5, 2)
        layout.addWidget(files_box)

        sample_box = QGroupBox("Observations (measured bins; equivalent bins merged)")
        rows = QVBoxLayout(sample_box)
        self.q_min_line = short(_line("0.0", 0, 100))
        self.q_max_line = short(_line("100.0", 0, 100))
        self.bragg_line = short(_line("0.15", 0, 10))
        self.rings_box = QCheckBox("Mask powder rings", self)
        rows.addLayout(row(QLabel("|Q| from"), self.q_min_line, QLabel("to"), self.q_max_line, QLabel("Å⁻¹"),
                            QLabel("   Bragg radius:"), self.bragg_line, QLabel("Å⁻¹"), self.rings_box))
        self.fence_line = short(QLineEdit(""), 50)
        self.fence_line.setPlaceholderText("off")
        self.fence_line.setValidator(QDoubleValidator(0.0, 100.0, 3, notation=QDoubleValidator.StandardNotation))
        self.fence_line.setToolTip("Tukey's fences: inside each Bragg sphere mask only the bins above Q3 + k·IQR of\n"
                                   "that sphere (the peak and its tails) instead of the whole sphere, e.g. k = 1.5.\n"
                                   "Empty: mask the whole sphere.")
        self.fence_combo = QComboBox(self)
        self.fence_combo.addItems(["Data", "Background", "Background and data"])
        self.fence_combo.setToolTip("Intensities the fences are found on. Background: the subtracted volume (e.g. the\n"
                                    "high-temperature data of a difference, whose peaks are strong and whose diffuse\n"
                                    "scattering is weak). Background and data: also on the data within the radius\n"
                                    "given, which catches peaks that do not subtract.")
        self.fence_radius_line = short(_line("0.25", 0, 10))
        self.fence_radius_line.setEnabled(False)
        self.fence_combo.currentIndexChanged.connect(lambda i: self.fence_radius_line.setEnabled(i == 2))
        rows.addLayout(row(QLabel("Tukey fences k:"), self.fence_line, QLabel("on"), self.fence_combo,
                           QLabel("data radius:"), self.fence_radius_line, QLabel("Å⁻¹"), stretch=True))
        self.strong_line = short(QLineEdit(""), 50)
        self.strong_line.setPlaceholderText("off")
        self.strong_line.setValidator(QDoubleValidator(0.0, 1.0, 6, notation=QDoubleValidator.StandardNotation))
        self.strong_line.setToolTip("Also mask the bins within the radius given of the Bragg positions (of every twin\n"
                                    "domain) whose |F|² exceeds this fraction of the largest, e.g. 0.05: the tails\n"
                                    "of the strongest peaks reach beyond the Bragg radius. Applied after the powder\n"
                                    "rings. Empty: off.")
        self.strong_radius_line = short(_line("0.5", 0, 10))
        self.strong_radius_line.setToolTip("Radius (Å⁻¹) of the mask of the strong peaks.")
        rows.addLayout(row(QLabel("Strong peaks: |F|² above"), self.strong_line, QLabel("of the largest, within"),
                           self.strong_radius_line, QLabel("Å⁻¹"), stretch=True))
        self.merge_combo = QComboBox(self)
        self.merge_combo.addItems(["Mean of Equivalents", "One per Orbit (symmetrized data)", "None"])
        self.symmetry_summary = QLabel("Load a CIF for the symmetry operators.")
        self.symmetry_summary.setToolTip("Operators and twin domains are chosen on the Symmetry && Twins tab.")
        rows.addLayout(row(QLabel("Merge:"), self.merge_combo, self.symmetry_summary, stretch=False))
        self.planes_line = QLineEdit()
        self.planes_line.setPlaceholderText("e.g. l = 0 ± 0.15; [1,1,0] = 2 ± 0.1 (r.l.u.)")
        self.planes_line.setToolTip("Exclude slabs |h·n − value| ≤ half width (and their symmetry equivalents), "
                                    "e.g. artefacts in the l = 0 plane. Separate several with ';'.")
        self.h_max_line = short(QLineEdit(""), 50)
        self.h_max_line.setPlaceholderText("off")
        self.h_max_line.setValidator(QDoubleValidator(0.0, 1000.0, 3, notation=QDoubleValidator.StandardNotation))
        self.h_max_line.setToolTip("Keep only the bins with |h|, |k| and |l| up to this value (r.l.u.): a cube in\n"
                                   "Miller indices, e.g. the region measured completely. Empty: no limit.")
        rows.addLayout(row(QLabel("Exclude planes:"), self.planes_line, QLabel("   |h|, |k|, |l| ≤"),
                           self.h_max_line))
        self.rod_axis_combo = QComboBox(self)
        self.rod_axis_combo.addItems(["h", "k", "l"])
        self.rod_axis_combo.setCurrentIndex(2)
        self.rods_line = QLineEdit()
        self.rods_line.setPlaceholderText("e.g. h+k=2n, k≠3n (empty: no rods)")
        self.rods_line.setToolTip("Exclude rods along a Miller axis through the integer positions of the other two\n"
                                  "indices that meet these reflection conditions (e.g. stacking-fault rods).")
        self.rod_width_lines = [short(_line("0.05", 0, 1), 50) for _ in range(2)]
        for line in self.rod_width_lines:
            line.setToolTip("Half width of the rods (r.l.u.) along the other two indices, in order.")
        rows.addLayout(row(QLabel("Exclude rods along"), self.rod_axis_combo, QLabel("at"), self.rods_line,
                           QLabel("±"), *self.rod_width_lines, QLabel("r.l.u.")))
        self.f_sys_line = short(_line("0.03", 0, 1))
        self.held_line = short(_line("0.1", 0, 0.9))
        self.sample_button = QPushButton("Sample", self)
        set_icon(self.sample_button, "braille")
        rows.addLayout(row(QLabel("Relative error floor:"), self.f_sys_line, QLabel("   Held out:"),
                            self.held_line, end=self.sample_button))
        self.sample_info = QLabel("")
        self.sample_info.setWordWrap(True)
        rows.addWidget(self.sample_info)
        layout.addWidget(sample_box)

        view_box = QGroupBox("3-D view")
        rows = QVBoxLayout(view_box)
        self.show_combo = QComboBox(self)
        self.show_combo.addItems(["Data planes", "Observations", "Observations and masks"])
        self.show_combo.setToolTip("Planes of the loaded volume (positions on the Slice tab), or the sampled "
                                   "observations (the merged, symmetry-reduced bins) with the masked bins.")
        self.color_combo = QComboBox(self)
        self.color_combo.addItems(["Intensity", "Held out"])
        rows.addLayout(row(QLabel("Show:"), self.show_combo, QLabel("Color:"), self.color_combo))
        self.point_spin = QSpinBox(self)
        self.point_spin.setRange(1, 20)
        self.point_spin.setValue(3)
        self.max_points_spin = QSpinBox(self)
        self.max_points_spin.setRange(1_000, 5_000_000)
        self.max_points_spin.setSingleStep(50_000)
        self.max_points_spin.setValue(300_000)
        self.max_points_spin.setGroupSeparatorShown(True)
        rows.addLayout(row(QLabel("Point size:"), self.point_spin, QLabel("Up to"), self.max_points_spin,
                            QLabel("points per layer")))
        layout.addWidget(view_box)
        layout.addStretch(1)

        self.tab_widget.addTab(tab, "Load && Sample")

    def _init_slice_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        controls = QHBoxLayout()
        self.normal_combo = QComboBox(self)
        self.normal_combo.addItems(["Axis 1/2", "Axis 1/3", "Axis 2/3"])
        self.slice_line = _line("0.0")
        self.thickness_line = _line("0.1", 0.0001, 100)
        controls.addWidget(self.normal_combo)
        controls.addWidget(QLabel("Slice:"))
        controls.addWidget(self.slice_line)
        controls.addWidget(QLabel("Thickness:"))
        controls.addWidget(self.thickness_line)
        layout.addLayout(controls)

        draw = QHBoxLayout()
        self.scale_combo = QComboBox(self)
        self.scale_combo.addItems(["Linear", "Log"])
        self.clim_combo = QComboBox(self)
        self.clim_combo.addItems(LIMITS)
        self.clim_combo.setCurrentIndex(2)
        self.cbar_combo = QComboBox(self)
        self.cbar_combo.addItems(list(CMAPS))
        self.points_box = QCheckBox("Show Sampled Points", self)
        self.points_box.setToolTip("Mark the commensurate points kept for the refinement (black dots).")
        self.masked_box = QCheckBox("Show Masked Points", self)
        self.masked_box.setToolTip("Mark commensurate points removed by the Bragg mask (red ×) and the "
                                   "powder-ring mask (orange +); sample the data first.")
        for w in (self.scale_combo, self.clim_combo, self.cbar_combo, self.points_box, self.masked_box):
            draw.addWidget(w)
        layout.addLayout(draw)

        planes = QHBoxLayout()
        planes.addWidget(QLabel("3-D planes at:"))
        self.plane_lines = [_line("0.0") for _ in range(3)]
        self.plane_labels = []
        for k, line in enumerate(self.plane_lines):
            label = QLabel(f"u{k + 1}")
            self.plane_labels.append(label)
            planes.addWidget(label)
            planes.addWidget(line)
        layout.addLayout(planes)

        self.slice_plot = PlotWidget(self)
        layout.addWidget(self.slice_plot, stretch=1)
        self.tab_widget.addTab(tab, "Slice")

    def _init_cut_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.cut_origin_lines = [short(_line(v), 60) for v in ("0", "0", "0")]
        self.cut_direction_lines = [short(_line(v), 60) for v in ("1", "0", "0")]
        layout.addLayout(row(QLabel("Origin (h, k, l) = ("), *self.cut_origin_lines, QLabel(")"),
                             QLabel("   Direction [h, k, l] = ["), *self.cut_direction_lines, QLabel("]")))
        self.cut_min_line, self.cut_max_line = short(QLineEdit(""), 70), short(QLineEdit(""), 70)
        for line in (self.cut_min_line, self.cut_max_line):
            line.setPlaceholderText("auto")
            line.setValidator(QDoubleValidator(-1e6, 1e6, 5, notation=QDoubleValidator.StandardNotation))
        self.cut_radius_line = short(_line("0.05", 1e-5, 100), 70)
        self.cut_radius_line.setToolTip("Bins whose centres are within this distance of the line (|Q| = 2π/d).")
        self.cut_step_line = short(QLineEdit(""), 70)
        self.cut_step_line.setPlaceholderText("auto")
        self.cut_step_line.setValidator(QDoubleValidator(1e-6, 100, 6, notation=QDoubleValidator.StandardNotation))
        self.cut_step_line.setToolTip("Step in t (r.l.u. of the direction); auto: the bin spacing along the line.")
        layout.addLayout(row(QLabel("t from"), self.cut_min_line, QLabel("to"), self.cut_max_line,
                             QLabel("   Radius"), self.cut_radius_line, QLabel("Å⁻¹   Step"), self.cut_step_line))
        self.cut_log_box = QCheckBox("Log", self)
        self.cut_bins_box = QCheckBox("Show bins", self)
        self.cut_bins_box.setChecked(True)
        self.cut_bins_box.setToolTip("Every bin in the cylinder (dots) behind the step means.")
        self.cut_band_box = QCheckBox("± σ band", self)
        self.cut_band_box.setToolTip("Mean ± the typical error of one bin (from the variance): the band the bins "
                                     "should scatter in if the errors are right.")
        self.cut_band_box.setChecked(True)
        self.cut_csv_button = QPushButton("CSV", self)
        set_icon(self.cut_csv_button, "file-csv")
        layout.addLayout(row(self.cut_log_box, self.cut_bins_box, self.cut_band_box, self.cut_csv_button))
        self.cut_info = QLabel("")
        self.cut_info.setWordWrap(True)
        layout.addWidget(self.cut_info)
        self.cut_plot = PlotWidget(self)
        layout.addWidget(self.cut_plot, stretch=1)
        self.tab_widget.addTab(tab, "Cut")

    def connect_cut(self, f):
        for line in (*self.cut_origin_lines, *self.cut_direction_lines, self.cut_min_line, self.cut_max_line,
                     self.cut_radius_line, self.cut_step_line):
            line.editingFinished.connect(f)
        for box in (self.cut_log_box, self.cut_bins_box, self.cut_band_box):
            box.clicked.connect(f)

    def connect_cut_csv(self, f):
        self.cut_csv_button.clicked.connect(f)

    def get_cut(self):
        """``(origin, direction, radius, step, (t_min, t_max))`` or None for invalid entries; None for auto fields."""
        lines = (*self.cut_origin_lines, *self.cut_direction_lines, self.cut_radius_line)
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        origin = [float(line.text()) for line in self.cut_origin_lines]
        direction = [float(line.text()) for line in self.cut_direction_lines]
        if not any(direction):
            return None

        def optional(line):
            return float(line.text()) if line.text().strip() and line.hasAcceptableInput() else None

        return (origin, direction, float(self.cut_radius_line.text()), optional(self.cut_step_line),
                (optional(self.cut_min_line), optional(self.cut_max_line)))

    def draw_cut(self, cut):
        """Step means with errors, the bins behind them and the ±σ band; ``cut`` from ``DataModel.cut``."""
        fig = self.cut_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if cut is None:
            self.cut_info.setText("The line misses the measured bins.")
            self.cut_plot.draw()
            return
        log = self.cut_log_box.isChecked()
        bins = cut["bins"]
        if self.cut_bins_box.isChecked() and len(bins["t"]):
            step = max(1, len(bins["t"]) // 50000)
            ax.plot(bins["t"][::step], bins["I"][::step], ".", ms=2, color="0.6", alpha=0.5, zorder=1,
                    label=f"bins ({len(bins['t']):,})")
        tt, mean = cut["t"], cut["mean"]
        gap = np.flatnonzero(np.diff(tt) > 1.5 * cut["step"]) + 1  # empty steps (e.g. the beam stop): no line across

        def broken(*arrays):
            return [np.insert(np.asarray(a, float), gap, np.nan) for a in arrays]

        lower_err = cut["error"]
        lower_one = cut["sigma"]
        if log:  # keep the lower limits positive on a log scale
            lower_err = np.minimum(lower_err, 0.9 * mean)
            lower_one = np.minimum(lower_one, 0.9 * mean)
        if self.cut_band_box.isChecked():
            bt, lo, hi = broken(tt, mean - lower_one, mean + cut["sigma"])
            ax.fill_between(bt, lo, hi, color="C0", alpha=0.2, lw=0, zorder=2, label="± σ of one bin")
        ax.errorbar(tt, mean, yerr=[lower_err, cut["error"]], fmt="o", ms=3, capsize=1.5, color="C0", zorder=3,
                    label="mean")
        bt, bm = broken(tt, mean)
        ax.plot(bt, bm, "-", lw=0.8, color="C0", zorder=3)
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(_cut_label(cut["origin"], cut["direction"]) + " (r.l.u.)")
        ax.set_ylabel("Intensity")
        L = cut["length"]
        top = ax.secondary_xaxis("top", functions=(lambda v: v * L, lambda v: v / L))
        top.set_xlabel("Q along the line (Å⁻¹)", fontsize=9)
        integer_ticks(ax, y=False)  # integer r.l.u. along the line
        minor_ticks(ax, y=not log)
        top.minorticks_on()
        ax.legend(fontsize=8)
        self.cut_plot.draw()
        chi2 = cut["chi2"]
        text = (f"{int(cut['n'].sum()):,} bins within {cut['radius']:g} Å⁻¹ of the line, {len(cut['t'])} steps of "
                f"{cut['step']:.4g}.")
        if chi2 is not None:
            text += (f" Scatter of the bins about their step means: χ²/N = {chi2:.3g} "
                     f"(≈ 1 when the errors describe the fluctuations; > 1 underestimated errors or structure "
                     f"within a step, < 1 overestimated).")
        self.cut_info.setText(text)

    def _init_symmetry_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        twins_box = QGroupBox("Twin domains (operator of each domain and its volume fraction; fractions sum to 1)")
        rows = QVBoxLayout(twins_box)
        self.twin_table = _table(TWIN_COLUMNS)
        self.twin_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.twin_table.setToolTip("The model is averaged over the domains with these fractions, and the Bragg "
                                   "peaks of every domain are masked. Give a domain's operator on x, y, z "
                                   "(direct) or on h, k, l (reciprocal, as Mantid's transformHKL), or as "
                                   "an axis-angle rotation such as '60 [0,0,1]' (degrees about a direct "
                                   "lattice direction, using the cell metric: pseudo-merohedral twins). The "
                                   "x, y, z and h, k, l forms are shown. The fractions sum to 1: the main domain takes "
                                   "1 minus the others.")
        rows.addWidget(self.twin_table)
        self.twin_condition_label = QLabel("")
        self.twin_condition_label.setWordWrap(True)
        rows.addWidget(self.twin_condition_label)
        self.add_twin_button = QPushButton("Add Domain", self)
        set_icon(self.add_twin_button, "plus")
        self.remove_twin_button = QPushButton("Remove Domain", self)
        set_icon(self.remove_twin_button, "minus")
        rows.addLayout(row(self.add_twin_button, self.remove_twin_button, stretch=True))
        layout.addWidget(twins_box, stretch=1)

        symmetry_box = QGroupBox("Symmetry operators (checked operators merge equivalent bins)")
        rows = QVBoxLayout(symmetry_box)
        self.symmetry_table = _table(SYMMETRY_COLUMNS)
        self.symmetry_table.setToolTip("Bins related by the checked operators (their group) are merged. Grey "
                                       "rows are not symmetries of the twinned data with these fractions.")
        rows.addWidget(self.symmetry_table)
        self.all_symmetry_button = QPushButton("Check Valid", self)
        self.no_symmetry_button = QPushButton("Identity Only", self)
        self.group_label = QLabel("")
        self.group_label.setWordWrap(True)
        rows.addLayout(row(self.all_symmetry_button, self.no_symmetry_button))
        rows.addWidget(self.group_label)
        layout.addWidget(symmetry_box, stretch=2)
        self.tab_widget.addTab(tab, "Symmetry && Twins")
        self.set_twins([("x, y, z", 1.0)])

    # symmetry and twins

    def connect_twins(self, f):
        self.twin_table.itemChanged.connect(lambda *_: f())
        self.add_twin_button.clicked.connect(lambda: self._add_twin(f))
        self.remove_twin_button.clicked.connect(lambda: self._remove_twin(f))

    def connect_symmetry(self, f):
        self.symmetry_table.itemChanged.connect(lambda *_: f())
        self.all_symmetry_button.clicked.connect(lambda: (self._check_symmetry(valid_only=True), f()))
        self.no_symmetry_button.clicked.connect(lambda: (self._check_symmetry(identity_only=True), f()))

    def set_twins(self, twins):
        """Rows ``(operator, fraction)``, the operator in x, y, z or h, k, l; the first is the main domain."""
        table = self.twin_table
        table.blockSignals(True)
        table.setRowCount(len(twins))
        for r, (op, fraction) in enumerate(twins):
            item = QTableWidgetItem(op)
            if r == 0:
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip("The main domain.")
            table.setItem(r, 0, item)
            for c in (1, 2):
                shown = QTableWidgetItem("")
                shown.setFlags(shown.flags() & ~Qt.ItemIsEditable)
                shown.setTextAlignment(Qt.AlignCenter)
                table.setItem(r, c, shown)
            item = QTableWidgetItem(fraction if isinstance(fraction, str) else f"{fraction:g}")
            if r == 0:
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setForeground(QBrush(QColor("gray")))
                item.setToolTip("1 minus the fractions of the other domains.")
            table.setItem(r, 3, item)
        table.blockSignals(False)

    def set_main_fraction(self, f):
        """The main domain's fraction, ``1 - sum`` of the others (``None`` when they are unreadable)."""
        table = self.twin_table
        if table.rowCount() and table.item(0, 3) is not None:
            table.blockSignals(True)
            table.item(0, 3).setText("?" if f is None else f"{f:.4g}")
            table.blockSignals(False)

    def set_twin_condition(self, text, error=False):
        self.twin_condition_label.setText(text)
        self.twin_condition_label.setStyleSheet("color: red;" if error else "")

    def set_twin_forms(self, forms):
        """The parsed ``(x, y, z, h, k, l)`` forms of each domain (``None`` for an unreadable one)."""
        table = self.twin_table
        table.blockSignals(True)
        for r, form in enumerate(forms[: table.rowCount()]):
            xyz, hkl = form if form is not None else ("?", "?")
            table.item(r, 1).setText(xyz)
            table.item(r, 2).setText(hkl)
        table.blockSignals(False)

    def _add_twin(self, f):
        rows = self.get_twin_rows()
        default = "-x, -y, z" if len(rows) == 1 else "x, y, z"
        try:  # half of what the main domain has left (0.5 for the first twin)
            main = 1.0 - sum(float(fraction) for _, fraction in rows[1:])
        except ValueError:
            main = 0.0
        self.set_twins(rows + [(default, f"{max(main, 0.0) / 2:.4g}")])
        f()

    def _remove_twin(self, f):
        rows = self.get_twin_rows()
        r = self.twin_table.currentRow()
        if len(rows) > 1:
            del rows[r if r > 0 else len(rows) - 1]
            self.set_twins(rows)
            f()

    def get_twin_rows(self):
        """``[(operator text, fraction text)]`` as entered."""
        table = self.twin_table
        return [tuple(table.item(r, c).text() if table.item(r, c) else "" for c in (0, 3))
                for r in range(table.rowCount())]

    def set_symmetry(self, rows):
        """Rows of :func:`~rmc_discord.pairs.twins.symmetry_operators`; valid ones are checked."""
        table = self.symmetry_table
        table.blockSignals(True)
        table.setRowCount(len(rows))
        grey = QBrush(QColor("gray"))
        for r, op in enumerate(rows):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            use.setCheckState(Qt.Checked if op["valid"] else Qt.Unchecked)
            use.setData(Qt.UserRole, bool(op["valid"]))
            table.setItem(r, 0, use)
            for c, text in enumerate((op["xyz"], op["hkl"], op["source"]), start=1):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setTextAlignment(Qt.AlignCenter)
                if not op["valid"]:
                    item.setForeground(grey)
                    item.setToolTip("Not a symmetry of the twinned data with these domain fractions.")
                table.setItem(r, c, item)
        table.blockSignals(False)

    def _check_symmetry(self, valid_only=False, identity_only=False):
        table = self.symmetry_table
        table.blockSignals(True)
        for r in range(table.rowCount()):
            on = r == 0 if identity_only else bool(table.item(r, 0).data(Qt.UserRole))
            table.item(r, 0).setCheckState(Qt.Checked if on else Qt.Unchecked)
        table.blockSignals(False)

    def get_symmetry_checks(self):
        table = self.symmetry_table
        return [table.item(r, 0).checkState() == Qt.Checked for r in range(table.rowCount())]

    def set_symmetry_checks(self, checks):
        table = self.symmetry_table
        table.blockSignals(True)
        for r, on in enumerate(checks[: table.rowCount()]):
            table.item(r, 0).setCheckState(Qt.Checked if on else Qt.Unchecked)
        table.blockSignals(False)

    def set_group_info(self, text, summary):
        self.group_label.setText(text)
        self.symmetry_summary.setText(summary)

    # ------------------------------------------------------------------

    def connect_browse(self, f):
        for key, button in self.browse_buttons.items():
            button.clicked.connect(lambda _=False, k=key: f(k))

    def connect_load(self, f):
        self.load_button.clicked.connect(f)

    def connect_sample(self, f):
        self.sample_button.clicked.connect(f)

    def connect_view(self, f):
        self.show_combo.currentIndexChanged.connect(f)
        self.color_combo.currentIndexChanged.connect(f)
        self.point_spin.editingFinished.connect(f)
        self.max_points_spin.editingFinished.connect(f)

    def get_view(self):
        """``(mode, color, point size, max points)``, mode in {"planes", "observations", "masks"}."""
        mode = ("planes", "observations", "masks")[self.show_combo.currentIndex()]
        color = ("intensity", "held out")[self.color_combo.currentIndex()]
        return mode, color, self.point_spin.value(), self.max_points_spin.value()

    def connect_slice(self, f):
        for combo in (self.normal_combo, self.scale_combo, self.clim_combo, self.cbar_combo):
            combo.currentIndexChanged.connect(f)
        self.slice_line.editingFinished.connect(f)
        self.thickness_line.editingFinished.connect(f)
        self.points_box.clicked.connect(f)
        self.masked_box.clicked.connect(f)
        for line in self.plane_lines:
            line.editingFinished.connect(f)

    def set_plane_names(self, names):
        for label, name in zip(self.plane_labels, names):
            label.setText(name)

    def get_planes(self):
        if not all(line.hasAcceptableInput() for line in self.plane_lines):
            return None
        return [float(line.text()) for line in self.plane_lines]

    def nxs_file_dialog(self):
        return self.open_file_dialog("Load NXS", "NeXus files (*.nxs *.h5)")

    def set_file(self, key, filename):
        self.file_lines[key].setText(filename)

    def get_files(self):
        return tuple(self.file_lines[k].text().strip() or None for k in ("data", "norm", "subtract", "subtract_norm"))

    def get_background_mode(self):
        return ("auto", "after", "before")[self.background_combo.currentIndex()]

    def get_background_scale(self):
        """Factor c on the background (1 when the field is empty or invalid)."""
        line = self.background_scale_line
        return float(line.text()) if line.text().strip() and line.hasAcceptableInput() else 1.0

    def set_data_info(self, text):
        self.data_info.setText(text)

    def set_sample_info(self, text):
        self.sample_info.setText(text)

    def get_sampling(self):
        """``|Q|`` range, Bragg radius, rings, error floor, merge mode, held-out fraction, planes.

        The symmetry operators and twin domains are added by the presenter.
        """
        lines = [self.q_min_line, self.q_max_line, self.bragg_line, self.f_sys_line, self.held_line]
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        merge = {0: "mean", 1: "first", 2: None}[self.merge_combo.currentIndex()]
        from rmc_discord.gui.models.data import parse_planes

        planes = parse_planes(self.planes_line.text())  # ValueError for unreadable text
        return (float(self.q_min_line.text()), float(self.q_max_line.text()), float(self.bragg_line.text()),
                self.rings_box.isChecked(), float(self.f_sys_line.text()), merge,
                float(self.held_line.text()), planes)

    def get_rods(self):
        """``None`` or ``(axis, conditions, half_widths)`` of :func:`~rmc_discord.pairs.sampling.rod_mask`."""
        text = self.rods_line.text().strip()
        if not text:
            return None
        from rmc_discord.pairs.sampling import parse_conditions

        conditions = parse_conditions(text)  # ValueError for unreadable text
        if not all(line.hasAcceptableInput() for line in self.rod_width_lines):
            raise ValueError("give the half widths of the rods")
        return self.rod_axis_combo.currentIndex(), conditions, tuple(float(l.text()) for l in self.rod_width_lines)

    def get_h_max(self):
        """``None`` or the largest ``|h|``, ``|k|``, ``|l|`` kept (r.l.u.)."""
        text = self.h_max_line.text().strip()
        return float(text) if text and float(text) > 0 else None

    def get_strong(self):
        """``None`` or ``(fraction, radius)`` of :func:`~rmc_discord.pairs.sampling.strong_bragg_mask`."""
        text = self.strong_line.text().strip()
        if not text or float(text) <= 0:
            return None
        if not self.strong_radius_line.hasAcceptableInput():
            raise ValueError("give the radius of the strong-peak mask")
        return float(text), float(self.strong_radius_line.text())

    def get_fences(self):
        """``None`` (whole Bragg spheres) or ``(k, on, radius)`` for :meth:`DataModel.sample`."""
        text = self.fence_line.text().strip()
        if not text:
            return None
        k = float(text)
        if k <= 0:
            return None
        mode = self.fence_combo.currentIndex()
        if mode == 2 and not self.fence_radius_line.hasAcceptableInput():
            raise ValueError("give the radius of the fences on the data")
        return k, ("data", "background", "background")[mode], float(self.fence_radius_line.text()) if mode == 2 else None

    def get_slice(self):
        if not (self.slice_line.hasAcceptableInput() and self.thickness_line.hasAcceptableInput()):
            return None
        normal = {"Axis 1/2": 2, "Axis 1/3": 1, "Axis 2/3": 0}[self.normal_combo.currentText()]
        return normal, float(self.slice_line.text()), float(self.thickness_line.text())

    def show_masked(self):
        return self.masked_box.isChecked()

    def get_slice_style(self):
        return (self.scale_combo.currentText(), self.clim_combo.currentText(),
                CMAPS[self.cbar_combo.currentText()], self.points_box.isChecked())

    # ------------------------------------------------------------------

    def draw_slice(self, image, edges_a, edges_b, transform, labels, title, points=None, masked=None):
        scale, limits, cmap, show_points = self.get_slice_style()
        fig = self.slice_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        skew, aspect = transform
        mesh, T = metric_mesh(ax, image, edges_a, edges_b, skew, aspect, cmap=cmap,
                              norm=norm(image, limits, scale), rasterized=True)
        if show_points and points is not None and len(points):
            step = max(1, len(points) // 50000)
            ax.scatter(points[::step, 0], points[::step, 1], s=0.5, c="k", alpha=0.3, transform=T + ax.transData)
        if masked:
            for key, marker, color in (("bragg", "x", "red"), ("rings", "+", "orange"), ("planes", "_", "purple"),
                                       ("rods", "|", "magenta"), ("strong", "x", "darkred")):
                p = masked.get(key)
                if p is not None and len(p):
                    ax.scatter(p[:, 0], p[:, 1], s=8, marker=marker, c=color, lw=0.6, transform=T + ax.transData,
                               label=f"{key} mask ({len(p):,})")
            if any(len(p) for p in masked.values() if p is not None):
                ax.legend(fontsize=7, loc="upper right")
        colorbar(fig, mesh, ax=ax, shrink=0.8)
        ax.set_xlabel(f"{labels[0]} (r.l.u.)")
        ax.set_ylabel(f"{labels[1]} (r.l.u.)")
        ax.set_title(title)
        self.slice_plot.draw()

    def draw_planes(self, planes):
        """Three planes of the volume in Cartesian reciprocal space; NaN bins are transparent."""
        scale, limits, cmap, _ = self.get_slice_style()
        values = []
        for _, image in planes:
            image = np.array(image, dtype=float)
            if scale == "Log":
                with np.errstate(divide="ignore", invalid="ignore"):
                    image = np.where(image > 0, np.log10(image), np.nan)
            values.append(image)
        both = np.concatenate([v.ravel() for v in values])
        clim = color_limits(both, limits)
        title = "log10 I" if scale == "Log" else "I"
        self.clear_scene()
        for (points, _), image in zip(planes, values):
            grid = pv.StructuredGrid(*(points[..., k][..., None] for k in range(3)))
            grid.cell_data[title] = image.ravel(order="F")
            self.plotter.add_mesh(grid, scalars=title, cmap=cmap, clim=clim, nan_opacity=0.0, lighting=False,
                                  scalar_bar_args=scalar_bar(title))
        self.reset_scene()

    def draw_cloud(self, layers, point_size=3):
        """Observation layers from :meth:`DataModel.cloud`: scalar-colored points or solid-colored masks."""
        self.clear_scene()
        _, limits, cmap, _ = self.get_slice_style()
        for layer in layers:
            cloud = pv.PolyData(np.ascontiguousarray(layer["points"], dtype=float))
            if "scalars" in layer:
                values = layer["scalars"]
                cloud[layer["name"]] = values
                clim = layer.get("clim") or color_limits(values, limits)
                self.plotter.add_mesh(cloud, scalars=layer["name"], cmap=layer.get("cmap", cmap), clim=clim,
                                      point_size=point_size, render_points_as_spheres=False, lighting=False,
                                      scalar_bar_args=scalar_bar(layer["name"]))
            else:
                self.plotter.add_mesh(cloud, color=layer["color"], point_size=point_size,
                                      render_points_as_spheres=False, lighting=False, label=layer["name"])
        self.reset_scene()
