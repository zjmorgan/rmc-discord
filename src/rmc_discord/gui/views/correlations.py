"""Correlations application view."""

import numpy as np
import pyvista as pv
from matplotlib.transforms import Affine2D
from qtpy.QtCore import Qt
from qtpy.QtGui import QDoubleValidator, QIntValidator
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from rmc_discord.gui.models.correlations import NAMES
from rmc_discord.gui.models.display import add_spheres
from rmc_discord.gui.views.base_view import BaseView, row, scalar_bar, set_icon, short
from rmc_discord.gui.views.plots import PlotWidget, colorbar, minor_ticks


def _integer(text):
    line = QLineEdit(text)
    line.setValidator(QIntValidator(-99, 99))
    line.setMaximumWidth(48)
    return line


def _miller(v, brackets="()"):
    """``(0,0,1)``: comma-delimited indices."""
    return brackets[0] + ",".join(f"{int(x)}" for x in v) + brackets[1]


def _direction_names(*directions, normal=None):
    """
    Mantid-style names of direct-lattice directions (``[x,0,0]``, ``[y,y,0]``,
    ``[0,0,z]``), as the reciprocal axes ``[h,h,0]`` of the data: each
    direction takes the letter of its axis, completed to three by ``normal``.
    """
    from rmc_discord.gui.models.data import DataModel

    cols = [np.asarray(d, float) for d in directions]
    if len(cols) == 1:  # a lone direction: the letter of its first nonzero component
        d = cols[0]
        k = int(np.flatnonzero(~np.isclose(d, 0))[0])
        W = np.eye(3)
        W[:, k] = d
        return [DataModel.axis_names_of(W, "xyz")[k]]
    W = np.column_stack(cols + [np.asarray(normal, float)])
    return DataModel.axis_names_of(W, "xyz")[: len(cols)]


def _line(text, low=0, high=1e4):
    line = QLineEdit(text)
    line.setValidator(QDoubleValidator(low, high, 4, notation=QDoubleValidator.StandardNotation))
    return line


class CorrelationsView(BaseView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.recip_box.setChecked(False)
        tools = QWidget(self)
        layout = QVBoxLayout(tools)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._init_channel_box())
        self.tab_widget = QTabWidget(self)
        self._init_slice_tab()
        self._init_cut_tab()
        self._init_shells_tab()
        layout.addWidget(self.tab_widget, stretch=1)
        self.add_tools(tools)

    def _init_channel_box(self):
        box = QGroupBox("Refined correlations")
        rows = QVBoxLayout(box)
        self.quantity_combo = QComboBox(self)
        self.normalize_box = QCheckBox("Correlation coefficients (occupancy)", self)
        self.normalize_box.setChecked(True)
        self.scale_line = short(QLineEdit(""), 110)
        self.scale_line.setPlaceholderText("arbitrary units")
        self.scale_line.setValidator(QDoubleValidator(0.0, 1e300, 6, notation=QDoubleValidator.ScientificNotation))
        self.scale_line.setToolTip("Difference data fix only scale x <S.S>; enter the scale (e.g. from a fit of the "
                                   "low-temperature volume, where the unit self term sets it) to show <S.S>.")
        self.scale_label = QLabel("Scale:")
        rows.addLayout(row(QLabel("Channel:"), self.quantity_combo, self.normalize_box, self.scale_label,
                           self.scale_line))
        self.set_difference(False)
        self.pair_combo = QComboBox(self)
        self.pair_combo.addItem("All pairs")
        self.r_min_line = short(_line("0"), 60)
        self.r_max_line = short(_line("20"), 60)
        self.hdf5_button = QPushButton("HDF5", self)
        self.hdf5_button.setToolTip("Save the correlation table (HDF5).")
        set_icon(self.hdf5_button, "floppy-disk")
        self.csv_button = QPushButton("CSV", self)
        self.csv_button.setToolTip("Write the shells (CSV).")
        set_icon(self.csv_button, "file-csv")
        export = QHBoxLayout()
        export.addWidget(self.hdf5_button)
        export.addWidget(self.csv_button)
        rows.addLayout(row(QLabel("Pairs:"), self.pair_combo, QLabel("r from"), self.r_min_line, QLabel("to"),
                           self.r_max_line, QLabel("Å")))
        self.color_scale_combo = QComboBox(self)
        self.color_scale_combo.addItems(["Linear", "Arcsinh"])
        self.color_scale_combo.setToolTip("Arcsinh colors: linear within ± the width, logarithmic beyond, so weak "
                                          "correlations stand out next to strong ones (slice and 3-D map).")
        self.asinh_width_line = short(_line("0.05", 1e-6, 1), 60)
        self.asinh_width_line.setToolTip("Linear width of the arcsinh scale as a fraction of the largest |C| shown; "
                                         "smaller exaggerates weak correlations more.")
        self.asinh_width_label = QLabel("linear width")
        self.asinh_width_unit = QLabel("× max |C|")
        rows.addLayout(row(QLabel("Colors:"), self.color_scale_combo, self.asinh_width_label, self.asinh_width_line,
                           self.asinh_width_unit, stretch=True))
        self.color_scale_combo.currentIndexChanged.connect(self._color_scale_changed)
        self._color_scale_changed()
        info = QHBoxLayout()
        self.info = QLabel("Refine the correlations first (Refinement).")
        self.info.setWordWrap(True)
        info.addWidget(self.info, stretch=1)
        info.addLayout(export)
        rows.addLayout(info)
        return box

    def _init_shells_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.marker_spin = short(_line("1.0", 0.01, 100), 60)
        self.marker_spin.setToolTip("Sphere size of the 3-D view.")
        layout.addLayout(row(QLabel("3-D sphere size:"), self.marker_spin))
        splitter = QSplitter(Qt.Vertical)
        self.shell_plot = PlotWidget(self)
        splitter.addWidget(self.shell_plot)
        self.shell_table = QTableWidget(0, 5)
        self.shell_table.setHorizontalHeaderLabels(["Pair", "Distance (Å)", "Value", "Error", "Vectors"])
        self.shell_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.shell_table.verticalHeader().setVisible(False)
        self.shell_table.setAlternatingRowColors(True)
        splitter.addWidget(self.shell_table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)
        self.tab_widget.addTab(tab, "Shells")

    def _init_slice_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.h_line, self.k_line, self.l_line = (_integer(v) for v in ("0", "0", "1"))
        self.d_line = short(_line("0", -1e4, 1e4), 60)
        self.tol_line = short(_line("0.01", 0, 10), 60)
        self.slice_size_line = short(_line("40", 0.1, 1e4), 60)
        layout.addLayout(row(QLabel("Plane (h, k, l) = ("), self.h_line, self.k_line, self.l_line,
                             QLabel("),  (h, k, l) · [x, y, z] ="),
                             self.d_line, QLabel("±"), self.tol_line, QLabel("   marker size:"),
                             self.slice_size_line))
        note = QLabel("Coincident vectors of different site pairs are averaged.")
        layout.addWidget(note)
        self.slice_plot = PlotWidget(self)
        layout.addWidget(self.slice_plot, stretch=1)
        self.tab_widget.addTab(tab, "Slice")

    def _init_cut_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.cut_mode_combo = QComboBox(self)
        self.cut_mode_combo.addItem("Line", "line")
        self.cut_mode_combo.addItem("Projection", "projection")
        self.cut_mode_combo.setToolTip("Line: each pair vector near the line. Projection: the vectors of each "
                                       "layer perpendicular to [x, y, z] combined (e.g. interlayer correlations).")
        self.u_line, self.v_line, self.w_line = (_integer(v) for v in ("0", "0", "1"))
        self.origin_lines = [short(_line("0", -100, 100), 50) for _ in range(3)]
        for line in self.origin_lines:
            line.setToolTip("Origin of the line (fractional); pair vectors are measured from it.")
        layout.addLayout(row(QLabel("Mode:"), self.cut_mode_combo, QLabel("   Direction [x, y, z] = ["),
                             self.u_line, self.v_line, self.w_line, QLabel("]   origin ("), *self.origin_lines, QLabel(")")))
        self._cut_radius = {"line": "0.1", "projection": "10"}
        self.cut_radius_line = short(_line("0.1", 0, 1e4), 60)
        self.cut_radius_line.setToolTip("Radius of the cylinder around the line (Å): small for a line cut, the "
                                        "in-plane extent of the layers for a projection.")
        self.cut_group_line = short(_line("0.05", 0, 100), 60)
        self.cut_group_line.setToolTip("Vectors whose coordinates along [x, y, z] differ by less than this (Å) "
                                       "form one layer.")
        self.cut_group_label = QLabel("   layers within")
        self.cut_group_unit = QLabel("Å")
        self.cut_value_combo = QComboBox(self)
        self.cut_value_combo.addItem("Layer sum per site", "value")
        self.cut_value_combo.addItem("Layer mean", "mean")
        self.cut_value_combo.setToolTip("Sum over the layer's cross-section per origin site (a site's "
                                        "correlation with the layer), or the mean over its vectors.")
        layout.addLayout(row(QLabel("Radius ±"), self.cut_radius_line, QLabel("Å"), self.cut_group_label,
                             self.cut_group_line, self.cut_group_unit, self.cut_value_combo))
        self.fold_box = QCheckBox("Fold ±s", self)
        self.fold_box.setToolTip("Overlay -s on +s (C_ij(r) = C_ji(-r)): a check of the refinement.")
        self.log_box = QCheckBox("Log |C|", self)
        self.fit_box = QCheckBox("Fit correlation length", self)
        self.fit_box.setToolTip("C = exp(-|s|/ξ) (a cos q|s| + b sin q|s|) through the points beyond s = 0, "
                                "signs included: monotonic (q = 0), alternating or oscillating about zero.")
        self.envelope_box = QCheckBox("± envelope", self)
        self.envelope_box.setToolTip("Draw the envelope ±A exp(-|s|/ξ) of the fit (A = √(a² + b²)).")
        self.cut_csv_button = QPushButton("CSV", self)
        self.cut_csv_button.setToolTip("Write the cut (CSV).")
        set_icon(self.cut_csv_button, "file-csv")
        layout.addLayout(row(self.fold_box, self.log_box, self.fit_box, self.envelope_box, self.cut_csv_button,
                             stretch=True))
        self.cut_info = QLabel("")
        self.cut_info.setWordWrap(True)
        layout.addWidget(self.cut_info)
        self.cut_plot = PlotWidget(self)
        layout.addWidget(self.cut_plot, stretch=1)
        self.tab_widget.addTab(tab, "Cut")
        self.cut_mode_combo.currentIndexChanged.connect(self._cut_mode_changed)
        self._cut_mode = "line"
        self._cut_mode_changed()

    def _cut_mode_changed(self, *args):
        mode = self.cut_mode_combo.currentData()
        if mode != self._cut_mode:  # each mode keeps its own radius
            self._cut_radius[self._cut_mode] = self.cut_radius_line.text()
            self.cut_radius_line.setText(self._cut_radius[mode])
            self._cut_mode = mode
        projection = mode == "projection"
        for w in (self.cut_group_label, self.cut_group_line, self.cut_group_unit, self.cut_value_combo):
            w.setVisible(projection)

    # ------------------------------------------------------------------

    def connect_cut(self, f):
        self.cut_mode_combo.currentIndexChanged.connect(f)
        self.cut_value_combo.currentIndexChanged.connect(f)
        for line in (self.u_line, self.v_line, self.w_line, *self.origin_lines, self.cut_radius_line,
                     self.cut_group_line):
            line.editingFinished.connect(f)
        for box in (self.fold_box, self.log_box, self.fit_box, self.envelope_box):
            box.clicked.connect(f)

    def connect_cut_csv(self, f):
        self.cut_csv_button.clicked.connect(f)

    def get_cut(self):
        """``(mode, uvw, origin, radius, group, value, fold, log, fit, envelope)`` or None for invalid entries."""
        lines = (self.u_line, self.v_line, self.w_line, *self.origin_lines, self.cut_radius_line,
                 self.cut_group_line)
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        uvw = [int(line.text()) for line in (self.u_line, self.v_line, self.w_line)]
        origin = [float(line.text()) for line in self.origin_lines]
        return (self.cut_mode_combo.currentData(), uvw, origin, float(self.cut_radius_line.text()),
                float(self.cut_group_line.text()), self.cut_value_combo.currentData(), self.fold_box.isChecked(),
                self.log_box.isChecked(), self.fit_box.isChecked(), self.envelope_box.isChecked())

    def connect_channel(self, f):
        self.quantity_combo.currentIndexChanged.connect(f)
        self.normalize_box.clicked.connect(f)
        self.scale_line.editingFinished.connect(f)

    def connect_slice(self, f):
        for line in (self.h_line, self.k_line, self.l_line, self.d_line, self.tol_line, self.slice_size_line):
            line.editingFinished.connect(f)

    def get_slice(self):
        lines = (self.h_line, self.k_line, self.l_line, self.d_line, self.tol_line, self.slice_size_line)
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        hkl = [int(line.text()) for line in lines[:3]]
        return hkl, float(self.d_line.text()), float(self.tol_line.text()), float(self.slice_size_line.text())

    def get_scale(self):
        text = self.scale_line.text().strip()
        return float(text) if text and self.scale_line.hasAcceptableInput() and float(text) > 0 else None

    def _color_scale_changed(self, *args):
        on = self.color_scale_combo.currentText() == "Arcsinh"
        for w in (self.asinh_width_label, self.asinh_width_line, self.asinh_width_unit):
            w.setVisible(on)

    def get_color_scale(self):
        """``None`` for linear colors, else the arcsinh linear width as a fraction of the largest ``|C|``."""
        if self.color_scale_combo.currentText() != "Arcsinh" or not self.asinh_width_line.hasAcceptableInput():
            return None
        return float(self.asinh_width_line.text())

    def _color_norm(self, m):
        """Symmetric color normalization over ``[-m, m]``: linear or arcsinh."""
        from matplotlib.colors import AsinhNorm, Normalize

        fraction = self.get_color_scale()
        if fraction is None:
            return Normalize(-m, m)
        return AsinhNorm(linear_width=fraction * m, vmin=-m, vmax=m)

    def set_difference(self, difference):
        self.scale_label.setVisible(difference)
        self.scale_line.setVisible(difference)

    def set_occupancy(self, occupancy):
        """Normalization to correlation coefficients applies to occupancies only."""
        self.normalize_box.setVisible(occupancy)

    def connect_filter(self, f):
        self.pair_combo.currentIndexChanged.connect(f)
        self.color_scale_combo.currentIndexChanged.connect(f)
        self.asinh_width_line.editingFinished.connect(f)
        for line in (self.r_min_line, self.r_max_line, self.marker_spin):
            line.editingFinished.connect(f)

    def connect_save(self, f):
        self.hdf5_button.clicked.connect(f)

    def connect_csv(self, f):
        self.csv_button.clicked.connect(f)

    def set_quantities(self, quantities):
        self.quantity_combo.blockSignals(True)
        current = self.quantity_combo.currentData()
        self.quantity_combo.clear()
        for q in quantities:
            self.quantity_combo.addItem(NAMES.get(q, q), q)
        if current in quantities:
            self.quantity_combo.setCurrentIndex(quantities.index(current))
        self.quantity_combo.blockSignals(False)

    def get_channel(self):
        return self.quantity_combo.currentData(), self.normalize_box.isChecked()

    def set_compute_info(self, text):
        self.info.setText(text)

    def set_pairs(self, names):
        self.pair_combo.blockSignals(True)
        self.pair_combo.clear()
        self.pair_combo.addItems(["All pairs"] + names)
        self.pair_combo.blockSignals(False)

    def get_filter(self):
        lines = (self.r_min_line, self.r_max_line, self.marker_spin)
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        return self.pair_combo.currentText(), float(self.r_min_line.text()), float(self.r_max_line.text()), \
            float(self.marker_spin.text())

    # ------------------------------------------------------------------

    def draw_shells(self, shells, quantity, normalized):
        fig = self.shell_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if shells is not None:
            for label in sorted(set(shells["label"])):
                k = shells["label"] == label
                ax.errorbar(shells["distance"][k], shells["value"][k], yerr=shells["error"][k], fmt="o",
                            ms=4, capsize=2, label=label)
            ax.axhline(0, color="0.5", lw=0.8)
            if len(set(shells["label"])) <= 10:
                ax.legend(fontsize=8)
        ax.set_xlabel("r (Å)")
        minor_ticks(ax)
        unit = {"occupancy": "⟨δδ⟩", "displacement": "tr V (Å²)", "spin": "⟨S·S⟩",
                "bond": "size effect along the bond (Å)",
                "stacking": "g_Δ(E) (arb. units)"}.get(quantity, "")
        ax.set_ylabel("correlation coefficient" if normalized and quantity not in ("spin", "bond", "stacking") else unit)
        self.shell_plot.draw()

        n = 0 if shells is None else len(shells["value"])
        self.shell_table.setRowCount(n)
        for i in range(n):
            values = [shells["label"][i], f"{shells['distance'][i]:.4f}", f"{shells['value'][i]:.5g}",
                      f"{shells['error'][i]:.2g}", str(shells["n"][i])]
            for c, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.shell_table.setItem(i, c, item)

    def draw_slice(self, plane, label, size):
        """
        Pair vectors on a plane in lattice units along its two in-plane
        directions, sheared and stretched to the true metric like the
        reciprocal-space maps: [u1] to the right, [u2] up.
        """
        fig = self.slice_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if plane is None:
            self.slice_plot.draw()
            return
        s, t, v = plane["s"], plane["t"], plane["value"]
        skew, aspect = plane["skew"], plane["aspect"]
        T = Affine2D(np.array([[1.0, skew, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])) + ax.transData
        m = float(np.max(np.abs(v))) if len(v) else 1.0
        m = m or 1.0
        # a square window in lattice units, whole cells, at least one
        n = int(np.ceil(max(np.max(np.abs(np.r_[s, t])) if len(s) else 1.0, 1.0) + 0.25))
        for k in range(-n, n + 1):  # lattice lines
            ax.plot([k, k], [-n, n], color="0.88", lw=0.6, zorder=0, transform=T)
            ax.plot([-n, n], [k, k], color="0.88", lw=0.6, zorder=0, transform=T)
        sc = ax.scatter(s, t, c=v, s=size, cmap="bwr", norm=self._color_norm(m), edgecolors="0.3", linewidths=0.3,
                        zorder=2, transform=T)
        fraction = self.get_color_scale()
        colorbar(fig, sc, ax=ax, label=label if fraction is None else f"{label} (arcsinh, width {fraction:g}×max)")
        ax.plot([0], [0], "k+", ms=8, zorder=3, transform=T)
        u1, u2 = plane["directions"]
        name1, name2 = _direction_names(u1, u2, normal=plane["hkl"])
        for (x, y), u in (((1, 0), name1), ((0, 1), name2)):
            ax.annotate("", xy=(x, y), xytext=(0, 0), xycoords=T, textcoords=T,
                        arrowprops=dict(arrowstyle="->", color="0.2", lw=1.2), zorder=4)
            ax.text(x, y, " " + u, fontsize=9, color="0.2", transform=T, zorder=4,
                    ha="left" if x else "center", va="center" if x else "bottom")
        corners = np.array([[-n, -n], [-n, n], [n, -n], [n, n]], float)
        xs = corners[:, 0] + skew * corners[:, 1]
        ax.set_xlim(xs.min(), xs.max())
        ax.set_ylim(-n, n)
        ax.set_aspect(aspect)
        # sheared axes: matplotlib ticks would be right only along t = 0, so label the lattice lines instead
        ax.set_xticks([])
        ax.set_yticks([])
        for k in range(-n, n + 1):
            ax.text(k, -n, f"{k}\n", fontsize=8, color="0.4", transform=T, ha="center", va="top")
            ax.text(-n, k, f"{k}  ", fontsize=8, color="0.4", transform=T, ha="right", va="center")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel(f"{name1} (l.u.)")
        ax.set_ylabel(f"{name2} (l.u.)")
        d = plane["d"]
        ax.set_title(f"{_miller(plane['hkl'])}·[x,y,z] = {d:g}   ({len(v)} vectors)", fontsize=10)
        self.slice_plot.draw()

    def draw_cut(self, cut, label, value="value", fold=False, log=False, fit=None, curve=True, envelope=False):
        """
        A 1-D cut: correlations against the coordinate along [x,y,z] (lattice
        units below, Angstrom above); per site pair for a line cut.
        ``fit`` is the damped cosine of
        :meth:`~rmc_discord.gui.models.correlations.CorrelationsModel.correlation_length`,
        drawn as the fitted ``curve`` and/or its ``envelope`` (±).
        """
        fig = self.cut_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if cut is None:
            self.cut_info.setText("")
            self.cut_plot.draw()
            return
        L = cut["length"]
        x = cut["x"]
        y = cut[value] if cut["mode"] == "projection" else cut["value"]
        e = cut["mean_error"] if cut["mode"] == "projection" and value == "mean" else cut["error"]
        if cut["mode"] == "line" and len(x):
            series = [(name, cut["label"] == name) for name in dict.fromkeys(cut["label"])]
        else:
            series = [(None, np.ones(len(x), bool))]
        for k, (name, m) in enumerate(series):
            color = f"C{k % 10}"
            xs, ys, es = x[m], y[m], e[m]
            if fold:
                xs = np.abs(xs)
            if log:
                ys = np.abs(ys)
            negative = x[m] < 0
            for part, filled in ((~negative, True), (negative, False)) if fold else ((np.ones(len(xs), bool), True),):
                if not part.any():
                    continue
                kw = dict(fmt="o", ms=4, capsize=2, color=color, mfc=color if filled else "white")
                tag = name if filled or not (~negative).any() else None
                ax.errorbar(xs[part], ys[part], yerr=es[part], label=tag, **kw)
            if not fold and not log and len(xs) > 1:
                ax.plot(xs, ys, "-", color=color, lw=0.6, alpha=0.6)
            if log:
                sign = y[m] < 0
                if sign.any():  # negative correlations: crossed
                    ax.plot(xs[sign], ys[sign], "x", color="k", ms=4, zorder=4)
        if log:
            ax.set_yscale("log")
        else:
            ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(0, color="0.85", lw=0.8, zorder=0)
        if fit is not None and (curve or envelope):
            xi, q = fit["xi"], fit["q"]
            span = np.max(np.abs(x)) if len(x) else 1.0
            t = np.linspace(0, span, max(200, int(20 * q * span * L) + 1))  # l.u.
            damp = np.exp(-t * L / xi)
            text = f"ξ = {xi:.3g} ± {fit['esd']:.2g} Å"
            if fit["kind"] == "oscillating":
                text += f", q = {q:.3g} ± {fit['q_esd']:.2g} Å⁻¹ ({2 * np.pi / q:.3g} Å)"
            elif fit["kind"] == "alternating":
                text += ", alternating"
            sides = (1,) if fold else (1, -1)
            label_used = False
            if curve and not log:  # the oscillating fit has nodes: not drawn on a log scale
                c = damp * (fit["a"] * np.cos(q * t * L) + fit["b"] * np.sin(q * t * L))
                for side in sides:
                    ax.plot(side * t, c, "k-", lw=1, label=None if label_used else text)
                    label_used = True
            if envelope or (curve and log):
                env = fit["amplitude"] * damp
                for side in sides:
                    for sign in ((1,) if log else (1, -1)):
                        ax.plot(side * t, sign * env, "k--", lw=0.8, label=None if label_used else text)
                        label_used = True
        if 1 < len(series) <= 10 or fit is not None:
            ax.legend(fontsize=8)
        name = _direction_names(cut["uvw"])[0]
        ax.set_xlabel(("|s|" if fold else "s") + f" along {name} (l.u.)")
        top = ax.secondary_xaxis("top", functions=(lambda v: v * L, lambda v: v / L))
        top.set_xlabel("Å", fontsize=9)
        minor_ticks(ax)
        top.minorticks_on()
        if cut["mode"] == "projection":
            what = "layer sum per site" if value == "value" else "layer mean"
            ax.set_ylabel(("|" + label + "|" if log else label) + f" ({what})")
        else:
            ax.set_ylabel("|" + label + "|" if log else label)
        self.cut_plot.draw()
        n = len(x)
        if cut["mode"] == "line":
            text = (f"{n} pair vectors within {cut['radius']:g} Å of the line along {name} (length {L:.4g} Å), "
                    f"|s| ≤ {cut['s_max']:.3g} Å inside the refined range. Open markers: s < 0 (folded).")
        else:
            text = (f"{n} layers of {int(np.sum(cut['n'])):,} pair vectors in a cylinder of radius {cut['radius']:g} Å "
                    f"along {name} (length {L:.4g} Å), |s| ≤ {cut['s_max']:.3g} Å so each layer has its whole cross-section; "
                    f"sums are per origin site ({cut['n_origin']} sites).")
        self.cut_info.setText(text)

    def draw_map(self, r, value, size):
        self.clear_scene()
        if r is not None and len(r):
            m = np.max(np.abs(value)) or 1.0
            fraction = self.get_color_scale()
            if fraction is None:
                shown, clim, title = value, (-m, m), "correlation"
            else:  # colors on arcsinh(C / w) (pyvista has no arcsinh scale)
                w = fraction * m
                shown, top = np.arcsinh(value / w), float(np.arcsinh(m / w))
                clim, title = (-top, top), f"asinh(C / {w:.2g})"
            add_spheres(self.plotter, r, 0.5 * size * np.sqrt(np.abs(value) / m), values=shown, cmap="bwr",
                        clim=clim, scalar_bar_args=scalar_bar(title))
            self.plotter.add_mesh(pv.Sphere(radius=0.15 * size), color="black")
        self.reset_scene()
