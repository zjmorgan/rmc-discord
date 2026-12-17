"""Refinement application view."""

import numpy as np
from matplotlib.colors import Normalize
from qtpy.QtCore import Qt
from qtpy.QtGui import QDoubleValidator, QIntValidator
from qtpy.QtWidgets import (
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

from rmc_discord.gui.models.refinement import Settings
from rmc_discord.gui.views.base_view import BaseView, row, set_icon, short
from rmc_discord.gui.views.plots import CMAPS, LIMITS, PlotWidget, color_limits, colorbar, metric_mesh, minor_ticks, norm
from rmc_discord.pairs.workflow import range_label

BACKGROUNDS = {"Radial (|Q| hat functions)": "radial", "Polynomial in |Q|²": "polynomial", "None": None}
LIKELIHOODS = {"Gaussian (σ of the data)": "gaussian", "Poisson (counts × exposure)": "poisson"}
FIXED = {"None": None, "Percentile of |Q| shells": "percentile"}
SMOOTH_AXES = {"x, y, z": None, "z only": (0.0, 0.0, 1.0)}
RECORD_COLUMNS = ["Fit", "Channels", "Statistics", "r max (Å)", "Rank", "χ² train", "χ² held-out", "Scale",
                  "Time (s)"]




def _float(text="", low=-1e12, high=1e12, decimals=8):
    line = QLineEdit(text)
    line.setValidator(QDoubleValidator(low, high, decimals, notation=QDoubleValidator.ScientificNotation))
    return line


class RefinementView(BaseView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.recip_box.setChecked(False)
        self.tab_widget = QTabWidget(self)
        self._init_fit_tab()
        self._init_compare()
        self.add_tools(self.tab_widget)

    # ------------------------------------------------------------------

    def _init_fit_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        box = QGroupBox("Setup")
        rows = QVBoxLayout(box)
        self.background_combo = QComboBox(self)
        self.background_combo.addItems(list(BACKGROUNDS))
        self.background_combo.setToolTip("Smooth background refined with the correlations.")
        self.knot_line = short(_float("0.5", 1e-3, 100))
        self.knot_line.setToolTip("Knot spacing of the radial hat functions (Å⁻¹).")
        self.knot_label = QLabel("knots every")
        self.knot_unit = QLabel("Å⁻¹")
        self.degree_line = short(QLineEdit("1"), 40)
        self.degree_line.setValidator(QIntValidator(0, 10))
        self.degree_line.setToolTip("Degree of the polynomial in |Q|².")
        self.degree_label = QLabel("degree")
        rows.addLayout(row(QLabel("Refined background:"), self.background_combo, self.knot_label, self.knot_line,
                            self.knot_unit, self.degree_label, self.degree_line))
        self.background_combo.currentIndexChanged.connect(self._background_fields)
        self.fixed_combo = QComboBox(self)
        self.fixed_combo.addItems(list(FIXED))
        self.fixed_combo.setToolTip("Fixed background added to the model (not subtracted from the data): a low "
                                    "percentile of each |Q| shell of the volume, bins merged 2 × 2 × 2 first so "
                                    "that counting noise does not pull it down. The correlations then describe "
                                    "the intensity above it.")
        self.percentile_line = short(_float("15", 0, 100), 50)
        self.percentile_line.setToolTip("Percentile of each shell.")
        self.percentile_label = QLabel("percentile")
        self.shell_line = short(_float("0.05", 1e-3, 10), 50)
        self.shell_line.setToolTip("Shell width (Å⁻¹).")
        self.shell_label = QLabel("shells")
        self.shell_unit = QLabel("Å⁻¹")
        rows.addLayout(row(QLabel("Fixed background:"), self.fixed_combo, self.percentile_label,
                           self.percentile_line, self.shell_label, self.shell_line, self.shell_unit))
        self.fixed_combo.currentIndexChanged.connect(self._fixed_fields)
        self.likelihood_combo = QComboBox(self)
        self.likelihood_combo.addItems(list(LIKELIHOODS))
        self.likelihood_combo.setToolTip("Gaussian: weighted least squares with the data's errors. Poisson: "
                                         "maximum likelihood for the counts N ~ Poisson(E·(model + background)) "
                                         "with exposure E, by iterative reweighting (a few passes). Weights from "
                                         "the observed counts bias a Gaussian fit low by about one count per "
                                         "observation; the Poisson fit is unbiased at any count level. Needs "
                                         "counts and exposure (see the Data tab after sampling).")
        self.smooth_line = short(_float("0", 0, 1e6), 60)
        self.smooth_line.setToolTip(
            "Smoothness weight λ under the masked Bragg regions: pseudo-observations ∇²(model) = 0 at the\n"
            "independent masked bins (the model passes smoothly beneath the holes instead of growing peaks\n"
            "there), relative to the median data error over the Bragg radius squared; 0 for none. Gaussian\n"
            "likelihood only.")
        self.smooth_combo = QComboBox(self)
        self.smooth_combo.addItems(list(SMOOTH_AXES))
        self.smooth_combo.setToolTip("Second derivatives along every Cartesian axis, or along z only (normal to a*\n"
                                     "and b*, i.e. along c* of a hexagonal or orthogonal cell): rods that are sharp\n"
                                     "in-plane and smooth along l.")
        rows.addLayout(row(QLabel("Likelihood:"), self.likelihood_combo, QLabel("   Smoothness λ:"), self.smooth_line,
                           QLabel("along"), self.smooth_combo))
        self.units_line = QLineEdit(self)
        self.units_line.setMinimumWidth(420)
        self.units_line.setPlaceholderText("off, or e.g. lines: Tb2 Sn1; cages: Sn2")
        self.units_line.setToolTip(
            "Participation scan: candidate units separated by semicolons, each a list of site labels with an\n"
            "optional name, e.g. 'lines: Tb2 Sn1; cages: Sn2'. Every combination of units is refined from the\n"
            "same normal equations (no further pass over the data): the pairs with an end on a unit that is\n"
            "switched off have zero correlation. The combination with the lowest held-out χ² is kept; the\n"
            "others are listed below. Blank: no scan. Gaussian likelihood only.")
        rows.addLayout(row(QLabel("Participation units:"), self.units_line))
        self.ridge_line = short(_float("0", 0, 1))
        self.ridge_line.setToolTip("Tikhonov damping relative to the mean diagonal of the normal matrix "
                                   "(e.g. 1e-6 for nearly collinear orbits); 0 for none.")
        self.fit_button = QPushButton("Refine Correlations", self)
        set_icon(self.fit_button, "play")
        self.scale_line = short(QLineEdit(""))
        self.scale_line.setPlaceholderText("refined")
        self.scale_line.setValidator(QDoubleValidator(1e-30, 1e30, 12, notation=QDoubleValidator.ScientificNotation))
        self.scale_line.setToolTip("Scale factor of the model. Blank: refined, set by the fixed terms (self "
                                   "term, exclusive pairs). If it refines negative or undetermined (the "
                                   "background absorbs those terms), every coefficient's sign or size is "
                                   "unreliable: enter a known positive scale to hold it.")
        rows.addLayout(row(QLabel("Relative ridge:"), self.ridge_line, QLabel("Scale:"), self.scale_line,
                           end=self.fit_button))
        self.fit_info = QLabel("")
        self.fit_info.setWordWrap(True)
        rows.addWidget(self.fit_info)
        layout.addWidget(box)
        self._background_fields()
        self._fixed_fields()

        box = QGroupBox("Fits")
        inner = QVBoxLayout(box)
        splitter = QSplitter(Qt.Vertical)
        self.progress_plot = PlotWidget(self)
        splitter.addWidget(self.progress_plot)
        self.record_table = QTableWidget(0, len(RECORD_COLUMNS))
        self.record_table.setHorizontalHeaderLabels(RECORD_COLUMNS)
        self.record_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.record_table.verticalHeader().setVisible(False)
        splitter.addWidget(self.record_table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        inner.addWidget(splitter)
        layout.addWidget(box, stretch=1)
        self.tab_widget.addTab(tab, "Fit")

    def _background_fields(self, *args):
        kind = BACKGROUNDS.get(self.background_combo.currentText())
        for w in (self.knot_label, self.knot_line, self.knot_unit):
            w.setVisible(kind == "radial")
        for w in (self.degree_label, self.degree_line):
            w.setVisible(kind == "polynomial")

    def _fixed_fields(self, *args):
        on = FIXED.get(self.fixed_combo.currentText()) == "percentile"
        for w in (self.percentile_label, self.percentile_line, self.shell_label, self.shell_line, self.shell_unit):
            w.setVisible(on)

    def _init_compare(self):
        """Observed and calculated intensity on a slice of the data volume (replaces the 3-D view)."""
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        self.compare_normal_combo = QComboBox(self)
        self.compare_normal_combo.addItems(["Axis 1/2", "Axis 1/3", "Axis 2/3"])
        self.compare_normal_combo.setToolTip("Plane of the slice (projection axes of the data volume).")
        self.compare_value_line = short(_float("0", -1e6, 1e6), 70)
        self.compare_value_line.setToolTip("Position of the slice along the remaining axis (r.l.u.).")
        self.compare_thickness_line = short(_float("0.01", 1e-6, 100), 70)
        self.compare_thickness_line.setToolTip("Slab thickness (r.l.u.); points within half of it are shown.")
        self.compare_scale_combo = QComboBox(self)
        self.compare_scale_combo.addItems(["Linear", "Log"])
        self.compare_clim_combo = QComboBox(self)
        self.compare_clim_combo.addItems(LIMITS)
        self.compare_clim_combo.setCurrentIndex(2)
        self.compare_cmap_combo = QComboBox(self)
        self.compare_cmap_combo.addItems(list(CMAPS))
        for w in (QLabel("Slice:"), self.compare_normal_combo, QLabel("at"), self.compare_value_line,
                  QLabel("thickness"), self.compare_thickness_line, self.compare_scale_combo,
                  self.compare_clim_combo, self.compare_cmap_combo):
            controls.addWidget(w)
        controls.addStretch(1)
        layout.addLayout(controls)
        self.compare_plot = PlotWidget(self)
        layout.addWidget(self.compare_plot, stretch=1)
        self.replace_scene(widget)

    def get_compare(self):
        lines = (self.compare_value_line, self.compare_thickness_line)
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        normal = {"Axis 1/2": 2, "Axis 1/3": 1, "Axis 2/3": 0}[self.compare_normal_combo.currentText()]
        return normal, float(self.compare_value_line.text()), float(self.compare_thickness_line.text())

    def connect_compare(self, f):
        for combo in (self.compare_normal_combo, self.compare_scale_combo, self.compare_clim_combo,
                      self.compare_cmap_combo):
            combo.currentIndexChanged.connect(f)
        for line in (self.compare_value_line, self.compare_thickness_line):
            line.editingFinished.connect(f)

    def draw_comparison(self, out, title=""):
        fig = self.compare_plot.fig
        fig.clear()
        if out is None:
            ax = fig.add_subplot(111)
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No measured bins in this slice" if title else "Refine the correlations",
                    ha="center", va="center", transform=ax.transAxes)
            self.compare_plot.draw()
            return
        scale = self.compare_scale_combo.currentText()
        limits = self.compare_clim_combo.currentText()
        cmap = CMAPS[self.compare_cmap_combo.currentText()]
        ea, eb = out["edges"]
        names = [out["names"][a] for a in out["axes"]]
        shared = norm(np.concatenate([out["obs"].ravel(), out["calc"].ravel()]), limits, scale)
        lo, hi = color_limits(out["residual"], limits)
        m = max(abs(lo), abs(hi), 1e-12)
        panels = [("observed", out["obs"], cmap, shared), ("calculated", out["calc"], cmap, shared),
                  ("(obs − calc) / σ", out["residual"], "bwr", Normalize(-m, m))]
        for k, (name, image, cm, nm) in enumerate(panels):
            ax = fig.add_subplot(1, 3, k + 1)
            mesh, _ = metric_mesh(ax, image, ea, eb, *out["transform"], cmap=cm, norm=nm, rasterized=True)
            colorbar(fig, mesh, ax=ax, shrink=0.7, location="bottom")
            ax.set_title(name, fontsize=10)
            ax.set_xlabel(f"{names[0]} (r.l.u.)")
            if k == 0:
                ax.set_ylabel(f"{names[1]} (r.l.u.)")
        fig.suptitle(title, fontsize=10)
        self.compare_plot.draw()

    # ------------------------------------------------------------------
    # connections and values

    def connect_fit(self, f):
        self.fit_button.clicked.connect(f)

    def set_running(self, running):
        self.fit_button.setEnabled(not running)

    def set_settings(self, st):
        name = next(k for k, v in BACKGROUNDS.items() if v == st.background)
        self.background_combo.setCurrentText(name)
        self.knot_line.setText(f"{st.knot_spacing:g}")
        self.degree_line.setText(str(st.degree))
        self.ridge_line.setText(f"{st.ridge:g}")
        self.scale_line.setText("" if st.scale is None else f"{st.scale:g}")
        self.likelihood_combo.setCurrentText(next(k for k, v in LIKELIHOODS.items() if v == st.likelihood))
        self.fixed_combo.setCurrentText("None" if st.percentile is None else "Percentile of |Q| shells")
        if st.percentile is not None:
            self.percentile_line.setText(f"{st.percentile:g}")
        self.shell_line.setText(f"{st.shell_width:g}")
        self.smooth_line.setText(f"{st.smooth:g}")
        self.smooth_combo.setCurrentText(next(k for k, v in SMOOTH_AXES.items() if v == st.smooth_axes))
        self.units_line.setText("; ".join(f"{name}: {' '.join(labels)}" for name, labels in (st.units or {}).items()))

    def get_units(self):
        """Candidate units ``{name: [labels]}`` of the participation scan, None for none, False if malformed."""
        text = self.units_line.text().strip()
        if not text:
            return None
        units = {}
        for part in text.split(";"):
            if not part.strip():
                continue
            name, _, labels = part.rpartition(":")
            labels = labels.replace(",", " ").split()
            if not labels:
                return False
            name = name.strip() or "+".join(labels)
            if name in units:
                return False
            units[name] = labels
        return units or None

    def get_settings(self):
        lines = (self.knot_line, self.degree_line, self.ridge_line, self.smooth_line)
        if not all(line.hasAcceptableInput() for line in lines):
            return None
        percentile = FIXED[self.fixed_combo.currentText()] == "percentile"
        if percentile and not (self.percentile_line.hasAcceptableInput() and self.shell_line.hasAcceptableInput()):
            return None
        text = self.scale_line.text().strip()
        if text and not self.scale_line.hasAcceptableInput():
            return None
        units = self.get_units()
        if units is False:
            return None
        return Settings(background=BACKGROUNDS[self.background_combo.currentText()],
                        knot_spacing=float(self.knot_line.text()), degree=int(self.degree_line.text()),
                        ridge=float(self.ridge_line.text()), scale=float(text) if text else None,
                        likelihood=LIKELIHOODS[self.likelihood_combo.currentText()],
                        percentile=float(self.percentile_line.text()) if percentile else None,
                        shell_width=float(self.shell_line.text()), smooth=float(self.smooth_line.text()),
                        smooth_axes=SMOOTH_AXES[self.smooth_combo.currentText()], units=units)

    def set_fit_info(self, text):
        self.fit_info.setText(text)

    def draw_records(self, records):
        fig = self.progress_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if records:
            x = np.arange(1, len(records) + 1)
            ax.plot(x, [r["chi2_test"] for r in records], "o-", color="#1a73e8", label="held-out")
            ax.plot(x, [r["chi2_train"] for r in records], "s--", ms=4, color="0.4", label="train")
            best = int(np.nanargmin([r["chi2_test"] for r in records])) if any(
                np.isfinite(r["chi2_test"]) for r in records) else 0
            ax.plot(x[best], records[best]["chi2_test"], "*", ms=14, color="#ea4335", label="best")
            ax.axhline(1.0, color="0.6", ls="--", lw=1)
            from matplotlib.ticker import MaxNLocator

            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            minor_ticks(ax, x=False)  # fits are integers
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel("fit")
        if records:
            ax.set_xticks(x)
            ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
        ax.set_ylabel("reduced χ²")
        self.progress_plot.draw()

        self.record_table.setRowCount(len(records))
        for i, r in enumerate(records):
            values = [str(i + 1), r["channels"], r.get("statistics", "Gaussian"), range_label(r["r_max"])[:-2],
                      str(r["free"]),
                      f"{r['chi2_train']:.4g}", f"{r['chi2_test']:.4g}", f"{r['scale']:.4g}", f"{r['seconds']:.1f}"]
            for c, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.record_table.setItem(i, c, item)
        self.record_table.scrollToBottom()
