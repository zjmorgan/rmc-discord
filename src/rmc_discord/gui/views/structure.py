"""Structure application view."""

import numpy as np
import pyvista as pv
from qtpy.QtCore import Qt
from qtpy.QtGui import QDoubleValidator
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from rmc_discord.gui.models.display import add_spheres
from rmc_discord.gui.views.base_view import BaseView, decorate_combo, row, set_icon

SITE_COLUMNS = ["Use", "Label", "Type", "Occupancy", "x", "y", "z", "Uiso (Å²)", "Mult."]
MODEL_COLUMNS = ["Channel", "Sites", "Orbits", "Coefficients", "Free"]
MAGNETIC_COLUMNS = ["Use", "Label", "Ion", "State", "μeff", "g"]



def _item(text, editable=False, align=Qt.AlignCenter):
    item = QTableWidgetItem(text)
    item.setTextAlignment(align)
    flags = item.flags()
    item.setFlags(flags | Qt.ItemIsEditable if editable else flags & ~Qt.ItemIsEditable)
    return item


def _table(columns):
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.Stretch)
    header.setMinimumSectionSize(60)
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    return table


class StructureView(BaseView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.recip_box.setChecked(False)

        self.tab_widget = QTabWidget(self)
        self._init_structure_tab()
        self._init_model_tab()
        self.add_tools(self.tab_widget)

    # ------------------------------------------------------------------

    def _init_structure_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        file_layout = QHBoxLayout()
        self.load_cif_button = QPushButton("Load CIF", self)
        set_icon(self.load_cif_button, "folder-open")
        self.cif_line = QLineEdit()
        self.cif_line.setReadOnly(True)
        file_layout.addWidget(self.load_cif_button)
        file_layout.addWidget(self.cif_line, stretch=1)
        layout.addLayout(file_layout)

        lattice_box = QGroupBox("Lattice (edit to use the data lattice)")
        grid = QGridLayout(lattice_box)
        validator = QDoubleValidator(0.0, 1000.0, 6, notation=QDoubleValidator.StandardNotation)
        self.cell_lines = []
        for i, (name, unit) in enumerate(zip(["a", "b", "c", "α", "β", "γ"], ["Å"] * 3 + ["°"] * 3)):
            line = QLineEdit()
            line.setValidator(validator)
            self.cell_lines.append(line)
            grid.addWidget(QLabel(f"{name}:"), i // 3, 3 * (i % 3))
            grid.addWidget(line, i // 3, 3 * (i % 3) + 1)
            grid.addWidget(QLabel(unit), i // 3, 3 * (i % 3) + 2)
        self.space_group_line = QLineEdit()
        self.space_group_line.setReadOnly(True)
        grid.addWidget(QLabel("Space group:"), 2, 0, 1, 2)
        grid.addWidget(self.space_group_line, 2, 2, 1, 7)
        layout.addWidget(lattice_box)

        sites_box = QGroupBox("Asymmetric unit (check the disordered sites; occupancies are editable)")
        sites_layout = QVBoxLayout(sites_box)
        self.site_table = _table(SITE_COLUMNS)
        sites_layout.addWidget(self.site_table)
        layout.addWidget(sites_box, stretch=1)

        display_layout = QHBoxLayout()
        self.display_combo = QComboBox(self)
        self.display_combo.addItems(["Unit Cell", "Model Sites"])
        self.scale_spin = QDoubleSpinBox(self)
        self.scale_spin.setRange(0.1, 3.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(1.0)
        self.inactive_box = QCheckBox("Show Other Sites", self)
        self.inactive_box.setChecked(True)
        display_layout.addWidget(QLabel("Display:"))
        display_layout.addWidget(self.display_combo)
        display_layout.addWidget(QLabel("Atom Scale:"))
        display_layout.addWidget(self.scale_spin)
        display_layout.addWidget(self.inactive_box)
        self.bond_box = QCheckBox("Bonds", self)
        self.bond_box.setToolTip("Draw bonds, including those across the cell boundary (the neighbors outside "
                                 "the cell are added, as in VESTA)")
        self.bond_spin = QDoubleSpinBox(self)
        self.bond_spin.setRange(0.0, 6.0)
        self.bond_spin.setSingleStep(0.1)
        self.bond_spin.setDecimals(2)
        self.bond_spin.setSpecialValueText("Auto")
        self.bond_spin.setSuffix(" \u00c5")
        self.bond_spin.setToolTip("Maximum bond length; Auto bonds pairs closer than 1.15 times the sum of "
                                  "covalent radii")
        display_layout.addWidget(self.bond_box)
        display_layout.addWidget(QLabel("Max Bond:"))
        display_layout.addWidget(self.bond_spin)
        display_layout.addStretch(1)
        layout.addLayout(display_layout)

        self.tab_widget.addTab(tab, "Average Structure")

    def _init_model_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.radiation_combo = QComboBox(self)
        self.radiation_combo.addItem("Neutron", "neutron")
        self.radiation_combo.addItem("X-ray", "xray")
        self.radiation_combo.setToolTip(
            "Neutron scattering lengths, or X-ray form factors r_e f(Q) (International Tables C 6.1.1) of the\n"
            "CIF type symbols with their charges (e.g. Cr3+, Cl-; the neutral atom when an ion is not\n"
            "tabulated). X-rays have no magnetic channel.")
        self.radiation_note = QLabel("")
        layout.addLayout(row(QLabel("Radiation:"), self.radiation_combo, self.radiation_note, stretch=True))

        channel_box = QGroupBox("Correlations refined on the checked sites")
        rows = QVBoxLayout(channel_box)
        self.occupancy_box = QCheckBox("Occupancy", self)
        self.occupancy_box.setChecked(True)
        self.size_effect_box = QCheckBox("Size Effect", self)
        self.displacement_box = QCheckBox("Displacement", self)
        self.self_term_box = QCheckBox("Fixed TDS", self)
        self.self_term_box.setToolTip(
            "Add the single-site (Einstein) thermal diffuse scattering of the active atoms from the CIF ADPs\n"
            "as a fixed term, c (1 - exp(-2W)). It also sets the absolute scale. Correlated motion moves much\n"
            "of the thermal diffuse scattering toward the Bragg peaks, so with the Bragg regions masked the\n"
            "fixed term overestimates it and drags the scale (and every correlation) with it: leave it off\n"
            "unless the occupancy channel is off or the data are close to complete.")
        self.self_term_box.setEnabled(False)
        self.displacement_box.toggled.connect(self.self_term_box.setEnabled)
        rows.addLayout(row(self.occupancy_box, self.size_effect_box, self.displacement_box, self.self_term_box))
        self.restrict_combo = QComboBox(self)
        self.restrict_combo.addItems(["Any direction", "Along axis [x, y, z]", "In plane (h, k, l)"])
        self.restrict_combo.setToolTip("Restrict size-effect and displacement directions (e.g. along a chain or "
                                       "within a layer); symmetry-equivalent pairs use the equivalent direction.")
        self.direction_line = QLineEdit()
        self.direction_line.setPlaceholderText("e.g. 0 0 1")
        self.direction_line.setMaximumWidth(110)
        self.direction_line.setEnabled(False)
        self.restrict_combo.currentIndexChanged.connect(lambda i: self.direction_line.setEnabled(i > 0))
        rows.addLayout(row(QLabel("Displacements:"), self.restrict_combo, self.direction_line))
        self.size_range_spin = _optional_spin(self, "Pair range")
        self.size_range_spin.setToolTip("Pair range of the size-effect and displacement channels, when shorter than\n"
                                        "the occupancy range (occupancy correlations can reach further than the\n"
                                        "displacements they drive).")
        self.neighbours_line = QLineEdit()
        self.neighbours_line.setPlaceholderText("e.g. S1 S2 S3")
        self.neighbours_line.setToolTip(
            "Fully occupied sites displaced by the occupancy of the checked sites: one symmetry-allowed\n"
            "size-effect vector per pair orbit of a checked and a neighbour site (no mode of the neighbours\n"
            "is assumed).")
        self.neighbour_range_spin = _optional_spin(self, "Pair range")
        self.neighbours_line.setMaximumWidth(130)
        rows.addLayout(row(QLabel("Size-effect range:"), self.size_range_spin, stretch=True))
        rows.addLayout(row(QLabel("Neighbour sites:"), self.neighbours_line, QLabel("to"), self.neighbour_range_spin,
                           stretch=True))
        layout.addWidget(channel_box)

        magnetic_box = QGroupBox("Magnetic correlations")
        rows = QVBoxLayout(magnetic_box)
        self.magnetic_combo = QComboBox(self)
        self.magnetic_combo.addItems(["None", "Isotropic", "Tensor"])
        self.difference_box = QCheckBox("Difference data (self term cancels)", self)
        self.free_self_box = QCheckBox("Free self term", self)
        self.free_self_box.setToolTip(
            "With difference data, refine the magnetic self term instead of cancelling it: the single-ion\n"
            "anisotropy (crystal-field populations) can change between the two temperatures.")
        self.free_self_box.setEnabled(False)
        self.difference_box.toggled.connect(self.free_self_box.setEnabled)
        rows.addLayout(row(QLabel("Model:"), self.magnetic_combo, self.difference_box, self.free_self_box))
        # plain widgets in a grid, not cell widgets of a QTableWidget: editing a spin box
        # embedded in a table cell crashed Qt on Wayland when focus moved on (Tab)
        self.magnetic_grid_widget = QWidget()
        self.magnetic_grid = QGridLayout(self.magnetic_grid_widget)
        self.magnetic_grid.setContentsMargins(4, 4, 4, 4)
        for c, name in enumerate(MAGNETIC_COLUMNS):
            header = QLabel(f"<b>{name}</b>")
            self.magnetic_grid.addWidget(header, 0, c)
        self.magnetic_grid.setColumnStretch(len(MAGNETIC_COLUMNS), 1)
        self.magnetic_grid.setRowStretch(1, 1)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.magnetic_grid_widget)
        scroll.setToolTip("Sites with tabulated magnetic form factors. The state sets the effective moment "
                          "(spin only for d ions, Hund's rules for f ions); edit it to override.")
        rows.addWidget(scroll, stretch=1)
        self._magnetic_rows = []
        self._states = {}
        self.magnetic_note = QLabel("Load a CIF to list the possible magnetic sites.")
        rows.addWidget(self.magnetic_note)
        layout.addWidget(magnetic_box, stretch=1)
        self.magnetic_box = magnetic_box
        self.radiation_combo.currentIndexChanged.connect(self._radiation_changed)

        range_box = QGroupBox("Pairs")
        self.r_max_spin, self.r_b_spin, self.r_c_spin = (_range_spin(self) for _ in range(3))
        self.per_axis_box = QCheckBox("Per axis", self)
        self.per_axis_box.setToolTip("Separate pair reaches along a, b and c (an ellipsoid instead of a sphere),\n"
                                 "e.g. long along a chain axis and short across it.")
        self.axes_label = QLabel("a")
        self.axes_labels = (QLabel("b"), QLabel("c"))
        self.per_axis_box.toggled.connect(self._toggle_axes)
        self.cluster_spin = QDoubleSpinBox(self)
        self.cluster_spin.setRange(0.0, 10.0)
        self.cluster_spin.setDecimals(2)
        self.cluster_spin.setValue(1.5)
        self.cluster_spin.setSuffix(" Å")
        self.build_button = QPushButton("Build Model", self)
        set_icon(self.build_button, "diagram-project")
        box_layout = QVBoxLayout(range_box)
        box_layout.addLayout(row(QLabel("Pair range:"), self.axes_label, self.r_max_spin, self.axes_labels[0],
                                  self.r_b_spin, self.axes_labels[1], self.r_c_spin, self.per_axis_box,
                                  QLabel("Cluster distance:"), self.cluster_spin, stretch=True, end=self.build_button))
        self._toggle_axes(False)
        self.cylinder_box = QCheckBox("Also pairs along [x y z]", self)
        self.cylinder_box.setToolTip("Add the pairs inside a cylinder about a lattice direction, beyond the pair\n"
                                     "range: long correlations along a chain or a stacking axis.")
        self.cylinder_axis_line = QLineEdit("0 0 1")
        self.cylinder_axis_line.setMaximumWidth(80)
        self.cylinder_radius_spin, self.cylinder_length_spin = _range_spin(self), _range_spin(self)
        self.cylinder_radius_spin.setValue(3.0)
        self.cylinder_length_spin.setRange(1.0, 1000.0)
        self.cylinder_length_spin.setValue(30.0)
        widgets = (self.cylinder_axis_line, self.cylinder_radius_spin, self.cylinder_length_spin)
        for w in widgets:
            w.setEnabled(False)
            self.cylinder_box.toggled.connect(w.setEnabled)
        self.cylinder_axis_line.setMaximumWidth(60)
        self.cylinder_radius_spin.setToolTip("Distance from the axis (Å).")
        self.cylinder_length_spin.setToolTip("Pairs up to this distance along the axis, either way (Å).")
        box_layout.addLayout(row(self.cylinder_box, self.cylinder_axis_line, QLabel("radius"),
                                 self.cylinder_radius_spin, QLabel("up to"), self.cylinder_length_spin,
                                 stretch=True))
        self.stacking_box = QCheckBox("Rigid-layer stacking:", self)
        self.stacking_box.setToolTip(
            "Stacking correlations of rigid layers along c: g_Δ(E) = P_Δ(E) − P∞_Δ(E), the probability that\n"
            "two layers Δ apart differ in lateral offset by E (thirds of a and b), minus its long-range value,\n"
            "one coefficient per symmetry orbit. The rods get a Gaussian in-plane profile of coherence length ξ,\n"
            "averaged over each bin. Combine with no site channels for a pure stacking model.")
        self.layers_spin = QSpinBox(self)
        self.layers_spin.setRange(1, 12)
        self.layers_spin.setValue(3)
        self.layers_spin.setToolTip("Layers per cell along c (3 for a rhombohedral stack in hexagonal axes).")
        self.layer_z_line = QLineEdit("0")
        self.layer_z_line.setMaximumWidth(60)
        self.layer_z_line.setToolTip("Fractional height of one layer (e.g. 1/3); atoms within half a layer spacing "
                                     "belong to it.")
        self.delta_spin = QSpinBox(self)
        self.delta_spin.setRange(1, 60)
        self.delta_spin.setValue(6)
        self.delta_spin.setToolTip("Largest layer separation Δ refined.")
        self.xi_spin = _range_spin(self)
        self.xi_spin.setRange(1.0, 1000.0)
        self.xi_spin.setValue(20.0)
        self.xi_spin.setToolTip("In-plane coherence length of the rods (Å).")
        widgets = (self.layers_spin, self.layer_z_line, self.delta_spin, self.xi_spin)
        for w in widgets:
            w.setEnabled(False)
            self.stacking_box.toggled.connect(w.setEnabled)
        box_layout.addLayout(row(self.stacking_box, self.layers_spin, QLabel("layers per cell at z ="),
                                 self.layer_z_line, QLabel("Δ up to"), self.delta_spin, QLabel("ξ"), self.xi_spin,
                                 stretch=True))
        layout.addWidget(range_box)

        model_box = QGroupBox("Coefficients of the model")
        model_layout = QVBoxLayout(model_box)
        self.model_table = _table(MODEL_COLUMNS)
        model_layout.addWidget(self.model_table)
        layout.addWidget(model_box, stretch=1)

        self.tab_widget.addTab(tab, "Pair Model")

    # magnetic sites

    def set_magnetic_sites(self, rows):
        """Rows ``dict(label, ions, ion)`` of the sites that can carry a moment."""
        grid = self.magnetic_grid
        for row_widgets in self._magnetic_rows:
            for w in row_widgets.values():
                if isinstance(w, QComboBox):
                    w.model().blockSignals(True)  # no decoration callbacks while it is destroyed
                grid.removeWidget(w)
                w.setParent(None)
                w.deleteLater()
        self._magnetic_rows, self._states = [], {}
        grid.setRowStretch(len(rows) + 1, 1)
        for i, entry in enumerate(rows):
            use = QCheckBox(self.magnetic_grid_widget)
            use.setChecked(True)
            label = QLabel(entry["label"], self.magnetic_grid_widget)
            ion = QComboBox(self.magnetic_grid_widget)
            ion.addItems(entry["ions"])
            ion.setCurrentText(entry["ion"])
            state = QComboBox(self.magnetic_grid_widget)
            moment = QDoubleSpinBox(self.magnetic_grid_widget)
            moment.setRange(0.0, 20.0)
            moment.setDecimals(2)
            moment.setSuffix(" μB")
            g = QDoubleSpinBox(self.magnetic_grid_widget)
            g.setRange(0.1, 3.0)
            g.setDecimals(3)
            widgets = dict(use=use, label=label, ion=ion, state=state, moment=moment, g=g)
            for c, w in enumerate(widgets.values()):
                grid.addWidget(w, i + 1, c)
            self._magnetic_rows.append(widgets)
            ion.currentTextChanged.connect(lambda _, i=i: self._fill_states(i))
            state.currentIndexChanged.connect(lambda _, i=i: self._apply_state(i))
            moment.valueChanged.connect(lambda _, i=i: self._custom_state(i))
            g.valueChanged.connect(lambda _, i=i: self._custom_state(i))
            self._fill_states(i)
            decorate_combo(ion)
            decorate_combo(state)
        self.magnetic_note.setVisible(not rows)
        if not rows:
            self.magnetic_note.setText("No site has a tabulated magnetic form factor.")

    def _widgets(self, i):
        w = self._magnetic_rows[i]
        return w["ion"], w["state"], w["moment"], w["g"]

    def _fill_states(self, i):
        from rmc_discord.crystal.moments import spin_states

        ion, state, _, _ = self._widgets(i)
        states = spin_states(ion.currentText())
        self._states[i] = states  # plain item texts in the combo: no Python objects as Qt item data
        state.blockSignals(True)
        state.clear()
        state.addItems([st.label for st in states] + ["custom"])
        state.blockSignals(False)
        state.setCurrentIndex(0)
        self._apply_state(i)

    def _apply_state(self, i):
        _, state, moment, g = self._widgets(i)
        k = state.currentIndex()
        states = self._states.get(i, [])
        if not 0 <= k < len(states):
            return
        st = states[k]
        for w, v in ((moment, st.moment), (g, st.g)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    def _custom_state(self, i):
        _, state, _, _ = self._widgets(i)
        state.blockSignals(True)
        state.setCurrentIndex(state.count() - 1)
        state.blockSignals(False)

    def set_magnetic_ion(self, label, ion, state=0, moment=None):
        """Choose the ion (and state index or explicit moment) of a magnetic site row."""
        for i, w in enumerate(self._magnetic_rows):
            if w["label"].text() == label:
                w["ion"].setCurrentText(ion)
                w["state"].setCurrentIndex(state)
                if moment is not None:
                    w["moment"].setValue(moment)
                return
        raise KeyError(label)

    def get_magnetic(self):
        """``({label: ion}, {ion: moment}, {ion: g})`` of the checked magnetic sites."""
        ions, moments, g = {}, {}, {}
        for w in self._magnetic_rows:
            if not w["use"].isChecked():
                continue
            ion = w["ion"].currentText()
            for table, value in ((moments, w["moment"].value()), (g, w["g"].value())):
                if ion in table and not np.isclose(table[ion], value):
                    raise ValueError(f"{ion} has two different moments or g factors; use one per ion")
                table[ion] = value
            ions[w["label"].text()] = ion
        return ions, moments, g

    # ------------------------------------------------------------------
    # connections

    def connect_load_cif(self, f):
        self.load_cif_button.clicked.connect(f)

    def connect_build(self, f):
        self.build_button.clicked.connect(f)

    def connect_display(self, f):
        self.display_combo.currentIndexChanged.connect(f)
        self.scale_spin.valueChanged.connect(f)
        self.inactive_box.clicked.connect(f)
        self.bond_box.clicked.connect(f)
        self.bond_spin.valueChanged.connect(f)
        self.site_table.itemChanged.connect(f)

    def load_cif_file_dialog(self):
        return self.open_file_dialog("Load CIF", "CIF files (*.cif *.mcif)")

    # ------------------------------------------------------------------
    # values

    def set_cif_file(self, filename):
        self.cif_line.setText(filename)

    def set_cell(self, cell, space_group):
        for line, v in zip(self.cell_lines, cell):
            line.setText(f"{v:.6g}")
        self.space_group_line.setText(space_group)

    def get_cell(self):
        if all(line.hasAcceptableInput() for line in self.cell_lines):
            return tuple(float(line.text()) for line in self.cell_lines)

    def set_sites(self, rows, active=()):
        self.site_table.blockSignals(True)
        self.site_table.setRowCount(len(rows))
        for i, entry in enumerate(rows):
            use = _item("")
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            use.setCheckState(Qt.Checked if entry["label"] in active else Qt.Unchecked)
            self.site_table.setItem(i, 0, use)
            self.site_table.setItem(i, 1, _item(entry["label"]))
            self.site_table.setItem(i, 2, _item(entry["symbol"]))
            self.site_table.setItem(i, 3, _item(f"{entry['occupancy']:.4g}", editable=True))
            for c, key in enumerate("xyz"):
                self.site_table.setItem(i, 4 + c, _item(f"{entry[key]:.5f}"))
            self.site_table.setItem(i, 7, _item(f"{entry['U']:.4f}"))
            self.site_table.setItem(i, 8, _item(str(entry["multiplicity"])))
        self.site_table.blockSignals(False)

    def get_active_labels(self):
        return [self.site_table.item(i, 1).text() for i in range(self.site_table.rowCount())
                if self.site_table.item(i, 0).checkState() == Qt.Checked]

    def get_occupancies(self):
        occ = {}
        for i in range(self.site_table.rowCount()):
            try:
                occ[self.site_table.item(i, 1).text()] = float(self.site_table.item(i, 3).text())
            except ValueError:
                pass
        return occ

    def _radiation_changed(self, *args):
        xray = self.get_radiation() == "xray"
        if xray:
            self.magnetic_combo.setCurrentIndex(0)  # None
        self.magnetic_box.setEnabled(not xray)
        self.magnetic_box.setTitle("Magnetic correlations" + (" (not with X-rays)" if xray else ""))

    def get_radiation(self):
        """``"neutron"`` or ``"xray"``."""
        return self.radiation_combo.currentData()

    def set_radiation_note(self, text):
        """Form factors used, e.g. ``Cr1: Cr3+, Cl1: Cl1-``."""
        self.radiation_note.setText(text)

    def get_model_parameters(self):
        """Channels, magnetic model, pair range, cluster distance, (axis, plane), difference flag."""
        channels = dict(occupancy=self.occupancy_box.isChecked(), size_effect=self.size_effect_box.isChecked(),
                        displacement=self.displacement_box.isChecked(),
                        self_term=self.displacement_box.isChecked() and self.self_term_box.isChecked())
        magnetic = {"None": None, "Isotropic": "isotropic", "Tensor": "tensor"}[self.magnetic_combo.currentText()]
        mode = self.restrict_combo.currentIndex()
        axis = plane = None
        if mode:
            values = tuple(float(v) for v in self.direction_line.text().replace(",", " ").split())
            if len(values) != 3 or not any(values):
                raise ValueError("the displacement direction needs three components, not all zero")
            axis, plane = (values, None) if mode == 1 else (None, values)
        return (channels, magnetic, self.get_range(), self.cluster_spin.value(), (axis, plane),
                self.difference_box.isChecked())

    def get_model_options(self):
        """
        Further :class:`~rmc_discord.pairs.workflow.ModelSpec` fields:
        ``cylinder``, ``size_r_max``, ``neighbours``, ``neighbour_r_max`` and
        ``free_self`` (``ValueError`` for an unreadable axis).
        """
        options = {}
        if self.cylinder_box.isChecked():
            axis = tuple(float(v) for v in self.cylinder_axis_line.text().replace(",", " ").split())
            if len(axis) != 3 or not any(axis):
                raise ValueError("the cylinder axis needs three components, not all zero")
            options["cylinder"] = (axis, self.cylinder_radius_spin.value(), self.cylinder_length_spin.value())
        if self.size_range_spin.value() > 0:
            options["size_r_max"] = self.size_range_spin.value()
        neighbours = self.neighbours_line.text().replace(",", " ").split()
        if neighbours:
            options["neighbours"] = neighbours
            if self.neighbour_range_spin.value() > 0:
                options["neighbour_r_max"] = self.neighbour_range_spin.value()
        if self.difference_box.isChecked() and self.free_self_box.isChecked():
            options["free_self"] = True
        if self.stacking_box.isChecked():
            from fractions import Fraction

            try:
                z0 = float(Fraction(self.layer_z_line.text().strip()))
            except (ValueError, ZeroDivisionError):
                raise ValueError("the layer height is a fraction, e.g. 1/3") from None
            options["stacking"] = dict(n_layers=self.layers_spin.value(), z0=z0, delta_max=self.delta_spin.value(),
                                       xi=self.xi_spin.value())
        return options

    def _toggle_axes(self, on):
        for w in (self.axes_label, *self.axes_labels, self.r_b_spin, self.r_c_spin):
            w.setVisible(on)
        if on:
            self.r_b_spin.setValue(self.r_max_spin.value())
            self.r_c_spin.setValue(self.r_max_spin.value())

    def get_range(self):
        """Pair range (Å): one value, or ``(r_a, r_b, r_c)`` with "Per axis" checked."""
        if not self.per_axis_box.isChecked():
            return self.r_max_spin.value()
        return self.r_max_spin.value(), self.r_b_spin.value(), self.r_c_spin.value()

    def set_model_rows(self, rows):
        self.model_table.setRowCount(len(rows))
        for i, entry in enumerate(rows):
            values = [entry["channel"], entry["sites"], str(entry["orbits"]), str(entry["coefficients"]), str(entry["free"])]
            for c, v in enumerate(values):
                self.model_table.setItem(i, c, _item(v))

    def get_display(self):
        return self.display_combo.currentText(), self.scale_spin.value(), self.inactive_box.isChecked()

    def get_bonds(self):
        """Whether bonds are drawn, and the maximum length (0 for auto)."""
        return self.bond_box.isChecked(), self.bond_spin.value()

    def set_display(self, mode):
        self.display_combo.setCurrentText(mode)

    # ------------------------------------------------------------------
    # drawing

    def draw_atoms(self, style, edges, scale=1.0, show_inactive=True, bonds=None):
        self.clear_scene()
        r, rgb, radius, active = style["r"], style["rgb"], style["radius"] * scale, style["active"]
        labels = np.asarray(style.get("labels", [""] * len(r)), dtype=object)
        x = np.asarray(style.get("x", np.full((len(r), 3), np.nan)), float)
        bonds = np.zeros((0, 2), int) if bonds is None else np.asarray(bonds, int).reshape(-1, 2)
        if not show_inactive:
            keep = np.flatnonzero(active)
            new = np.full(len(r), -1)
            new[keep] = np.arange(len(keep))
            bonds = new[bonds]
            bonds = bonds[np.all(bonds >= 0, axis=1)]
            r, rgb, radius, labels, x = r[active], rgb[active], radius[active], labels[active], x[active]
        else:
            # Faded toward the background rather than translucent:
            # translucent point sprites render black.
            background = np.array(self.plotter.background_color.int_rgb, dtype=float)
            rgb = np.where(active[:, None], rgb, 0.3 * rgb + 0.7 * background).astype(np.uint8)
        self._atoms = dict(r=np.asarray(r, float), labels=labels, x=x)
        self._picked = []
        self.pick_message = ""
        self._enable_atom_picking()
        if len(r):
            add_spheres(self.plotter, r, radius, rgb=rgb)
        if len(bonds):
            self._draw_bonds(np.asarray(r, float), rgb, bonds, scale)
        lines = pv.line_segments_from_points(edges.reshape(-1, 3))
        self.plotter.add_mesh(lines, color="black", line_width=1, pickable=False)
        if len(r):
            self.plotter.add_text("Right-click two atoms for their distance", position="lower_left", font_size=9,
                                  color="gray", name="pick_text")
        self.reset_scene()

    def _draw_bonds(self, r, rgb, bonds, scale=1.0):
        """Half bonds from each atom to the bond midpoint, colored by that atom."""
        a, b = r[bonds[:, 0]], r[bonds[:, 1]]
        m = 0.5 * (a + b)
        points = np.concatenate([a, m, b])
        n = len(bonds)
        i = np.arange(n)
        cells = np.concatenate([np.stack([np.full(n, 2), i, n + i], 1), np.stack([np.full(n, 2), 2 * n + i, n + i], 1)])
        mesh = pv.PolyData(points, lines=cells.ravel())
        mesh.cell_data["rgb"] = np.concatenate([rgb[bonds[:, 0]], rgb[bonds[:, 1]]]).astype(np.uint8)
        self.plotter.add_mesh(mesh, scalars="rgb", rgb=True, line_width=max(2.0, 5.0 * scale),
                              render_lines_as_tubes=True, pickable=False, name="bonds")

    # ------------------------------------------------------------------
    # picking: pair and distance

    def _enable_atom_picking(self):
        if getattr(self, "_picking", False):
            return
        try:
            self.plotter.enable_point_picking(callback=self.pick_atom, left_clicking=False, show_message=False,
                                              show_point=False, tolerance=0.02)
            self._picking = True
        except Exception:  # noqa: BLE001  (no interactor, e.g. offscreen tests)
            self._picking = False

    def pick_atom(self, point):
        """Select the atom nearest a picked point; two selections give their pair and distance."""
        atoms = getattr(self, "_atoms", None)
        if atoms is None or point is None or not len(atoms["r"]):
            return None
        k = int(np.argmin(np.linalg.norm(atoms["r"] - np.asarray(point, float), axis=1)))
        if len(self._picked) == 2:
            self._picked = []
            self.plotter.remove_actor("pick_line")
            self.plotter.remove_actor("pick_1")
        self._picked.append(k)
        n = len(self._picked) - 1
        self.plotter.add_points(atoms["r"][k][None], color="yellow", point_size=14, render_points_as_spheres=True,
                                name=f"pick_{n}", pickable=False)

        def describe(i):
            return f"{atoms['labels'][i]} ({', '.join(f'{v:.3f}' for v in atoms['x'][i])})"

        if n == 0:
            message = f"{describe(k)}: right-click a second atom"
        else:
            i, j = self._picked
            d = float(np.linalg.norm(atoms["r"][j] - atoms["r"][i]))
            dx = atoms["x"][j] - atoms["x"][i]
            message = (f"{describe(i)} - {describe(j)}: {d:.3f} Å, "
                       f"Δx = [{', '.join(f'{v:.3f}' for v in dx)}]")
            self.plotter.add_mesh(pv.Line(atoms["r"][i], atoms["r"][j]), color="yellow", line_width=3,
                                  name="pick_line", pickable=False)
        self.pick_message = message
        dark = np.mean(self.plotter.background_color.float_rgb) < 0.5
        self.plotter.add_text(message, position="lower_left", font_size=10, color="white" if dark else "black",
                              name="pick_text")
        self.plotter.render()
        return message


def _optional_spin(parent, special):
    """A pair range in Angstrom where zero shows ``special`` (the default it falls back to)."""
    spin = QDoubleSpinBox(parent)
    spin.setRange(0.0, 200.0)
    spin.setDecimals(2)
    spin.setValue(0.0)
    spin.setSuffix(" Å")
    spin.setSpecialValueText(special)
    return spin


def _range_spin(parent):
    spin = QDoubleSpinBox(parent)
    spin.setRange(1.0, 200.0)
    spin.setDecimals(2)
    spin.setValue(10.0)
    spin.setSuffix(" Å")
    return spin
