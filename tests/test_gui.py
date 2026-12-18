"""Offscreen smoke tests of the graphical interface."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("pyvistaqt")
pytest.importorskip("qdarkstyle")
pytest.importorskip("qtawesome")

from conftest import LEGACY_DATA  # noqa: E402


@pytest.fixture(scope="module")
def window():
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rmc_discord.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.close()
    app.processEvents()


def test_parse_mapping():
    from rmc_discord.gui.models.structure import format_mapping, parse_mapping

    assert parse_mapping("C1: O7, O9; C2: O8", many=True) == {"C1": ["O7", "O9"], "C2": ["O8"]}
    assert parse_mapping("Fe3+: 5.92; Mn3+: 4.9", number=True) == {"Fe3+": 5.92, "Mn3+": 4.9}
    assert parse_mapping("") == {}
    assert format_mapping({"C1": ["O7", "O9"]}) == "C1: O7, O9"
    with pytest.raises(ValueError):
        parse_mapping("C1 O7")


def test_save_dialog_extension():
    from rmc_discord.gui.views.base_view import with_extension

    assert with_extension("/d/corr_20x20x50", "HDF5 files (*.h5)") == "/d/corr_20x20x50.h5"
    assert with_extension("/d/fit_0.1", "HDF5 files (*.h5 *.hdf5)") == "/d/fit_0.1.h5"
    assert with_extension("/d/x.hdf5", "HDF5 files (*.h5 *.hdf5)") == "/d/x.hdf5"
    assert with_extension("", "HDF5 files (*.h5)") == ""


def test_base_widgets_not_shadowed(window):
    # a tab that reuses a base-view widget name silently breaks the shared toolbar (compass, notation, screenshot)
    for view in window.views:
        assert view.axes_box.text() == "Show Axes"
        assert view.recip_box.text() == "Toggle Reciprocal Lattice"
        assert view.proj_box.text() == "Enable Parallel Projection"
        assert view.view_combo.itemText(0) == "[h,k,l]"
        assert view.save_button.text() == "Save Screenshot"


def test_structure_workflow(window):
    from qtpy.QtCore import Qt

    w = window
    sv = w.structure_view
    assert not w.workflow.item(2).flags() & Qt.ItemIsEnabled
    w.structure.load_cif(str(LEGACY_DATA / "Ba3Co2O6(CO3)0.6.cif"))
    assert w.session.crystal is not None and w.session.structure is not None
    assert sv.axes_show() and sv.plotter.renderer.axes_widget is not None  # the lattice compass is shown
    a, c = w.session.crystal.cell[0], w.session.crystal.cell[2]
    assert np.isclose(float(sv.volume_line.text().split()[0]), np.sqrt(3) / 2 * a**2 * c, rtol=1e-5)  # hexagonal
    assert sv.symbol_line.text() == w.session.crystal.space_group.getHMSymbol()
    assert sv.number_line.text() == str(w.session.crystal.space_group.getNumber())
    labels = [sv.site_table.item(i, 1).text() for i in range(sv.site_table.rowCount())]
    assert {"C1", "C2", "O7", "O8"} <= set(labels)
    assert w.workflow.item(1).flags() & Qt.ItemIsEnabled
    assert set(sv.get_active_labels()) >= {"C1", "C2"}  # partial sites are checked by default

    for i, label in enumerate(labels):
        sv.site_table.item(i, 0).setCheckState(Qt.Checked if label in ("C1", "C2") else Qt.Unchecked)
        if label == "C1":
            sv.site_table.item(i, 3).setText("0.9")
    sv.cell_lines[2].setText("9.6")
    assert sv.get_active_labels() == ["C1", "C2"]
    occupancies = sv.get_occupancies()
    assert occupancies["C1"] == 0.9
    sv.r_max_spin.setValue(6.0)
    channels, magnetic, r_max, cluster, axis, difference = sv.get_model_parameters()
    assert channels == dict(occupancy=True, size_effect=False, displacement=False, self_term=False) and magnetic is None
    # the fixed Einstein TDS term goes with the displacement channel only, and is off by default
    assert not sv.self_term_box.isEnabled() and not sv.self_term_box.isChecked()
    sv.self_term_box.setChecked(True)
    assert sv.get_model_parameters()[0]["self_term"] is False  # no displacement channel
    sv.displacement_box.setChecked(True)
    assert sv.self_term_box.isEnabled() and sv.get_model_parameters()[0]["self_term"] is True
    sv.displacement_box.setChecked(False)
    sv.self_term_box.setChecked(False)

    result = w.structure.model.build_model(sv.get_cell(), occupancies, sv.get_active_labels(), channels, magnetic,
                                           {}, {}, r_max, cluster, axis, difference)
    w.structure.build_complete(result)
    model = w.session.model
    assert model is not None and [b.name for b in model.blocks] == ["occupancy"]
    assert np.isclose(w.session.crystal.cell[2], 9.6)
    assert np.allclose(w.session.structure.A, w.session.crystal.A)
    assert sv.model_table.rowCount() == 1 and sv.model_table.item(0, 0).text() == "occupancy"
    assert w.workflow.item(0).toolTip() == "Done"
    assert sv.model_lines[1].text() == "occupancy"
    assert sv.model_lines[6].text() == "none (sites independent)"  # C1 and C2 only: no oxygens to group

    sv.set_display("Model Sites")
    w.structure.redraw()

    # right-click picking: two atoms give their pair and distance
    sv.set_display(sv.display_combo.itemText(0))
    w.structure.redraw()
    atoms = sv._atoms
    i = int(np.flatnonzero(atoms["labels"] == "C1")[0])
    j = int(np.argmin(np.where(atoms["labels"] == "O7", np.linalg.norm(atoms["r"] - atoms["r"][i], axis=1), np.inf)))
    assert "right-click" in sv.pick_atom(atoms["r"][i] + 0.01)
    message = sv.pick_atom(atoms["r"][j])
    assert message.startswith("C1 (") and " - O7 (" in message
    assert f"{np.linalg.norm(atoms['r'][j] - atoms['r'][i]):.3f} Å" in message

    # bonds extend across the cell boundary: the outside partners are added
    n_cell = len(sv._atoms["r"])
    sv.bond_box.setChecked(True)
    w.structure.redraw()
    assert len(sv._atoms["r"]) > n_cell and "bonds" in sv.plotter.actors
    cell = w.structure.model.unit_cell_atoms()
    assert len(w.structure.model.bonds(cell, complete=False)[1]) < len(w.structure.model.bonds(cell)[1])
    style, pairs = w.structure.model.bonds(w.structure.model.unit_cell_atoms(), max_length=1.5)
    names = {tuple(sorted((style["labels"][a], style["labels"][b]))) for a, b in pairs}
    assert names == {("C1", "O7"), ("C2", "O8")}  # carbonate C-O only below 1.5 A
    d = np.linalg.norm(style["r"][pairs[:, 0]] - style["r"][pairs[:, 1]], axis=1)
    assert np.all((d > 1.2) & (d < 1.45))
    sv.bond_box.setChecked(False)
    w.structure.redraw()
    assert "bonds" not in sv.plotter.actors and len(sv._atoms["r"]) == n_cell

    # per-axis pair range: long along c only
    spherical = result
    assert sv.r_c_spin.isHidden()
    sv.per_axis_box.setChecked(True)
    assert not sv.r_c_spin.isHidden() and sv.r_c_spin.value() == 6.0
    assert w.session.model.spec.radiation == "neutron" and sv.radiation_note.text() == ""
    # X-rays: form factors, and no magnetic channel
    sv.magnetic_combo.setCurrentIndex(1)
    sv.radiation_combo.setCurrentIndex(1)
    assert sv.get_radiation() == "xray" and sv.magnetic_combo.currentIndex() == 0
    assert not sv.magnetic_box.isEnabled()
    result = w.structure.model.build_model(sv.get_cell(), occupancies, sv.get_active_labels(), channels, None,
                                           {}, {}, r_max, cluster, axis, False, None, "xray")
    w.structure.build_complete(result)
    assert w.session.model.spec.radiation == "xray" and sv.radiation_note.text().startswith("f(Q): ")
    with pytest.raises(ValueError, match="X-rays"):
        w.structure.model.build_model(sv.get_cell(), occupancies, sv.get_active_labels(), channels, "isotropic",
                                      {}, {}, r_max, cluster, axis, False, None, "xray")
    sv.radiation_combo.setCurrentIndex(0)
    assert sv.magnetic_box.isEnabled()
    sv.r_c_spin.setValue(15.0)
    assert sv.get_range() == (6.0, 6.0, 15.0)
    result = w.structure.model.build_model(sv.get_cell(), occupancies, sv.get_active_labels(), channels, magnetic,
                                           {}, {}, sv.get_range(), cluster, axis, difference)
    w.structure.build_complete(result)
    assert w.session.model.spec.r_max == (6.0, 6.0, 15.0)
    assert sv.model_lines[2].text() == "6 × 6 × 15 Å"
    assert w.session.model.blocks[0].orbits.n_orbits > model.blocks[0].orbits.n_orbits
    sv.per_axis_box.setChecked(False)
    assert sv.get_range() == 6.0
    w.structure.build_complete(spherical)  # later tests fit the 6 A model


def test_magnetic_rows_from_charged_type_symbols():
    """CIF type symbols with charges (Ho3+) are magnetic; ions the CIF names without a moment (Ti4+) are not."""
    from types import SimpleNamespace

    from rmc_discord.crystal.structure import Crystal
    from rmc_discord.gui.models.structure import StructureModel

    cif = """data_x
_cell_length_a 10.1
_cell_length_b 10.1
_cell_length_c 10.1
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F d -3 m :2'
_space_group_IT_number 227
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ho1 Ho3+ 0.5 0.5 0.5 1 0.003
Ti1 Ti4+ 0 0 0 1 0.003
O1 O2- 0.3302 0.125 0.125 1 0.005
"""
    import tempfile
    from pathlib import Path
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ho.cif"
        path.write_text(cif)
        crystal = Crystal.from_cif(str(path))
    model = StructureModel.__new__(StructureModel)
    model.session = SimpleNamespace(crystal=crystal)
    rows = model.magnetic_rows()
    assert [(r["label"], r["ion"]) for r in rows] == [("Ho1", "Ho3+")]


def test_magnetic_positions_group_mixed_sites():
    from rmc_discord.crystal.structure import Crystal
    from rmc_discord.gui.models.structure import StructureModel

    crystal = Crystal.from_cif(str(LEGACY_DATA / "Tb2Ir3Ga9.cif"))
    label = crystal.asymmetric[0].label
    labels, mixtures, by_ion = StructureModel.magnetic_positions(crystal, {label: "Fe3+"}, {"Fe3+": 5.0})
    assert labels == [label] and by_ion == {"Fe3+": 5.0}
    assert mixtures[label][0] == (crystal.asymmetric[0].occupancy, "Fe3+")
    with pytest.raises(ValueError):
        StructureModel.magnetic_positions(crystal, {"nope": "Fe3+"}, {"Fe3+": 5.0})



def test_magnetic_site_table(window):
    """Ions offered per site, spin-state moments, custom overrides, and the mappings handed to the model."""
    from types import SimpleNamespace

    from rmc_discord.crystal.structure import Crystal
    from rmc_discord.gui.models.structure import StructureModel
    from rmc_discord.gui.views.structure import StructureView

    crystal = Crystal.from_cif(str(LEGACY_DATA / "Tb2Ir3Ga9.cif"))
    rows = StructureModel(SimpleNamespace(crystal=crystal)).magnetic_rows()
    by_label = {r["label"]: r for r in rows}
    tb = next(r for r in rows if r["label"].startswith("Tb"))
    assert tb["ion"] == "Tb3+" and "Ga" not in "".join(by_label)
    view = StructureView()
    view.set_magnetic_sites([tb])
    ions, moments, g = view.get_magnetic()
    assert ions == {tb["label"]: "Tb3+"} and np.isclose(moments["Tb3+"], 9.72, atol=0.01) and np.isclose(g["Tb3+"], 1.5)
    view.set_magnetic_ion(tb["label"], "Tb3+", moment=9.0)  # a measured moment overrides the free-ion value
    _, state, _, _ = view._widgets(0)
    assert state.currentText() == "custom" and view.get_magnetic()[1]["Tb3+"] == 9.0
    view.restrict_combo.setCurrentIndex(2)
    view.direction_line.setText("0 0 1")
    assert view.get_model_parameters()[4] == (None, (0.0, 0.0, 1.0))
    view.plotter.close()  # an unclosed VTK interactor segfaults at interpreter exit
    view.close()


def test_data_slice_metric(window):
    """Slices of a hexagonal [h,h,0]/[-k,k,0] projection have aspect 1/sqrt(3)."""
    from rmc_discord.data.volume import Volume

    w = window
    model = w.data.model
    n = 21
    edges = [np.linspace(-2, 2, n + 1), np.linspace(-2, 2, n + 1), np.linspace(-1, 1, n + 1)]
    W = np.array([[1, -1, 0], [1, 1, 0], [0, 0, 1]], dtype=float)
    signal = np.random.default_rng(0).random((n, n, n))
    v = Volume(signal=signal, variance=signal, edges=edges, W=W)
    model.set_loaded(dict(data=v, norm=None, subtract=None, display=v, files={}))
    assert model.axis_names() == ["[h,h,0]", "[-k,k,0]", "[0,0,l]"]
    assert model.axis_names_of(np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])) == ["[h,0,0]", "[0,0,l]", "[0,k,0]"]
    image, ea, eb, axes, (skew, aspect) = model.slice(2, 0.0, 0.1)
    assert axes == (0, 1) and image.shape == (n, n)
    assert np.isclose(skew, 0, atol=1e-12)
    assert np.isclose(aspect, 1 / np.sqrt(3))
    w.data.update_slice()

    planes = model.planes([0.0, 0.0, 0.5])
    assert [p.shape for p, _ in planes] == [(n + 1, n + 1, 3)] * 3
    assert np.allclose(planes[2][1], signal[:, :, np.argmin(np.abs(v.centers[2] - 0.5))])
    q = model.axis_vectors()
    assert np.allclose(planes[2][0][..., :] @ np.linalg.inv(q).T @ [0, 0, 1], v.centers[2][15])
    w.data_view.draw_planes(planes)

    # a cut along (h,h,0), the first projection axis: the bins of that line, one per step
    cut = model.cut((0, 0, 0), (1, 1, 0), 0.01)
    assert len(cut["t"]) == n and np.all(cut["n"] == 1)
    assert np.allclose(cut["t"], v.centers[0]) and np.allclose(cut["mean"], signal[:, n // 2, n // 2])
    assert np.isclose(cut["length"], np.linalg.norm(2 * np.pi * model.crystal.B @ [1, 1, 0]))
    assert np.allclose(cut["error"], np.sqrt(signal[:, n // 2, n // 2]))  # one bin: its own sigma
    wide = model.cut((0, 0, 0), (1, 1, 0), 0.5, step=0.5, t_range=(-1, 1))
    assert len(wide["t"]) == 4 and wide["n"].sum() > 4 * 3 and wide["chi2"] is not None
    assert model.cut((0, 0, 5), (1, 1, 0), 0.01) is None  # outside the volume
    from rmc_discord.gui.views.data import _cut_label

    assert _cut_label((0, 0, 0), (1, 1, 0)) == "(h,h,0)" and _cut_label((1, 1, 0), (0, 0, 1)) == "(1,1,l)"
    assert _cut_label((0, 0, 2), (1, -1, 0)) == "(h,-h,2)"
    dv = w.data_view
    dv.cut_direction_lines[1].setText("1")
    dv.cut_radius_line.setText("0.3")
    w.data.update_cut()
    assert dv.cut_plot.fig.axes and dv.cut_plot.fig.axes[0].get_xlabel() == "(h,h,0) (r.l.u.)"
    assert "χ²/N" in dv.cut_info.text()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        model.write_cut(wide, Path(d) / "cut.csv")
        assert (Path(d) / "cut.csv").read_text().startswith("# cut (0,0,0) + t [1,1,0]")


def synthetic_volume(model, rng):
    """A volume whose intensity is a known pair model plus a flat background."""
    from rmc_discord.data.volume import Volume
    from rmc_discord.pairs.constraints import stack_parameterizations

    n = 31
    edges = [np.linspace(-1.55, 1.55, n + 1), np.linspace(-1.55, 1.55, n + 1), np.linspace(-1.0, 1.0, 9)]
    centers = [0.5 * (e[1:] + e[:-1]) for e in edges]
    h = np.stack(np.meshgrid(*centers, indexing="ij"), -1).reshape(-1, 3)
    par = stack_parameterizations(*[b.parameterization for b in model.blocks])
    c = par.c0 + par.N @ (0.02 * rng.normal(size=par.n_free))
    widths = np.array([e[1] - e[0] for e in edges])
    y = model.design(h, widths, np.eye(3)) @ c
    y = y + 0.2 * np.abs(y).mean()
    sigma = 1e-3 * (np.abs(y) + np.abs(y).mean())
    signal = (y + sigma * rng.normal(size=len(y))).reshape(n, n, 8)
    return Volume(signal=signal, variance=(sigma**2).reshape(n, n, 8), edges=edges, W=np.eye(3)), c


def test_refinement_workflow(window):
    from qtpy.QtCore import Qt

    from rmc_discord.pairs.selection import laue_operators

    w = window
    model = w.session.model
    assert model is not None, "runs after test_structure_workflow"
    volume, c = synthetic_volume(model, np.random.default_rng(0))
    dm = w.data.model
    dm.set_loaded(dict(data=volume, norm=None, subtract=None, display=volume, files={}))
    dv = w.data_view
    dv.merge_combo.setCurrentIndex(0)
    dv.held_line.setText("0.2")
    dv.f_sys_line.setText("0")  # the default 3% floor would swamp the 0.1% synthetic noise
    from rmc_discord.gui.models.data import parse_planes

    assert parse_planes("l = 0 ± 0.15; [1,1,0] = 2 ± 0.1") == (((0.0, 0.0, 1.0), 0.0, 0.15), ((1.0, 1.0, 0.0), 2.0, 0.1))
    assert parse_planes("") == ()
    with pytest.raises(ValueError):
        parse_planes("l = 0")
    dv.planes_line.setText("l = 0.125 ± 0.01")  # the test volume's l centers are +/-0.125, +/-0.375, ...
    params = dv.get_sampling()
    assert params[5] == "mean" and params[6] == 0.2 and params[7] == (((0.0, 0.0, 1.0), 0.125, 0.01),)
    excluded, summary_planes = dm.sample(*params)
    # the plane and its mirror image l = -0.125 (a Laue image) are both excluded
    assert summary_planes["planes"] > 0 and np.all(np.abs(np.abs(excluded.h[:, 2]) - 0.125) > 0.01)
    dv.planes_line.setText("")
    params = dv.get_sampling()

    # symmetry operators and twin domains
    n_laue = len(laue_operators(w.session.structure))
    assert dv.symmetry_table.rowCount() == n_laue and all(dv.get_symmetry_checks())
    assert dv.symmetry_table.item(0, 1).text() == "x, y, z" and dv.symmetry_table.item(0, 2).text() == "h, k, l"
    assert dv.twin_condition_label.text() == "One domain: f1 = 1."
    dv.add_twin_button.click()  # a second domain, -x, -y, z, with half the main domain's fraction
    assert dv.get_twin_rows() == [("x, y, z", "0.5"), ("-x, -y, z", "0.5")]
    assert not dv.twin_table.item(0, 3).flags() & Qt.ItemIsEditable  # f1 = 1 - f2
    assert "f1 = 1 - f2 = 0.5" in dv.twin_condition_label.text()
    assert dv.twin_table.item(1, 2).text() == "-h, -k, l"  # the reciprocal form is shown
    rows, checks = w.data._symmetry_rows, dv.get_symmetry_checks()
    assert all(r["valid"] for r in rows) and all(checks)  # equal fractions: the twin law merges too
    dv.twin_table.item(1, 3).setText("1.5")  # the fractions must sum to 1
    assert "sum to 1" in dv.twin_condition_label.text() and dv.get_twin_rows()[0][1] == "?"
    dv.twin_table.item(1, 3).setText("0.3")  # unequal: only the structure's operators are symmetries
    assert dv.get_twin_rows()[0][1] == "0.7"
    rows, checks = w.data._symmetry_rows, dv.get_symmetry_checks()
    assert checks == [r["source"] == "structure" for r in rows]
    assert "operators merge bins" in dv.group_label.text()
    dv.no_symmetry_button.click()
    assert dv.get_symmetry_checks() == [True] + [False] * (len(rows) - 1)
    assert dv.group_label.text().startswith("1 operators")
    symmetry, twins = w.data.symmetry_and_twins()
    assert len(symmetry) == 1 and np.allclose([f for _, f in twins], [0.7, 0.3])
    dv.twin_table.item(1, 0).setText("-k, -h, l")  # h, k, l notation: the direct form is shown
    assert dv.twin_table.item(1, 1).text() == "-y, -x, z"
    dv.twin_table.item(1, 0).setText("nonsense")
    assert dv.twin_table.item(1, 1).text() == "?"
    with pytest.raises(ValueError, match="Domain 2"):
        w.data.symmetry_and_twins()
    dv.twin_table.setCurrentCell(1, 0)
    dv.remove_twin_button.click()
    assert len(dv.get_twin_rows()) == 1 and all(dv.get_symmetry_checks())
    symmetry, twins = w.data.symmetry_and_twins()
    assert len(symmetry) == n_laue and len(twins) == 1

    obs, summary = dm.sample(*params, symmetry, twins)
    assert dm.lattice_mismatch() == "", dm.lattice_mismatch()  # the CIF cell matches the data lattice
    lattice, cell = dm.display.lattice, w.session.structure.cell
    try:
        dm.display.lattice = cell
        assert dm.lattice_mismatch() == ""
        dm.display.lattice = (cell[0], cell[1], cell[2] / 1.17, *cell[3:])
        assert "by up to 17.0%" in dm.lattice_mismatch()
    finally:
        dm.display.lattice = lattice
    assert summary["symmetry"] == n_laue and summary["domains"] == 1
    w.data.sample_complete((obs, summary))
    assert w.session.sample is obs and len(obs) < summary["bins"]  # equivalent bins merged
    assert dv.get_view()[0] == "observations"  # the 3-D view switches to what was sampled
    assert dv.get_background_scale() == 1.0
    dv.background_scale_line.setText("0.8")
    assert dv.get_background_scale() == 0.8
    dv.background_scale_line.setText("1.0")
    layers = dm.cloud(masks=True, color="held out", max_points=100)
    assert len(layers[0]["points"]) == min(100, len(obs)) and set(np.unique(layers[0]["scalars"])) <= {0.0, 1.0}
    dv.show_combo.setCurrentIndex(0)  # back to the planes
    assert w.workflow.item(2).flags() & Qt.ItemIsEnabled

    rv = w.refinement_view
    rv.background_combo.setCurrentIndex(2)  # none: the synthetic background is a constant...
    rv.background_combo.setCurrentIndex(1)  # ...which the polynomial basis contains
    rv.degree_line.setText("0")
    st = rv.get_settings()
    assert st.background == "polynomial" and st.degree == 0 and st.ridge == 0
    rm = w.refinement.model
    out = rm.fit(st)
    w.refinement.fit_complete(out)
    fit = w.session.fit
    assert fit is not None and rv.record_table.rowCount() == 1
    assert np.allclose(fit.refinement.c, c, atol=1e-4 + 5 * fit.refinement.esd.max())
    assert 0.5 < fit.chi2_test < 2.0
    assert "occupancy" in w.session.correlations
    assert w.workflow.item(2).toolTip() == "Done"
    # Stop Process ends a running fit at its next check (here: as soon as it reports progress)
    stopped = rm.fit(st, progress=lambda message, percent: rv.stop_process_button.click())
    assert stopped is None and not rm.running
    w.refinement.fit_complete(stopped)
    assert rv.record_table.rowCount() == 1 and w.session.fit is fit
    assert rm.fit(st) is not None  # the next fit starts afresh
    rv.compare_value_line.setText("0.125")
    rv.compare_thickness_line.setText("0.25")
    res = rm.compare_slice(2, 0.125, 0.25)
    assert res is not None and res["obs"].shape == res["calc"].shape
    assert np.nanmax(np.abs(res["residual"])) < 6
    # the Bragg peaks of every twin domain of the sample are excluded from the comparison too
    info = w.session.sample.info
    grid = np.random.default_rng(0).uniform(-3, 3, (5000, 3))
    plain = rm.selected(grid)
    saved = info.get("twins")
    try:
        info["twins"] = ((np.eye(3).tolist(), 0.5), (np.diag([2.0, 1, 1]).tolist(), 0.5))  # peaks G R^-1 at half-integer h
        twinned = rm.selected(grid)
    finally:
        info["twins"] = saved
    assert np.all(plain >= twinned) and twinned.sum() < plain.sum()


def test_correlations_and_recalculation(window, tmp_path_factory):
    w = window
    assert w.session.fit is not None, "runs after the refinement test"
    cv, cm = w.correlations_view, w.correlations.model
    assert cv.tab_widget.tabText(cv.tab_widget.currentIndex()) == "Slice"
    assert cm.available() == ["occupancy"] and cv.quantity_combo.count() == 1
    w.correlations.show_channel()
    assert cm.shown.normalized
    raw = w.session.correlations["occupancy"]
    assert not raw.normalized
    pairs = cm.pair_names()
    assert pairs and cv.pair_combo.count() == len(pairs) + 1
    shells = cm.shells("All pairs", 0, 10)
    assert shells is not None and np.all(shells["distance"] > 0) and cv.shell_table.rowCount() > 0
    sub = cm.filtered(pairs[0], 0, 10)
    assert all("-".join(sorted(l.split("-"))) == pairs[0] for l in sub.labels)

    plane = cm.plane("All pairs", [1, 0, 0], 0.0, 0.01, 10)  # contains the c channels
    A, B = w.session.structure.A, w.session.structure.B
    full = cm.filtered("All pairs", 0, 10)
    on = np.abs(full.r @ B @ [1, 0, 0]) <= 0.01
    assert 0 < len(plane["value"]) <= on.sum()
    assert np.allclose(np.hypot(plane["x"], plane["y"]).max(), full.distance[on].max())
    assert np.all(plane["directions"] @ [1, 0, 0] == 0)
    cv.l_line.setText("1")
    w.correlations.update_slice()
    assert cv.slice_plot.fig.axes
    cv.color_scale_combo.setCurrentText("Arcsinh")  # weak correlations exaggerated, in the slice and the 3-D map
    assert not cv.asinh_width_line.isHidden() and cv.get_color_scale() == 0.05
    w.correlations.update_display()
    from matplotlib.colors import AsinhNorm

    assert isinstance(cv.slice_plot.fig.axes[0].collections[0].norm, AsinhNorm)
    cv.color_scale_combo.setCurrentText("Linear")
    assert cv.get_color_scale() is None and cv.asinh_width_line.isHidden()

    # 1-D cuts along [001]: a line through the origin and the projection onto layers
    line = cm.cut("All pairs", [0, 0, 1], [0, 0, 0], 0.1, 10, "line")
    c_len = np.linalg.norm(A @ [0, 0, 1])
    assert len(line["s"]) and np.all(line["rho"] <= 0.1) and np.all(np.abs(line["s"]) <= line["s_max"] + 1e-9)
    assert np.isclose(line["length"], c_len) and np.allclose(line["x"] * c_len, line["s"])
    wide = cm.cut("All pairs", [0, 0, 1], [0, 0, 0], 1.0, 10, "projection", group=0.05)
    assert np.all(np.diff(wide["s"]) > 0.05) and wide["n"].sum() >= len(line["s"])
    assert np.allclose(wide["mean"] * wide["n"], wide["value"] * wide["n_origin"])
    full = cm.filtered("All pairs", 0, 10)  # the layer sum by brute force
    r = full.r
    s = r @ (A @ [0, 0, 1]) / c_len
    on = (np.linalg.norm(r - np.outer(s, A @ [0, 0, 1] / c_len), axis=1) <= 1.0) & (np.abs(s) <= wide["s_max"])
    k = np.argmin(np.abs(wide["s"] - s[on][0]))
    layer = on & (np.abs(s - wide["s"][k]) < 0.05)
    assert np.isclose(wide["value"][k], full.value[layer].sum() / wide["n_origin"])
    t = np.arange(1, 9.0)
    decay = cm.correlation_length(t, np.exp(-t / 2.5), [1e-3] * 8)
    assert decay["xi"] == pytest.approx(2.5) and decay["kind"] == "monotonic"
    s = np.arange(-12, 13.0)  # oscillating about zero, and alternating: all points count, signs included
    wave = cm.correlation_length(s, 0.8 * np.exp(-np.abs(s) / 4) * np.cos(1.1 * np.abs(s) + 0.4), [1e-3] * 25)
    assert wave["kind"] == "oscillating" and wave["xi"] == pytest.approx(4, rel=1e-4)
    assert wave["q"] == pytest.approx(1.1, rel=1e-4) and wave["amplitude"] == pytest.approx(0.8, rel=1e-4)
    stagger = cm.correlation_length(s, 0.5 * np.exp(-np.abs(s) / 3) * (-1.0) ** s, [1e-3] * 25)
    assert stagger["kind"] == "alternating" and stagger["xi"] == pytest.approx(3) and stagger["b"] == 0
    cv.cut_mode_combo.setCurrentIndex(1)  # projection keeps its own radius
    assert cv.cut_radius_line.text() == "10" and not cv.cut_group_line.isHidden()
    cv.cut_radius_line.setText("1")
    cv.fold_box.setChecked(True)
    cv.log_box.setChecked(True)
    cv.fit_box.setChecked(True)
    w.correlations.update_cut()
    assert cv.cut_plot.fig.axes and "layers" in cv.cut_info.text()
    cv.draw_cut(wide, "C", fit=wave)  # the fitted curve, both sides
    lines = [h for h in cv.cut_plot.fig.axes[0].lines if h.get_linestyle() in ("-", "--") and h.get_color() == "k"]
    assert len(lines) == 2 and "q = 1.1" in cv.cut_plot.fig.axes[0].get_legend().get_texts()[-1].get_text()
    cv.draw_cut(wide, "C", fit=wave, curve=False, envelope=True)  # + and - envelopes, both sides
    env = [h for h in cv.cut_plot.fig.axes[0].lines if h.get_linestyle() == "--"]
    assert len(env) == 4 and np.isclose(max(h.get_ydata().max() for h in env), wave["amplitude"])
    assert np.isclose(min(h.get_ydata().min() for h in env), -wave["amplitude"])
    cv.cut_mode_combo.setCurrentIndex(0)
    assert cv.cut_radius_line.text() == "0.1"
    w.correlations.update_cut()
    assert cv.cut_plot.fig.axes and "pair vectors" in cv.cut_info.text()
    assert cv.cut_plot.fig.axes[0].get_xlabel() == "|s| along [0,0,z] (l.u.)"  # folded
    from rmc_discord.gui.views.correlations import _direction_names

    assert _direction_names([1, 0, 0], [1, 1, 0], normal=[0, 0, 1]) == ["[x,0,0]", "[y,y,0]"]
    assert _direction_names([0, 1, 0], [0, 0, 1], normal=[1, 0, 0]) == ["[0,y,0]", "[0,0,z]"]
    assert _direction_names([-1, 1, 0]) == ["[-x,x,0]"]
    assert cv.slice_plot.fig.axes[0].get_title().startswith("(0,0,1)·[x,y,z] = 0")
    out = tmp_path_factory.mktemp("cut") / "cut.csv"
    cm.write_cut(wide, out)
    assert out.read_text().startswith("# projection cut along [0,0,1]")

    rv = w.recalculation_view
    keys = [rv.quantity_combo.itemData(i) for i in range(rv.quantity_combo.count())]
    assert keys == ["model", "background", "occupancy"]
    rm = w.recalculation.model
    assert float(rv.bragg_line.text()) == w.session.sample.info["bragg_radius"]  # as sampled on the Data tab
    res = rm.recalculate("model", 2, 0.125, 0, 100, 0.12)
    # the plane has little structure compared with the noise, so r is modest; chi2 is the test
    assert res["data"].shape == (31, 31) and res["chi2"] < 1.5 and res["r"] > 0.5
    part = rm.recalculate("occupancy", 2, 0.125, 0, 100, 0.12)
    assert np.all(np.isfinite(part["model"]) == np.isfinite(res["model"]))
    w.recalculation.recalculate_complete(res)
    assert w.workflow.item(4).toolTip() == "Done"
    # another channel of the same fit: picking it in "Show" recalculates (in the worker)
    calls = []
    w.recalculation.recalculate = lambda: calls.append(rv.get_parameters()[0])
    rv.quantity_combo.setCurrentIndex(keys.index("occupancy"))
    assert calls == ["occupancy"]
    del w.recalculation.recalculate
    # a new fit clears the earlier picture instead of leaving it as if current
    w.session.correlations_changed.emit()
    assert rm.result is None and "recalculate" in rv.info.text().lower()


def test_camera_rotations():
    from rmc_discord.gui.models.base_model import BaseModel

    m = BaseModel.__new__(BaseModel)
    pos, fp, up = np.array([0.0, -10.0, 0.0]), np.zeros(3), np.array([0.0, 0.0, 1.0])

    p, f, u = m.rotate_camera_roll(pos, fp, up, 90)
    assert np.allclose(p, pos) and np.allclose(f, fp)
    assert np.allclose(u, [1, 0, 0])  # up turns to the camera's right: the scene turns counter-clockwise

    p, f, u = m.rotate_camera_elevation(pos, fp, up, 90)
    assert np.allclose(np.linalg.norm(p - f), 10)
    assert np.allclose((f - p) / 10, [0, 0, 1]) and np.allclose(u, [0, -1, 0])

    p, f, u = m.rotate_camera_azimuth(pos, fp, up, 90)
    assert np.allclose(u, up) and np.isclose(np.dot(p, up), 0) and np.allclose(np.linalg.norm(p), 10)

    roll, elev, az = m.calculate_camera_parameters([0, 1, 1], 5.0)
    assert roll == 5.0 and np.isclose(elev, 45) and np.isclose(az, 0)


def test_console_and_stop(window):
    from qtpy.QtWidgets import QApplication

    view = window.structure_view

    def task(progress=None):
        print("hello from a worker")
        return 1

    worker = view.worker(task)
    done = []
    worker.connect_result(done.append)
    view.start_worker_pool(worker)
    view.threadpool.waitForDone(10_000)
    QApplication.processEvents()
    assert done == [1]
    assert "hello from a worker" in view.console.toPlainText()

    view.cons_box.setChecked(False)
    assert view.console.isHidden()
    view.cons_box.setChecked(True)

    window.refinement_view.stop_process_button.click()  # nothing running: harmless


def test_theme_and_view_controls(window):
    import pyvista as pv
    from rmc_discord.gui import theme

    s, d = window.structure_view, window.data_view
    s.theme_combo.setCurrentText("dark")
    assert theme.current == "dark" and d.theme_combo.currentText() == "dark"
    assert pv.global_theme.background.hex_rgb == "#000000"
    s.theme_combo.setCurrentText("default")
    assert theme.current == "default" and d.theme_combo.currentText() == "default"

    s.reset_view()
    s.rotate_step_line.setText("30")
    d0 = np.array(s.plotter.camera.direction)
    s.az_right_button.click()
    d1 = np.array(s.plotter.camera.direction)
    turn = np.degrees(np.arctan2(d1[0], d1[1]) - np.arctan2(d0[0], d0[1]))
    assert np.isclose(abs((turn + 180) % 360 - 180), 30, atol=1e-6) and np.isclose(d0[2], d1[2])
    assert s.camera_pos_line.text().count(",") == 2


def test_refit_after_rebuilding_model(window):
    """Changing the structure or model after a fit must leave Refinement ready for another fit."""
    from qtpy.QtCore import Qt

    w = window
    assert w.session.fit is not None, "runs after the refinement test"
    sv, rv = w.structure_view, w.refinement_view
    sv.r_max_spin.setValue(5.0)
    channels, magnetic, r_max, cluster, axis, difference = sv.get_model_parameters()
    result = w.structure.model.build_model(sv.get_cell(), sv.get_occupancies(), sv.get_active_labels(), channels,
                                           magnetic, {}, {}, r_max, cluster, axis, difference)
    w.structure.build_complete(result)
    assert w.workflow.item(2).flags() & Qt.ItemIsEnabled
    for _ in range(2):  # through the button and worker thread, twice
        assert rv.fit_button.isEnabled()
        rv.fit_button.click()
        _wait(rv)
        assert w.session.fit is not None and w.session.model.spec.r_max == 5.0
        assert rv.fit_button.isEnabled(), "fit button left disabled after a fit"


def _wait(view, timeout=60.0):
    import time

    from qtpy.QtWidgets import QApplication

    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if view.threadpool.activeThreadCount() == 0 and view.fit_button.isEnabled():
            break
        time.sleep(0.02)
    for _ in range(20):
        QApplication.processEvents()


def test_background_normalization(tmp_path):
    """data/norm - bkg/bkg_norm; raw background counts subtracted from normalized data are flagged."""
    from types import SimpleNamespace

    from rmc_discord.data import volume
    from rmc_discord.data.volume import Volume
    from rmc_discord.gui.models.data import DataModel

    edges = [np.linspace(-1, 1, 5)] * 3
    rng = np.random.default_rng(0)

    def write(name, signal):
        path = tmp_path / f"{name}.nxs"
        volume.save(Volume(signal, np.ones_like(signal), edges, np.eye(3)), path)
        return str(path)

    norm = rng.uniform(1e3, 2e3, (4, 4, 4))
    bkg_norm = 10 * norm
    files = dict(data=write("data", 0.05 * norm + 1.0), norm=write("norm", norm),
                 bkg=write("bkg", 0.04 * bkg_norm), bkg_norm=write("bkg_norm", bkg_norm))
    model = DataModel(SimpleNamespace(structure=None, crystal=None))
    good = model.load(files["data"], files["norm"], files["bkg"], files["bkg_norm"])
    expected = (0.05 * norm + 1.0) / norm - 0.04
    assert good["warning"] is None and np.allclose(good["display"].signal, expected)
    raw = model.load(files["data"], files["norm"], files["bkg"], mode="after")  # counts taken as normalized
    assert raw["warning"] and "normalization" in raw["warning"]
    wrong = model.load(files["data"], files["norm"], files["bkg"])  # auto: counts, but on another normalization
    assert wrong["background"] == "(data − bkg)/norm" and "exceeds the data" in wrong["warning"]

    same = dict(bkg=write("bkg_same", 0.04 * norm))  # background counts on the data's normalization
    before = model.load(files["data"], files["norm"], same["bkg"])
    assert before["background"] == "(data − bkg)/norm" and before["warning"] is None
    assert np.allclose(before["display"].signal, (0.05 * norm + 1.0 - 0.04 * norm) / norm)
    normalized = dict(bkg=write("bkg_normalized", np.full((4, 4, 4), 0.04)))
    after = model.load(files["data"], files["norm"], normalized["bkg"])
    assert after["background"] == "data/norm − bkg" and after["warning"] is None
    assert np.allclose(after["display"].signal, expected)

    # optional factor c on the background, e.g. (data − c·bkg)/norm
    scaled = model.load(files["data"], files["norm"], same["bkg"], scale=0.5)
    assert scaled["background"] == "(data − 0.5·bkg)/norm"
    assert np.allclose(scaled["display"].signal, (0.05 * norm + 1.0 - 0.5 * 0.04 * norm) / norm)
    four = model.load(files["data"], files["norm"], files["bkg"], files["bkg_norm"], scale=2.0)
    assert four["background"] == "data/norm − 2·bkg/bkg_norm"
    assert np.allclose(four["display"].signal, (0.05 * norm + 1.0) / norm - 2 * 0.04)
    v = Volume(np.ones((2, 2, 2)), np.full((2, 2, 2), 4.0), [np.linspace(0, 1, 3)] * 3, np.eye(3))
    assert np.allclose((3 * v).signal, 3) and np.allclose((v * 3).variance, 36)
    with pytest.raises(ValueError):
        model.load(files["data"], files["norm"], same["bkg"], scale=-1)


def test_poisson_fit_with_percentile_background(window):
    """Counts recovered from a maximum-likelihood volume; Poisson fit with a fixed percentile background."""
    from rmc_discord.data.volume import Volume

    w = window
    model = w.session.model
    assert model is not None, "runs after the structure test"
    rng = np.random.default_rng(1)
    gaussian, _ = synthetic_volume(model, rng)
    mu = np.maximum(gaussian.signal, 0) + 0.1 * np.abs(gaussian.signal).mean()
    E = 2e3 / mu.mean() * rng.uniform(0.8, 1.2, mu.shape)
    N = rng.poisson(E * mu).astype(float)
    counted = Volume(N / E, np.maximum(N, 1) / E**2, gaussian.edges, gaussian.W)
    dm, dv, rv, rm = w.data.model, w.data_view, w.refinement_view, w.refinement.model

    # errors that are not Poisson: no counts, and a Poisson fit is refused
    dm.set_loaded(dict(data=gaussian, norm=None, subtract=None, display=gaussian, files={}))
    obs, summary = dm.sample(*dv.get_sampling(), *w.data.symmetry_and_twins())
    assert summary["counts"] is None and not obs.poisson
    w.data.sample_complete((obs, summary))
    assert "Gaussian fits only" in dv.sample_info.text() and w.session.counts is None
    rv.likelihood_combo.setCurrentIndex(1)
    with pytest.raises(ValueError, match="counts and exposure"):
        rm.fit(rv.get_settings())

    dm.set_loaded(dict(data=counted, norm=None, subtract=None, display=counted, files={}))
    obs, summary = dm.sample(*dv.get_sampling(), *w.data.symmetry_and_twins())
    assert summary["counts"].startswith("recovered") and obs.poisson
    w.data.sample_complete((obs, summary))
    assert "Poisson fits are available" in dv.sample_info.text() and w.session.counts is not None

    rv.fixed_combo.setCurrentIndex(1)
    assert rv.percentile_line.isVisibleTo(rv) and rv.shell_line.isVisibleTo(rv)
    rv.percentile_line.setText("10")
    rv.shell_line.setText("0.2")
    st = rv.get_settings()
    assert st.likelihood == "poisson" and st.percentile == 10 and st.shell_width == 0.2
    n = rv.record_table.rowCount()
    out = rm.fit(st)
    w.refinement.fit_complete(out)
    fit = w.session.fit
    assert fit.likelihood == "poisson" and fit.stats["converged"] and fit.refinement.background[-1] == 1.0
    assert 0.7 < fit.chi2_test < 1.4
    assert rv.record_table.rowCount() == n + 1 and rv.record_table.item(n, 2).text() == "Poisson, p10 bkg"
    assert "Poisson:" in rv.fit_info.text()
    background = w.session.model_volume("background")  # the fixed background is part of every prediction
    assert background.shape == counted.shape and np.nanmin(background) > 0
    rv.set_settings(st)
    assert rv.get_settings() == st
    rv.likelihood_combo.setCurrentIndex(0)
    rv.fixed_combo.setCurrentIndex(0)
    assert not rv.percentile_line.isVisibleTo(rv) and rv.get_settings().percentile is None


def test_poisson_fit_with_measured_background(window):
    """data, norm, bkg and bkg_norm counts: the background is profiled bin by bin in a Poisson fit."""
    from rmc_discord.data.volume import Volume

    w = window
    model = w.session.model
    assert model is not None, "runs after the structure test"
    rng = np.random.default_rng(2)
    gaussian, _ = synthetic_volume(model, rng)
    mu = np.maximum(gaussian.signal, 0) + 0.1 * np.abs(gaussian.signal).mean()
    beta = 0.5 * mu.mean() * np.ones_like(mu)
    t = 0.9
    E = 500 / mu.mean() * rng.uniform(0.8, 1.2, mu.shape)
    Eb = 1.0 * E
    N = rng.poisson(E * (mu + t * beta)).astype(float)
    Nb = rng.poisson(Eb * beta).astype(float)

    def vol(signal, variance):
        return Volume(signal, variance, gaussian.edges, gaussian.W)

    data, norm, bkg, bkg_norm = vol(N, N), vol(E, 0 * E), vol(Nb, Nb), vol(Eb, 0 * Eb)
    dm, dv, rv, rm = w.data.model, w.data_view, w.refinement_view, w.refinement.model
    display = data / norm - t * (bkg / bkg_norm)
    dm.set_loaded(dict(data=data, norm=norm, subtract=bkg, subtract_norm=bkg_norm, mode="own norm", scale=t,
                       display=display, files={}))
    counts = dm.counts()
    assert counts["Nb"] is bkg.signal and counts["Eb"] is bkg_norm.signal and counts["scale"] == t
    for mode, Eb_expected in (("before", norm.signal), ("after", None)):  # background on the data's normalization
        dm.mode = mode
        c = dm.counts()
        assert (c is None) if Eb_expected is None else (c["Eb"] is Eb_expected)
    dm.mode = "own norm"

    obs, summary = dm.sample(*dv.get_sampling(), *w.data.symmetry_and_twins())
    assert obs.poisson and obs.measured_background and obs.background_scale == t
    w.data.sample_complete((obs, summary))
    assert "measured background profiled" in dv.sample_info.text()
    rv.likelihood_combo.setCurrentIndex(1)
    rv.fixed_combo.setCurrentIndex(0)
    st = rv.get_settings()
    n = rv.record_table.rowCount()
    out = rm.fit(st)
    w.refinement.fit_complete(out)
    fit = w.session.fit
    assert fit.likelihood == "poisson" and fit.stats["converged"] and 0.7 < fit.chi2_test < 1.4
    assert rv.record_table.item(n, 2).text() == "Poisson, bkg profiled"
    rv.likelihood_combo.setCurrentIndex(0)


def test_new_sampling_and_model_fields(window):
    """Strong-peak mask, |h| limit, rods and fences of the Data tab; stacking and options of the Pair Model tab;
    participation units and smoothness of the Refinement tab."""
    dv, sv, rv = window.data_view, window.structure_view, window.refinement_view
    dv.strong_line.setText("")
    assert dv.get_strong() is None
    dv.strong_line.setText("0.05")
    dv.strong_radius_line.setText("0.5")
    assert dv.get_strong() == (0.05, 0.5)
    dv.strong_line.setText("")
    dv.h_max_line.setText("")
    assert dv.get_h_max() is None
    dv.h_max_line.setText("15")
    assert dv.get_h_max() == 15.0
    dv.h_max_line.setText("")
    dv.rods_line.setText("h+k=2n, k≠3n")
    dv.rod_axis_combo.setCurrentText("l")
    axis, conditions, widths = dv.get_rods()
    assert axis == 2 and conditions == [((1, 1, 0), 2, True), ((0, 1, 0), 3, False)] and len(widths) == 2
    dv.rods_line.setText("h+q=2n")
    with pytest.raises(ValueError):
        dv.get_rods()
    dv.rods_line.setText("")
    dv.fence_line.setText("1.5")
    dv.fence_combo.setCurrentIndex(2)
    dv.fence_radius_line.setText("0.25")
    assert dv.get_fences() == (1.5, "background", 0.25)
    dv.fence_line.setText("")
    assert dv.get_fences() is None

    sv.stacking_box.setChecked(True)
    sv.layers_spin.setValue(3)
    sv.layer_z_line.setText("1/3")
    sv.delta_spin.setValue(4)
    sv.xi_spin.setValue(21.0)
    options = sv.get_model_options()
    assert options["stacking"] == dict(n_layers=3, z0=pytest.approx(1 / 3), delta_max=4, xi=21.0)
    sv.layer_z_line.setText("one third")
    with pytest.raises(ValueError, match="fraction"):
        sv.get_model_options()
    sv.layer_z_line.setText("0")
    sv.stacking_box.setChecked(False)
    assert "stacking" not in sv.get_model_options()

    rv.units_line.setText("lines: Tb2 Sn1; Sn2")
    assert rv.get_units() == {"lines": ["Tb2", "Sn1"], "Sn2": ["Sn2"]}
    st = rv.get_settings()
    assert st.units == {"lines": ["Tb2", "Sn1"], "Sn2": ["Sn2"]}
    rv.units_line.setText("a: X; a: Y")  # duplicate names
    assert rv.get_units() is False and rv.get_settings() is None
    rv.units_line.setText("")
    assert rv.get_units() is None and rv.get_settings().units is None
    rv.smooth_line.setText("0.5")
    rv.smooth_combo.setCurrentText("z only")
    st = rv.get_settings()
    assert st.smooth == 0.5 and st.smooth_axes == (0.0, 0.0, 1.0)
    rv.set_settings(st)
    assert rv.smooth_combo.currentText() == "z only"
    rv.smooth_line.setText("0")
    rv.smooth_combo.setCurrentText("x, y, z")


def test_participation_scan_in_the_refinement(window):
    """The refinement model passes the units to the fit and records the scan, best first."""
    s = window.session
    if s.model is None or s.sample is None:
        pytest.skip("runs after test_refinement_workflow")
    li, lj = s.model.column_labels()
    labels = sorted({l for l in np.concatenate([li, lj]) if l is not None})
    rv, rm = window.refinement_view, window.refinement.model
    st = rv.get_settings()
    st.likelihood, st.percentile, st.smooth, st.units = "gaussian", None, 0.0, {"all": labels}
    fit, tables, record = rm.fit(st)
    assert [m["units"] for m in fit.scan] in ([("all",), ()], [(), ("all",)])
    assert record["scan"] is fit.scan and "(" in record["channels"]
    from rmc_discord.gui.presenters.refinement import RefinementPresenter

    assert "Participation scan" in RefinementPresenter._scan_note(fit.scan)
