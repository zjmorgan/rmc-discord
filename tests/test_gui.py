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
        assert view.view_combo.itemText(0) == "[hkl]"
        assert view.save_button.text() == "Save Screenshot"


def test_structure_workflow(window):
    from qtpy.QtCore import Qt

    w = window
    sv = w.structure_view
    assert not w.workflow.item(2).flags() & Qt.ItemIsEnabled
    w.structure.load_cif(str(LEGACY_DATA / "Ba3Co2O6(CO3)0.6.cif"))
    assert w.session.crystal is not None and w.session.structure is not None
    assert sv.axes_show() and sv.plotter.renderer.axes_widget is not None  # the lattice compass is shown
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
    view.close()


def test_data_slice_metric(window):
    """Slices of a hexagonal [H,H,0]/[-K,K,0] projection have aspect 1/sqrt(3)."""
    from rmc_discord.data.volume import Volume

    w = window
    model = w.data.model
    n = 21
    edges = [np.linspace(-2, 2, n + 1), np.linspace(-2, 2, n + 1), np.linspace(-1, 1, n + 1)]
    W = np.array([[1, -1, 0], [1, 1, 0], [0, 0, 1]], dtype=float)
    signal = np.random.default_rng(0).random((n, n, n))
    v = Volume(signal=signal, variance=signal, edges=edges, W=W)
    model.set_loaded(dict(data=v, norm=None, subtract=None, display=v, files={}))
    assert model.axis_names() == ["[H,H,0]", "[-K,K,0]", "[0,0,L]"]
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
    assert params[5] == "mean" and params[7] == 0.2 and params[8] == (((0.0, 0.0, 1.0), 0.125, 0.01),)
    excluded, summary_planes = dm.sample(*params)
    # the plane and its mirror image l = -0.125 (a Laue image) are both excluded
    assert summary_planes["planes"] > 0 and np.all(np.abs(np.abs(excluded.h[:, 2]) - 0.125) > 0.01)
    dv.planes_line.setText("")
    params = dv.get_sampling()
    obs, summary = dm.sample(*params)
    w.data.sample_complete((obs, summary))
    assert w.session.sample is obs and len(obs) < summary["bins"]  # equivalent bins merged
    assert dv.get_view()[0] == "observations"  # the 3-D view switches to what was sampled
    assert dv.get_background_scale() == 1.0
    dv.background_scale_line.setText("0.8")
    assert dv.get_background_scale() == 0.8
    dv.background_scale_line.setText("1")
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
    rv.compare_value_line.setText("0.125")
    rv.compare_thickness_line.setText("0.25")
    res = rm.compare_slice(2, 0.125, 0.25)
    assert res is not None and res["obs"].shape == res["calc"].shape
    assert np.nanmax(np.abs(res["residual"])) < 6


def test_correlations_and_recalculation(window):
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

    window.refinement_view.stop_process_button.click()  # fits run to completion; stop is harmless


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
