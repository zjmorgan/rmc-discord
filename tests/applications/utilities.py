"""
Drive the graphical interface through a tutorial and take screenshots.

As in NeuXtalViz, a scenario clicks through the application and saves
window screenshots that the documentation shows. Here the window runs on
Qt's offscreen platform (no display or Xvfb needed): the widgets are
grabbed, and each visible 3D view is rendered by an off-screen PyVista
plotter with the same actors, lights, and camera and painted in place.

Usage (from the repository root)::

    python tests/applications/bixbyite.py
    python tests/applications/carbonate.py

Data are under ``$DIFFUSE_DATA_ROOT`` (as for the examples); the PNGs go to
``docs/source/``.
"""

import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qtpy.QtCore import QPoint, QTimer  # noqa: E402
from qtpy.QtGui import QImage, QPainter  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

DATA = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data"))
DOCS = ROOT / "docs" / "source"
SIZE = (1920, 1080)
HIGHLIGHT = "background-color: #2e7d32; color: white;"


def process(app, seconds=0.0):
    """Let Qt deliver pending events for (at least) ``seconds``."""

    end = time.monotonic() + seconds
    while True:
        app.processEvents()
        if time.monotonic() >= end:
            break
        time.sleep(0.02)


def wait(app, window, timeout=3600):
    """Wait for every view's workers to finish and their signals to land."""

    start = time.monotonic()
    process(app, 0.1)
    while any(view.threadpool.activeThreadCount() for view in window.views):
        if time.monotonic() - start > timeout:
            raise TimeoutError("task did not finish")
        process(app, 0.1)
    process(app, 0.3)


def click(app, window, button, wait_for=True):
    """Click a button (highlighted while the task runs) and wait for it."""

    button.setStyleSheet(HIGHLIGHT)
    button.click()
    if wait_for:
        wait(app, window)


def _render(interactor):
    """The image a PyVista Qt interactor would show, rendered off screen."""

    import pyvista as pv

    w, h = interactor.width(), interactor.height()
    off = pv.Plotter(off_screen=True, window_size=(w, h))
    off.set_background(interactor.background_color)
    for name, actor in interactor.renderer.actors.items():
        off.add_actor(actor, name=name, reset_camera=False)
    off.remove_all_lights()
    for light in interactor.renderer.lights:
        off.add_light(light.copy())
    off.camera = interactor.camera.copy()
    widget = getattr(interactor.renderer, "axes_widget", None)
    if widget is not None and widget.GetEnabled():
        off.add_orientation_widget(interactor.renderer.axes_actor)
    image = off.screenshot(return_img=True)
    for name in list(off.renderer.actors):
        off.remove_actor(name, render=False)
    off.close()
    return np.ascontiguousarray(image[:, :, :3])


def screenshot(app, window, name):
    """Save the window (3D views included) as ``docs/source/<name>.png``."""

    from pyvistaqt import QtInteractor

    process(app, 0.3)
    shot = window.grab().toImage()
    painter = QPainter(shot)
    for interactor in window.findChildren(QtInteractor):
        if not interactor.isVisible() or interactor.visibleRegion().isEmpty():
            continue
        image = _render(interactor)
        h, w, _ = image.shape
        painter.drawImage(interactor.mapTo(window, QPoint(0, 0)), QImage(image.data, w, h, 3 * w,
                                                                         QImage.Format_RGB888))
    painter.end()
    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / f"{name}.png"
    shot.save(str(path), "png")
    print(f"saved {path.relative_to(ROOT)}", flush=True)
    for widget in window.findChildren(object):
        if hasattr(widget, "styleSheet") and widget.styleSheet() == HIGHLIGHT:
            widget.setStyleSheet("")


def _echo(append):
    """Also print a view's console output, to follow long tasks."""

    def wrapped(text):
        append(text)
        if text.strip():
            sys.__stdout__.write(text.rstrip("\n") + "\n")
            sys.__stdout__.flush()

    return wrapped


def run_qt_scenario(scenario):
    """Open the main window, run ``scenario(app, window)``, and exit."""

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)

    # Qt's offscreen platform has no OpenGL: a repaint of a 3D view (e.g. after a layout change)
    # crashes there. The screenshots render each view off screen from its actors and camera instead.
    from pyvistaqt import rwi

    rwi.QVTKRenderWindowInteractor.paintGL = lambda self: None

    from rmc_discord.gui import theme
    from rmc_discord.gui.app import MainWindow

    theme.set_theme("default", app)
    window = MainWindow()
    window.resize(*SIZE)
    window.show()

    errors = []
    for view in window.views:  # no modal dialogs: fail the scenario instead
        view.show_error = lambda message, details=None: errors.append((message, details))
        view.append_to_console = _echo(view.append_to_console)

    result = {"rc": 1}

    def _wrapped():
        try:
            scenario(app, window, errors)
            check(errors)
            result["rc"] = 0
        except BaseException:
            traceback.print_exc()
        finally:
            process(app, 0.5)
            app.exit(result["rc"])

    QTimer.singleShot(0, _wrapped)
    rc = app.exec()
    # Skip Qt/VTK destructors at exit (they can crash offscreen).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


def check(errors):
    """Raise the first error a task reported."""

    if errors:
        message, details = errors[0]
        raise RuntimeError(f"{message}\n{details or ''}")


def set_sites(view, active):
    """Check exactly the sites ``active`` (labels) of the Structure site table."""

    from qtpy.QtCore import Qt

    table = view.site_table
    for i in range(table.rowCount()):
        table.item(i, 0).setCheckState(Qt.Checked if table.item(i, 1).text() in active else Qt.Unchecked)


def set_magnetic(view, sites):
    """
    Use exactly the magnetic sites ``{label: (ion, moment)}``: the spin
    state with that moment is chosen when there is one, else the moment
    is entered as a custom value.
    """

    for w in view._magnetic_rows:
        label = w["label"].text()
        w["use"].setChecked(label in sites)
        if label not in sites:
            continue
        ion, moment = sites[label]
        w["ion"].setCurrentText(ion)
        state = w["state"]
        k = next((k for k in range(state.count()) if f"({moment:.2f} μB)" in state.itemText(k)), None)
        if k is not None:
            state.setCurrentIndex(k)
        else:
            w["moment"].setValue(moment)


def first(root, pattern):
    """The one file under ``root`` matching ``pattern`` (str)."""

    found = sorted(root.glob(pattern))
    if not found:
        raise FileNotFoundError(f"{pattern} in {root}")
    return str(found[0])


def show_tab(tabs, name):
    """Show the tab of a QTabWidget whose text (without '&') is ``name``."""

    for k in range(tabs.count()):
        if tabs.tabText(k).replace("&&", "&") == name:
            tabs.setCurrentIndex(k)
            return
    raise KeyError(f"no tab {name!r}: {[tabs.tabText(k) for k in range(tabs.count())]}")


def tutorial(app, window, errors, case):
    """
    Click through the five applications with the settings of ``case``
    (a dict; see ``tests/applications/*.py``) and save the screenshots
    ``<prefix>_<step>.png``.
    """

    w, prefix = window, case["prefix"]

    # 1. Structure: average structure, then the pair model
    w.workflow.setCurrentRow(0)
    sv = w.structure_view
    sv.load_cif_file_dialog = lambda: str(case["cif"])
    click(app, w, sv.load_cif_button)
    check(errors)
    for label, occupancy in case.get("occupancies", {}).items():
        for i in range(sv.site_table.rowCount()):
            if sv.site_table.item(i, 1).text() == label:
                sv.site_table.item(i, 3).setText(f"{occupancy:g}")
    for k, value in enumerate(case.get("cell", ())):
        sv.cell_lines[k].setText(f"{value:g}")
    screenshot(app, w, f"{prefix}_structure_cif")

    model = case["model"]
    set_sites(sv, model.get("sites", ()))
    show_tab(sv.tab_widget, "Pair Model")
    sv.radiation_combo.setCurrentIndex(1 if model.get("radiation") == "xray" else 0)
    channels = model.get("channels", ())
    sv.occupancy_box.setChecked("occupancy" in channels)
    sv.size_effect_box.setChecked("size effect" in channels)
    sv.displacement_box.setChecked("displacement" in channels)
    if model.get("axis"):
        sv.restrict_combo.setCurrentIndex(1)
        sv.direction_line.setText(" ".join(f"{v:g}" for v in model["axis"]))
    sv.size_range_spin.setValue(model.get("size_r_max", 0.0))
    sv.neighbours_line.setText(" ".join(model.get("neighbours", ())))
    sv.neighbour_range_spin.setValue(model.get("neighbour_r_max", 0.0))
    magnetic = model.get("magnetic")
    if magnetic:
        sv.magnetic_combo.setCurrentText(magnetic[0])
        sv.difference_box.setChecked(model.get("difference", False))
        sv.free_self_box.setChecked(model.get("free_self", False))
        set_magnetic(sv, magnetic[1])
    else:
        sv.magnetic_combo.setCurrentText("None")
    r_max = model["r_max"]
    if isinstance(r_max, tuple):
        sv.per_axis_box.setChecked(True)
        for spin, value in zip((sv.r_max_spin, sv.r_b_spin, sv.r_c_spin), r_max):
            spin.setValue(value)
    else:
        sv.per_axis_box.setChecked(False)
        sv.r_max_spin.setValue(r_max)
    sv.cluster_spin.setValue(model.get("cluster", 1.5))
    cylinder = model.get("cylinder")
    sv.cylinder_box.setChecked(cylinder is not None)
    if cylinder is not None:
        axis, radius, length = cylinder
        sv.cylinder_axis_line.setText(" ".join(f"{v:g}" for v in axis))
        sv.cylinder_radius_spin.setValue(radius)
        sv.cylinder_length_spin.setValue(length)
    stacking = model.get("stacking")
    sv.stacking_box.setChecked(stacking is not None)
    if stacking is not None:
        sv.layers_spin.setValue(stacking["n_layers"])
        sv.layer_z_line.setText(stacking["z0"])
        sv.delta_spin.setValue(stacking["delta_max"])
        sv.xi_spin.setValue(stacking["xi"])
    click(app, w, sv.build_button)
    check(errors)
    screenshot(app, w, f"{prefix}_structure_model")

    # 2. Data: load, then sample
    w.workflow.setCurrentRow(1)
    dv = w.data_view
    data = case["data"]
    show_tab(dv.tab_widget, "Load & Sample")
    for key in ("data", "norm", "subtract", "subtract_norm"):
        dv.file_lines[key].setText(data.get(key) or "")
    click(app, w, dv.load_button)
    check(errors)
    sampling = case["sampling"]
    dv.q_min_line.setText(f"{sampling.get('q', (0, 100))[0]:g}")
    dv.q_max_line.setText(f"{min(sampling.get('q', (0, 100))[1], 100):g}")
    dv.bragg_line.setText(f"{sampling['bragg']:g}")
    fences = sampling.get("fences")
    dv.fence_line.setText("" if fences is None else f"{fences[0]:g}")
    if fences is not None:
        dv.fence_combo.setCurrentText(fences[1])
        if len(fences) > 2:
            dv.fence_radius_line.setText(f"{fences[2]:g}")
    dv.rings_box.setChecked(sampling.get("rings", False))
    dv.merge_combo.setCurrentIndex({"mean": 0, "first": 1, None: 2}[sampling.get("merge", "mean")])
    dv.planes_line.setText(sampling.get("planes", ""))
    rods = sampling.get("rods")
    dv.rods_line.setText(rods[1] if rods else "")
    if rods:
        dv.rod_axis_combo.setCurrentText(rods[0])
        for line, value in zip(dv.rod_width_lines, rods[2]):
            line.setText(f"{value:g}")
    dv.h_max_line.setText(f"{sampling['h_max']:g}" if sampling.get("h_max") else "")
    strong = sampling.get("strong")
    dv.strong_line.setText("" if strong is None else f"{strong[0]:g}")
    if strong is not None:
        dv.strong_radius_line.setText(f"{strong[1]:g}")
    dv.f_sys_line.setText(f"{sampling.get('floor', 0):g}")
    dv.held_line.setText(f"{sampling.get('held_out', 0.5):g}")
    twins = sampling.get("twins")
    if twins:
        show_tab(dv.tab_widget, "Symmetry & Twins")
        dv.set_twins(twins)
        w.data.update_twins()
        screenshot(app, w, f"{prefix}_data_twins")
        show_tab(dv.tab_widget, "Load & Sample")
    screenshot(app, w, f"{prefix}_data_load")

    click(app, w, dv.sample_button)
    check(errors)
    show_tab(dv.tab_widget, "Slice")
    normal, value = case.get("slice", ("Axis 1/2", 0.0))
    dv.normal_combo.setCurrentText(normal)
    dv.slice_line.setText(f"{value:g}")
    dv.thickness_line.setText(f"{case.get('thickness', 0.1):g}")
    dv.masked_box.setChecked(True)
    dv.show_combo.setCurrentText("Observations and masks")
    w.data.update_slice()
    screenshot(app, w, f"{prefix}_data_sample")

    # 3. Refinement
    w.workflow.setCurrentRow(2)
    rv = w.refinement_view
    fit = case["fit"]
    rv.background_combo.setCurrentIndex(0)  # radial hat functions
    rv.background_combo.setCurrentIndex({"radial": 0, "polynomial": 1, None: 2}[fit.get("background", "radial")])
    rv.degree_line.setText(str(fit.get("degree", 1)))
    rv.knot_line.setText(f"{fit.get('knots', 0.5):g}")
    rv.ridge_line.setText(f"{fit.get('ridge', 0):g}")
    rv.likelihood_combo.setCurrentIndex(1 if fit.get("likelihood") == "poisson" else 0)
    rv.smooth_line.setText(f"{fit.get('smooth', 0):g}")
    rv.smooth_combo.setCurrentText("z only" if fit.get("smooth_z") else "x, y, z")
    rv.units_line.setText(fit.get("units", ""))
    rv.compare_normal_combo.setCurrentText(normal)
    rv.compare_value_line.setText(f"{value:g}")
    click(app, w, rv.fit_button)
    check(errors)
    screenshot(app, w, f"{prefix}_refinement_fit")

    # 4. Correlations
    w.workflow.setCurrentRow(3)
    cv = w.correlations_view
    shown = case.get("correlations", {})
    if "channel" in shown:
        cv.quantity_combo.setCurrentIndex(cv.quantity_combo.findData(shown["channel"]))
    cv.r_max_line.setText(f"{shown.get('r_max', 20):g}")
    show_tab(cv.tab_widget, "Slice")
    plane = shown.get("plane", (0, 0, 1))
    for line, v in zip((cv.h_line, cv.k_line, cv.l_line), plane):
        line.setText(str(v))
    cv.d_line.setText(f"{shown.get('d', 0):g}")
    w.correlations.update_display()
    screenshot(app, w, f"{prefix}_correlations_slice")
    show_tab(cv.tab_widget, "Shells")
    screenshot(app, w, f"{prefix}_correlations_shells")

    # 5. Recalculation
    w.workflow.setCurrentRow(4)
    xv = w.recalculation_view
    xv.normal_combo.setCurrentText(normal)
    xv.slice_line.setText(f"{value:g}")
    click(app, w, xv.recalc_button)
    check(errors)
    screenshot(app, w, f"{prefix}_recalculation")
