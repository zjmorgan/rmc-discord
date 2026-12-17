"""Real-space illustration of the refined Tb5Ru6Sn18 occupancy correlations (PyVista).

Reads the paper fit (results/tb5ru6sn18_fit_<tag>.npz, from tb5ru6sn18_figure.py) and draws one 4b cube with its
eight Tb2/Sn1 lines along the body diagonals (Sn1 inner, Tb2 outer) and the eight Sn2 cages at the corners that the
lines point to (six Sn2 positions each). Every position is coloured by the refined occupancy correlation
alpha = C / sqrt(c_i(1 - c_i) c_j(1 - c_j)) with one occupied Sn1 (the reference, black), on the colour scale of the
correlation panels. Thin grey lines are the body diagonals and the cage octahedra.

The 3D scene is rendered off screen with PyVista and framed with a colour bar by matplotlib (figstyle).

    PYTHONPATH=src:examples python examples/tb5ru6sn18_illustration.py [--tag 26A_t50_tk1.5_s1] [--reference Sn1]
"""

import argparse
from pathlib import Path

import numpy as np

import figstyle
from rmc_discord.pairs.symmetry import pair_orbits

from tb5ru6sn18_ice import active, structure

OUT = Path("results")
PAPER = "26A_t50_tk1.5_s1"
CUTOFF = 26.0  # A, as in the fit
CENTRE = np.array([0.5, 0.5, 0.5])  # the 4b cube drawn
VAR = {"Tb2": 0.25, "Sn1": 0.25, "Sn2": (1 / 6) * (5 / 6)}  # c(1 - c) of the partial sites
RADIUS = {"Tb2": 0.42, "Sn1": 0.34, "Sn2": 0.2}  # A, drawing radii
ALPHA_MAX = 0.5
REF, GREY = "#303030", "#A0A0A0"


def positions(f, reference, view=(-1, -1, -1)):
    """Positions (fractional) around CENTRE, their labels and alpha with the reference site."""
    orbits = pair_orbits(structure, active, CUTOFF)
    c = f["c"]
    x = active.x
    ref = next(p for p in np.flatnonzero(active.label == reference)
               if np.all(np.sign(x[p] - CENTRE) == np.sign(view)))  # the line pointing towards the camera
    k = orbits.i == ref
    target = x[ref] + orbits.d[k]
    rel = target - CENTRE
    near = np.all(np.abs(rel) <= 0.25 + 0.04, axis=1)  # the cube and its eight cages
    labels = active.label[orbits.j[k]][near]
    alpha = np.array([c[o] / np.sqrt(VAR[active.label[ref]] * VAR[l])
                      for o, l in zip(orbits.orbit[k][near], labels)])
    return target[near], labels, alpha, ref


def render(f, reference, view, size=(1800, 1800)):
    import pyvista as pv
    from matplotlib import colormaps

    cmap = colormaps[figstyle.CORR_CMAP]
    to_rgb = lambda a: cmap(0.5 + 0.5 * np.clip(a / ALPHA_MAX, -1, 1))[:3]
    a = structure.A
    cart = lambda u: (a @ np.asarray(u).T).T
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")

    xs, labels, alpha, ref = positions(f, reference, view)
    for u, l, al in zip(xs, labels, alpha):
        is_ref = np.allclose(u, active.x[ref])
        p.add_mesh(pv.Sphere(radius=RADIUS[l], center=cart(u), theta_resolution=32, phi_resolution=32),
                   color=REF if is_ref else to_rgb(al), smooth_shading=True)

    corners = CENTRE + 0.25 * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    for q in corners:  # body diagonals and cage octahedra
        p.add_mesh(pv.Line(cart(CENTRE), cart(q)).tube(radius=0.03), color=GREY)
        cage = xs[(labels == "Sn2") & np.all(np.abs(xs - q) < 0.05, axis=1)]
        for i in range(len(cage)):
            for j in range(i + 1, len(cage)):
                if np.linalg.norm(cart(cage[i] - cage[j])) < 0.8:
                    p.add_mesh(pv.Line(cart(cage[i]), cart(cage[j])).tube(radius=0.02), color=GREY)

    for l, width in (("Sn1", 0.03), ("Tb2", 0.015)):  # edges of the inner (Sn1) and outer (Tb2) cubes
        cube = xs[labels == l]
        edge = np.min([np.linalg.norm(cart(cube[i] - cube[j])) for i in range(len(cube)) for j in range(i)])
        for i in range(len(cube)):
            for j in range(i):
                if np.linalg.norm(cart(cube[i] - cube[j])) < edge + 0.01:
                    p.add_mesh(pv.Line(cart(cube[i]), cart(cube[j])).tube(radius=width), color=GREY)

    p.enable_parallel_projection()
    centre = cart(CENTRE)
    p.camera_position = [tuple(centre + 40 * np.asarray(view) / np.linalg.norm(view)), tuple(centre), (0, 0, 1)]
    p.reset_camera()
    img = p.screenshot(transparent_background=False, return_img=True)
    p.close()
    for l in ("Tb2", "Sn1", "Sn2"):
        m = labels == l
        print(f"{l}: {m.sum()} positions, alpha {np.round(np.unique(np.round(alpha[m], 3)), 3)}")
    return img


def frame(img, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    ink = np.any(img[..., :3] < 250, axis=2)  # crop the white margin
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    img = img[max(rows[0] - 20, 0):rows[-1] + 20, max(cols[0] - 20, 0):cols[-1] + 20]
    width, frac = 3.4, 0.82
    figstyle.apply(width)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(width, width * frac * h / w))
    ax = fig.add_axes([0.0, 0.0, frac, 1.0])
    ax.imshow(img)
    ax.set_axis_off()
    cax = fig.add_axes([frac + 0.05, 0.3, 0.035, 0.4])
    cb = fig.colorbar(ScalarMappable(Normalize(-ALPHA_MAX, ALPHA_MAX), figstyle.CORR_CMAP), cax=cax)
    cb.set_label(r"$\alpha$")
    figstyle.save(fig, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=PAPER)
    ap.add_argument("--reference", default="Sn1", choices=("Sn1", "Tb2", "Sn2"))
    ap.add_argument("--view", default="1,0.3,0.2", help="direction towards the camera (Cartesian)")
    a = ap.parse_args()
    f = np.load(OUT / f"tb5ru6sn18_fit_{a.tag}.npz", allow_pickle=True)
    img = render(f, a.reference, [float(v) for v in a.view.split(",")])
    frame(img, OUT / f"tb5ru6sn18_illustration_{a.tag}_{a.reference}.png")
