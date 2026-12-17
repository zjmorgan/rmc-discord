"""Real-space illustration of the CrCl3 spin correlations against the ordered A-type structure (PyVista).

Three honeycomb Cr layers of the R-3 cell are drawn around one reference Cr (black). Every Cr is coloured by the
refined correlation with the reference, C / C_nn (18 K - 100 K, from crcl3_figure.py), on the colour scale of the
correlation panels. Arrows give the ordered A-type structure below T_N = 14 K: moments in the layer, parallel within
a layer and reversed from layer to layer. Grey lines are the nearest-neighbour Cr-Cr bonds of each honeycomb.

The 3D scene is rendered off screen with PyVista and framed with a colour bar by matplotlib (figstyle).

    PYTHONPATH=src:examples python examples/crcl3_illustration.py [--tag ...] [--radius 9] [--view 1,-0.55,0.32]
"""

import argparse
from pathlib import Path

import numpy as np

import figstyle
from crcl3_figure import ROOT
from rmc_discord.crystal.structure import Crystal
from rmc_discord.pairs import Structure

OUT = Path("results")
PAPER = "45x18c36_f61_tk1.5_ref100_b0.3_q0.35_s0.01z"
C_MAX = 1.0  # colour scale of C / C_nn, as panel (b) of the CrCl3 figure
RADIUS_CR = 0.55  # A, drawing radius
ARROW = 2.8  # A, moment arrow length
MOMENT_ANGLE = 30.0  # deg from a in the layer: between two bond directions (the in-plane direction is not resolved)
REF, GREY, ARROW_COLOUR = "#303030", "#A0A0A0", "#505050"
LAYERS = (-1, 0, 1)  # layers drawn, relative to the reference layer


def cr_positions(structure, radius):
    """Cartesian Cr positions (A) in LAYERS within ``radius`` of the c axis through the reference Cr."""

    x0 = np.array([0.0, 0.0, 1.0 / 3.0])
    # R-3 Cr sites from the CIF operators: rotations of x0 plus the R centring, reduced mod 1
    sites = []
    for R, t in structure.operators:
        sites.append((R @ x0 + t) % 1.0)
    sites = np.unique(np.round(np.array(sites), 6) % 1.0, axis=0)
    A = structure.A
    n = int(np.ceil(radius / 5.0)) + 2
    pts = []
    for s in sites:
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                for k in (-1, 0, 1):
                    pts.append(s + (i, j, k))
    pts = np.array(pts)
    r = (A @ (pts - x0).T).T
    layer = np.round(r[:, 2] / (A[2, 2] / 3.0)).astype(int)
    keep = np.isin(layer, LAYERS) & (np.hypot(r[:, 0], r[:, 1]) <= radius + 1e-6)
    return r[keep], layer[keep]


def correlations(f, r):
    """C / C_nn of the reference Cr with each vector r (A), from the fitted pair table; nan if outside the range."""

    pr, pc = f["pair_r"], f["pair_c"]
    dist = np.linalg.norm(pr, axis=1)
    c_nn = pc[np.abs(dist - dist[dist > 0.1].min()) < 0.01].mean()
    out = np.full(len(r), np.nan)
    for n, v in enumerate(r):
        d = np.linalg.norm(pr - v, axis=1)
        m = d < 0.05
        if np.linalg.norm(v) < 0.1:
            out[n] = 1.0
        elif m.any():
            out[n] = pc[m].mean() / c_nn
    return out


def render(f, structure, crystal, radius, view, size=(2000, 1800)):
    import pyvista as pv
    from matplotlib import colormaps

    cmap = colormaps[figstyle.CORR_CMAP]
    to_rgb = lambda a: cmap(0.5 + 0.5 * np.clip(a / C_MAX, -1, 1))[:3]

    r, layer = cr_positions(structure, radius)
    alpha = correlations(f, r)

    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    is_ref = np.linalg.norm(r, axis=1) < 0.1
    for v, a, ref in zip(r, alpha, is_ref):
        colour = REF if ref else ("#DDDDDD" if np.isnan(a) else to_rgb(a))
        p.add_mesh(pv.Sphere(radius=RADIUS_CR, center=v, theta_resolution=32, phi_resolution=32),
                   color=colour, smooth_shading=True)
    d_nn = 3.433
    for L in LAYERS:  # honeycomb bonds within each layer
        q = r[layer == L]
        for i in range(len(q)):
            for j in range(i):
                if abs(np.linalg.norm(q[i] - q[j]) - d_nn) < 0.05:
                    p.add_mesh(pv.Line(q[i], q[j]).tube(radius=0.06), color=GREY)
    view = np.asarray(view, float)
    t = np.radians(MOMENT_ANGLE)
    across = np.array([np.cos(t), np.sin(t), 0.0])  # in the layer, bisecting two Cr-Cr bond directions
    for v, L in zip(r, layer):  # A-type order: in-plane moments, reversed from layer to layer
        s = 1.0 if L % 2 == 0 else -1.0
        direction = s * across
        start = v - 0.5 * ARROW * direction
        p.add_mesh(pv.Arrow(start=start, direction=direction, scale=ARROW, tip_length=0.3, tip_radius=0.09,
                            shaft_radius=0.03), color=ARROW_COLOUR)

    p.enable_parallel_projection()
    p.camera_position = [tuple(60 * view / np.linalg.norm(view)), (0.0, 0.0, 0.0), (0, 0, 1)]
    p.reset_camera()
    img = p.screenshot(transparent_background=False, return_img=True)
    p.close()

    for L in LAYERS:
        m = (layer == L) & ~is_ref
        print(f"layer {L:+d}: {m.sum()} Cr, C/C_nn {np.nanmin(alpha[m]):+.3f} .. {np.nanmax(alpha[m]):+.3f}"
              f" ({np.isnan(alpha[m]).sum()} outside the fitted range)")
    return img


def crop(img, pad=20):
    """The render without its white margin."""

    ink = np.any(img[..., :3] < 250, axis=2)
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return img[max(rows[0] - pad, 0):rows[-1] + pad, max(cols[0] - pad, 0):cols[-1] + pad]


def save_bare(img, out):
    """Cropped render only (no colour bar), for a panel of the paper figure that shares the figure's colour bar."""

    import matplotlib.pyplot as plt

    plt.imsave(out, crop(img))
    print(f"wrote {out}")


def frame(img, out, label=r"$C/C_\mathrm{nn}$"):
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
    cb = fig.colorbar(ScalarMappable(Normalize(-C_MAX, C_MAX), figstyle.CORR_CMAP), cax=cax)
    cb.set_label(label)
    figstyle.save(fig, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=PAPER)
    ap.add_argument("--radius", type=float, default=9.0, help="in-plane radius of the layers drawn (A)")
    ap.add_argument("--view", default="1,-0.55,0.32", help="direction towards the camera (Cartesian)")
    a = ap.parse_args()

    crystal = Crystal.from_cif(str(ROOT / "CrCl3.cif"))
    structure = Structure.from_crystal(crystal)
    f = np.load(OUT / f"crcl3_fit_{a.tag}.npz", allow_pickle=True)
    img = render(f, structure, crystal, a.radius, [float(v) for v in a.view.split(",")])
    frame(img, OUT / f"crcl3_illustration_{a.tag}.png")
    save_bare(img, OUT / f"crcl3_illustration_{a.tag}_bare.png")
