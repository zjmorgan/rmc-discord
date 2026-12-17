"""Real-space illustration of the refined carbonate correlations in Ba3Co2O6(CO3)0.7 (PyVista).

Reads the paper fit (results/co3_fit_<tag>.npz, from co3_figure.py) and draws, around one occupied C1 carbonate
group (the reference, black), every carbonate group of the same channel and of two of the six equivalent neighbouring channels (in the plane
of view; the data are 6/mmm, so all six carry the same correlations) within
|dz| <= Z_MAX, coloured by the refined occupancy correlation alpha = C / c(1 - c) with that group, on the colour scale
of the correlation panels. Arrows on the groups of the reference channel are the refined size effect along c
(displacement away from the reference when positive), magnified by ARROW_SCALE. The CoO6 chains lining the
reference channel can be drawn as grey Co atoms on their axes (--co).

The 3D scene is rendered off screen with PyVista and framed with a colour bar by matplotlib (figstyle), so the
labels match the other paper figures.

    python examples/co3_illustration.py [--tag ell30_10c_size_s30_b0.2t1.5] [--azimuth 30] [--elevation 15]
"""

import argparse
from pathlib import Path

import numpy as np

import figstyle

OUT = Path("results")
PAPER = "ell30_10c_size_s30_b0.2t1.5"
C_OCC = 0.817  # carbonate occupancy of the model
VAR = C_OCC * (1 - C_OCC)
A_LATTICE, C_LATTICE = 9.6789, 9.5988  # A
Z_MAX = 1.5 * C_LATTICE  # A, groups shown above and below the reference
ALPHA_MAX = 0.5  # colour scale limit, as in the correlation panels
ARROW_SCALE = 30.0  # size-effect arrows magnified
CO_SITES = {(0.0, 0.0): (0.134, 0.625), (2 / 3, 1 / 3): (0.376, 0.136)}  # Co chains: fractional xy -> z of Co
CHANNEL = (1 / 3, 2 / 3)
R_C, R_O, R_CO, R_BOND = 0.32, 0.45, 0.55, 0.12  # A, drawing radii
REF, GREY, ARROW = "#303030", "#B0B0B0", "#202020"  # reference group, Co, arrows
ARROW_OFFSET = 2.0  # A, arrows drawn beside the groups (to the right on screen)


def lattice_axes(r):
    """In-plane lattice vectors a1, a2 (120 deg) of the frame of the stored pair vectors."""
    inplane = r[(np.abs(r[:, 2]) < 0.01) & (np.abs(np.linalg.norm(r[:, :2], axis=1) - A_LATTICE) < 0.05)]
    a2 = inplane[np.argmax(inplane[:, 1])]  # along +y
    a1 = next(v for v in inplane if abs(np.dot(v, a2) / A_LATTICE**2 + 0.5) < 1e-3 and v[0] > 0)
    return a1, a2


def groups(f):
    """Carbonate groups around the reference C1: centre, alpha, size effect, type, oxygen offsets."""
    r, v, lab = f["occupancy_r"], f["occupancy_v"], f["occupancy_lab"]
    offsets = {}
    for t, o in (("C1", "O7"), ("C2", "O8")):
        k = (lab == f"{t}-{o}") & (np.linalg.norm(r, axis=1) < 2)
        offsets[t] = np.unique(np.round(r[k], 4), axis=0)
    rs, vs, ls = f["size_effect_r"], f["size_effect_v"], f["size_effect_lab"]
    se = {tuple(np.round(x, 2)): s for x, s, l in zip(rs, vs, ls) if l in ("C1-C1", "C1-C2")}
    rp = np.linalg.norm(r[:, :2], axis=1)
    keep = np.isin(lab, ("C1-C1", "C1-C2")) & (np.abs(r[:, 2]) <= Z_MAX + 0.01) & (
        (rp < 0.01) | ((np.abs(rp - A_LATTICE) < 0.05) & (np.abs(r[:, 0]) < 0.01)))  # the two neighbours along y
    out = []
    for x, c, l in zip(r[keep], v[keep], lab[keep]):
        t = l.split("-")[1]
        out.append(dict(r=x, alpha=c / VAR, size=se.get(tuple(np.round(x, 2)), 0.0), kind=t, ox=offsets[t],
                        ref=np.linalg.norm(x) < 0.01, chain=np.linalg.norm(x[:2]) < 0.01))
    return out


def render(f, azimuth, elevation, co=False, size=(1400, 1800)):
    import pyvista as pv
    from matplotlib import colormaps

    cmap = colormaps[figstyle.CORR_CMAP]
    to_rgb = lambda a: cmap(0.5 + 0.5 * np.clip(a / ALPHA_MAX, -1, 1))[:3]
    sphere = lambda r, c: pv.Sphere(radius=r, center=c, theta_resolution=24, phi_resolution=24)
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    p.enable_parallel_projection()
    p.camera_position = "yz"  # looking along x: the reference channel between its two neighbours along y
    p.camera.azimuth = azimuth
    p.camera.elevation = elevation
    view = np.array(p.camera.focal_point) - np.array(p.camera.position)
    right = np.cross(view, (0, 0, 1))
    right /= np.linalg.norm(right)

    for g in groups(f):
        col = REF if g["ref"] else to_rgb(g["alpha"])
        c = g["r"]
        p.add_mesh(sphere(R_C, c), color=col, smooth_shading=True)
        for o in g["ox"]:
            p.add_mesh(sphere(R_O, c + o), color=col, smooth_shading=True)
            p.add_mesh(pv.Line(c, c + o).tube(radius=R_BOND), color="#606060", smooth_shading=True)
        if g["chain"] and not g["ref"] and abs(g["size"]) * ARROW_SCALE > 0.2:
            d = np.array([0, 0, np.sign(c[2]) * g["size"] * ARROW_SCALE])  # positive: away from the reference
            p.add_mesh(pv.Arrow(start=c + ARROW_OFFSET * right - d / 2, direction=d, tip_length=0.3, tip_radius=0.15,
                                shaft_radius=0.05, scale="auto"), color=ARROW, smooth_shading=True)

    for y in (-A_LATTICE, 0.0, A_LATTICE):  # channel axes
        p.add_mesh(pv.Line((0, y, -Z_MAX - 1.5), (0, y, Z_MAX + 1.5)).tube(radius=0.04), color=GREY)

    if co:
        a1, a2 = lattice_axes(f["occupancy_r"])
        for (fx, fy), zs in CO_SITES.items():
            for i in range(-2, 3):
                for j in range(-2, 3):
                    xy = (fx - CHANNEL[0] + i) * a1 + (fy - CHANNEL[1] + j) * a2
                    if abs(np.linalg.norm(xy[:2]) - A_LATTICE / np.sqrt(3)) > 0.1:
                        continue
                    p.add_mesh(pv.Line((xy[0], xy[1], -Z_MAX - 1), (xy[0], xy[1], Z_MAX + 1)).tube(radius=0.05),
                               color=GREY, opacity=0.6)
                    for n in range(-3, 4):
                        for z in zs:
                            zz = (z - 0.5 + n) * C_LATTICE  # reference C1 at z = 1/2
                            if abs(zz) <= Z_MAX + 0.5:
                                p.add_mesh(sphere(R_CO, (xy[0], xy[1], zz)), color=GREY, smooth_shading=True)

    p.reset_camera()
    img = p.screenshot(transparent_background=False, return_img=True)
    p.close()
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
    width, frac = 3.0, 0.78
    figstyle.apply(width)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(width, width * frac * h / w))
    ax = fig.add_axes([0.0, 0.0, frac, 1.0])
    ax.imshow(img)
    ax.set_axis_off()
    cax = fig.add_axes([frac + 0.05, 0.4, 0.04, 0.3])
    cb = fig.colorbar(ScalarMappable(Normalize(-ALPHA_MAX, ALPHA_MAX), figstyle.CORR_CMAP), cax=cax)
    cb.set_label(r"$\alpha$")
    fig.text(frac + 0.03, 0.32, f"arrows:\nsize effect\n$\\times{ARROW_SCALE:g}$", va="top", fontsize="small")
    figstyle.save(fig, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=PAPER)
    ap.add_argument("--azimuth", type=float, default=0.0)
    ap.add_argument("--elevation", type=float, default=25.0)
    ap.add_argument("--co", action="store_true", help="draw the Co chains lining the reference channel")
    a = ap.parse_args()
    f = np.load(OUT / f"co3_fit_{a.tag}.npz", allow_pickle=True)
    img = render(f, a.azimuth, a.elevation, a.co)
    frame(img, OUT / f"co3_illustration_{a.tag}.png")
