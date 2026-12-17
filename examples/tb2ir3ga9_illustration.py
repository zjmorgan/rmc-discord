"""Real-space illustration of the Tb2Ir3Ga9 spin correlations against the ordered canted structure (PyVista).

Three Tb honeycomb layers (z = 1/4 and the layers at -1/4, 3/4) are drawn around one reference Tb (black). Every Tb is
coloured by the refined aa correlation with the reference, C_aa / |C_aa(nn)| (18 K - 75 K, from tb2ir3ga9_figure.py),
on the colour scale of the correlation panels. Arrows give the ordered structure below T_N = 12.5 K (Ye et al., PRB
103, 184413, 2021): magnetic space group Cm'cm', moments along a canted by 6.7 deg towards b. The primes follow from
the ferromagnetic b component (m_x and m_z primed, the c glide not), and the arrows are generated from the CIF
operators with that rule, not drawn by hand. Grey lines are the short (4.28 A) and long (4.38 A) honeycomb bonds.

    PYTHONPATH=src:examples python examples/tb2ir3ga9_illustration.py [--tag ...] [--radius 7.6] [--view 0.2,-1,0.24]
"""

import argparse
from pathlib import Path

import numpy as np

import figstyle
from crcl3_illustration import frame as _frame, save_bare
from rmc_discord.crystal.structure import Crystal
from rmc_discord.pairs import Structure

ROOT = Path.home() / "git/discordant-parsimony/local_data/Tb2Ir3Ga9"
OUT = Path("results")
PAPER = "tensor_free_18A_tk1.5_b0.2_d0.25_q0_s0.1"
SITE = "Tb3"
C_MAX = 1.0
CANT = 6.7  # deg, towards b (Ye et al. 2021)
RADIUS_TB = 0.6  # A, drawing radius
ARROW = 3.0  # A
BONDS = (4.28, 4.38)  # A, honeycomb bonds (room temperature values; matched within 0.1 A)
LAYERS = (0, 1)  # half cells along c: the reference layer and the one above (the one below is its mirror image, m_z)
REF, GREY, ARROW_COLOUR = "#303030", "#A0A0A0", "#505050"


def primed(R):
    """Cm'cm' (Cmcm, FM along b): m_x, m_z, 2_x, 2_z carry time reversal; 1, -1, 2_y and the c glide do not."""

    return R[0, 0] * R[2, 2] < 0


def moments(structure, sites):
    """Ordered moment direction of each Tb3 site (unit vectors, Cartesian, x || a) from Cm'cm'."""

    x0 = sites[0]
    t = np.radians(CANT)
    m0 = np.array([np.cos(t), np.sin(t), 0.0])  # crystal axes = Cartesian axes (orthorhombic, A diagonal)
    out = np.full((len(sites), 3), np.nan)
    for R, tr in structure.operators:
        y = (R @ x0 + tr) % 1.0
        k = np.flatnonzero(np.all(np.abs(((sites - y) + 0.5) % 1.0 - 0.5) < 1e-4, axis=1))
        if len(k):
            m = np.linalg.det(R) * (R @ m0)  # axial vector
            m = -m if primed(R) else m
            if np.isnan(out[k[0], 0]):
                out[k[0]] = m
            elif not np.allclose(out[k[0]], m):
                raise ValueError("inconsistent moments: the magnetic space group does not fit this setting")
    return out


def render(f, structure, radius, view, size=(2000, 1800)):
    import pyvista as pv
    from matplotlib import colormaps

    cmap = colormaps[figstyle.CORR_CMAP]
    to_rgb = lambda a: cmap(0.5 + 0.5 * np.clip(a / C_MAX, -1, 1))[:3]

    sites = structure.sites()
    tb = sites.x[sites.label == SITE]  # site indices of the tensor table
    m = moments(structure, tb)
    A = structure.A

    r, T, ti, tj = f["tensor_r"], f["tensor"], f["tensor_i"], f["tensor_j"]
    ref = 0
    sel = ti == ref
    r, T, tj = r[sel], T[sel], tj[sel]
    # check that the stored vectors are x_j + R - x_i
    frac = np.linalg.solve(A, r.T).T + tb[ref] - tb[tj]
    assert np.allclose(frac, np.round(frac), atol=1e-3), "pair vectors do not match the Tb3 site order"
    dist = np.linalg.norm(r, axis=1)
    nn = np.abs(dist - dist[dist > 0.1].min()) < 0.01
    scale = abs(T[nn, 0, 0].mean())
    half = A[2, 2] / 2
    layer = np.round(r[:, 2] / half).astype(int)
    keep = np.isin(layer, LAYERS) & (np.hypot(r[:, 0], r[:, 1]) <= radius)
    keep |= dist < 0.1
    r, T, tj, layer = r[keep], T[keep], tj[keep], layer[keep]
    caa = T[:, 0, 0] / scale

    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    is_ref = np.linalg.norm(r, axis=1) < 0.1
    for v, a, isr in zip(r, caa, is_ref):
        p.add_mesh(pv.Sphere(radius=RADIUS_TB, center=v, theta_resolution=32, phi_resolution=32),
                   color=REF if isr else to_rgb(a), smooth_shading=True)
    for L in LAYERS:
        q = r[layer == L]
        for i in range(len(q)):
            for j in range(i):
                d = np.linalg.norm(q[i] - q[j])
                if min(abs(d - b) for b in BONDS) < 0.1:
                    p.add_mesh(pv.Line(q[i], q[j]).tube(radius=0.06), color=GREY)
    for v, j in zip(r, tj):
        d = m[j]
        p.add_mesh(pv.Arrow(start=v - 0.5 * ARROW * d, direction=d, scale=ARROW, tip_length=0.3, tip_radius=0.09,
                            shaft_radius=0.03), color=ARROW_COLOUR)

    p.enable_parallel_projection()
    view = np.asarray(view, float)
    p.camera_position = [tuple(80 * view / np.linalg.norm(view)), (0.0, 0.0, 0.0), (0, 0, 1)]
    p.reset_camera()
    img = p.screenshot(transparent_background=False, return_img=True)
    p.close()

    # agreement of the refined signs with the ordered structure, shell by shell
    order = np.sign(m[tj] @ m[ref])
    print(" dist   layer  C_aa/|C_nn|  order  agree")
    for D in sorted(set(np.round(np.linalg.norm(r, axis=1), 2)))[1:12]:
        s = np.round(np.linalg.norm(r, axis=1), 2) == D
        print(f"{D:6.2f}  {layer[s][0]:+d}   {caa[s].mean():+7.3f}     {order[s].mean():+5.2f}  "
              f"{'yes' if np.sign(caa[s].mean()) == np.sign(order[s].mean()) else 'NO'}")
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=PAPER)
    ap.add_argument("--radius", type=float, default=7.6, help="in-plane radius of the layers drawn (A)")
    ap.add_argument("--view", default="0.2,-1,0.24", help="direction towards the camera (Cartesian)")
    a = ap.parse_args()

    import crcl3_illustration

    crcl3_illustration.C_MAX = C_MAX
    structure = Structure.from_crystal(Crystal.from_cif(str(ROOT / "Tb2Ir3Ga9.cif")))
    f = np.load(OUT / f"tb2ir3ga9_fit_{a.tag}.npz", allow_pickle=True)
    img = render(f, structure, a.radius, [float(v) for v in a.view.split(",")])
    _frame(img, OUT / f"tb2ir3ga9_illustration_{a.tag}.png", label=r"$C_{aa}/|C_{aa}^\mathrm{nn}|$")
    save_bare(img, OUT / f"tb2ir3ga9_illustration_{a.tag}_bare.png")
