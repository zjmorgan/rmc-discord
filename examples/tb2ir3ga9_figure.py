"""Tb2Ir3Ga9 paper figure: anisotropic Tb spin correlations from 18 K - 75 K (CORELLI).

Two stages, so the plot can be tuned without refitting:

    python tb2ir3ga9_figure.py fit  [--r 8,12,16]   # refine, write results/tb2ir3ga9_fit_<r>A<tag>.npz
    python tb2ir3ga9_figure.py plot [--r 12]        # read the npz, write the figure

Symmetric spin tensors <S_i S_j^T> on the Tb honeycomb (Cmcm, Tb on 8g)
are refined against the unsymmetrized difference volume 18 K - 75 K, just
above the ordering transition. The crystal is pseudo-hexagonal (a ~ sqrt(3) b)
and twinned by 120 degree rotations about c; the model is averaged over the
three domains with fractions from the 75 K Bragg intensities. The Tb
single-ion (crystal-field) anisotropy changes between the two temperatures,
so the self tensors are kept as free coefficients (``free_self``): their
anisotropic form factor tr V - Q.V.Q does not cancel in the difference and a
radial background cannot absorb it. The pair range r_max is chosen by
held-out chi^2.
"""

import argparse
import time
from pathlib import Path

import numpy as np

import figstyle

from rmc_discord.crystal.structure import Crystal
from rmc_discord.data import volume as vol
from rmc_discord.pairs import Structure
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.twins import parse_operator
from rmc_discord.pairs.workflow import ModelSpec, PairModel

ROOT = Path.home() / "git/discordant-parsimony/local_data/Tb2Ir3Ga9"
OUT = Path("results")
BRAGG_RADIUS = 0.2  # 1/A (c* = 0.66 1/A)
Q_RANGE = (0.0, np.inf)  # 1/A, all the data
HELD_OUT = 0.5
OUTLIER = 1.5  # Tukey's fences within each Bragg sphere, from I(75 K) and from the difference
DIFF_RADIUS = 0.25  # 1/A, sphere of the difference fences: over/under-subtracted peaks (|z| > 5 to 0.2 1/A)
SMOOTH = 0.1  # smoothness weight lambda under the punched bins (0: off)
SMOOTH_LENGTH = BRAGG_RADIUS  # 1/A, sets the units of lambda
SMOOTH_DELTA = 0.4 * BRAGG_RADIUS  # 1/A, central-difference step
K_HALF = 0.2  # r.l.u., the (h,0,l) panel averages the 5 layers |k| <= 0.2
R_MAX = 18.0  # held-out chi2/N 2.305, 2.054, 2.043, 2.037, 2.030, 2.030 at 6, 9, 12, 15, 18, 22 A
FRACTIONS = (0.14, 0.12, 0.74)  # 0, 120, 240 degrees about c; NNLS on 1062 Bragg peaks at 75 K
MOMENTS = {"Tb3+": 9.72}  # g_J sqrt(J(J+1)), J = 6
G = {"Tb3+": 1.5}
TAG = f"_tk{OUTLIER:g}_b{BRAGG_RADIUS:g}_d{DIFF_RADIUS:g}_q{Q_RANGE[0]:g}"
npz_path = lambda r, model="tensor_free", lam=None: OUT / (f"tb2ir3ga9_fit_{model}_{r:g}A{TAG}"
                                                           f"_s{SMOOTH if lam is None else lam:g}.npz")


def load(T):
    data, norm = (vol.load(next(ROOT.glob(f"Tb2Ir3Ga9_{T}_*_{t}.nxs"))) for t in ("data", "norm"))
    return data / norm


def setup():
    crystal = Crystal.from_cif(str(ROOT / "Tb2Ir3Ga9.cif"))
    structure = Structure.from_crystal(crystal)
    twins = [(parse_operator(f"{angle} [0,0,1]", structure) if angle else np.eye(3), f)
             for angle, f in zip((0, 120, 240), FRACTIONS)]
    return crystal, structure, twins


def punched(volume, structure, reference, twins):
    """
    Bragg mask on the volume grid: Tukey's fences from the reference I(75 K) within BRAGG_RADIUS,
    and from the difference itself within DIFF_RADIUS, which catches the peaks that do not subtract
    (lattice contraction, extinction and Debye-Waller changes between the temperatures).
    """

    from rmc_discord.pairs.selection import bragg_mask

    valid = np.isfinite(volume.signal) & np.isfinite(volume.variance) & (volume.variance > 0)
    index = np.argwhere(valid)
    h = volume.hkl(index)
    Q = np.linalg.norm(structure.Q(h), axis=1)
    keep = (Q >= Q_RANGE[0]) & (Q <= Q_RANGE[1])
    near = np.zeros(len(h), bool)
    near[keep] = bragg_mask(h[keep], structure, BRAGG_RADIUS, domains=[R for R, _ in twins],
                            values=reference.signal[valid][keep], outlier=OUTLIER)
    near[keep] |= bragg_mask(h[keep], structure, DIFF_RADIUS, domains=[R for R, _ in twins],
                             values=volume.signal[valid][keep], outlier=OUTLIER)
    out = np.zeros(volume.signal.shape, bool)
    out[tuple(index[near].T)] = True
    return out


def pair_tensors(model, result):
    """Cartesian spin tensors <S_i S_j^T> (and their esds) of every pair of the tensor channel, with their vectors (A)."""

    from rmc_discord.pairs.symmetry import coefficient_slots

    for block, start in zip(model.blocks, result.offsets):
        if block.name == "spin" and block.kind == "tensor":
            c = result.refinement.c[start : start + block.n]
            index, value = coefficient_slots(block.fields, len(block.orbits), (3, 3))
            coef = np.where(index >= 0, c[np.maximum(index, 0)], 0.0)
            T = np.einsum("ps,psab->pab", coef, value)
            keep = np.flatnonzero(np.any(index >= 0, axis=1))
            cov = result.refinement.cov[start : start + block.n, start : start + block.n]
            E = np.zeros_like(T)
            for p in keep:  # component variances J cov J^T, J the slot values of the pair
                s = index[p] >= 0
                J = value[p, s].reshape(s.sum(), 9)
                C = cov[np.ix_(index[p, s], index[p, s])]
                E[p] = np.sqrt(np.maximum(np.einsum("sk,st,tk->k", J, C, J), 0)).reshape(3, 3)
            o = block.orbits
            return (o.d @ model.structure.A.T)[keep], T[keep], E[keep], o.i[keep], o.j[keep]
    return None


def fit(r_values, magnetic="tensor", free_self=True, smooth=(SMOOTH,)):
    _, structure, twins = setup()
    v18, v75 = load("18K"), load("75K")
    diff = v18 - v75
    mask = punched(diff, structure, v75, twins)
    diff.signal[mask], diff.variance[mask] = np.nan, np.nan  # the punch, applied before sampling
    print(f"{mask.sum()} bins punched by the reference and difference fences", flush=True)
    # independent punched bins for the smoothness rows: the model passes smoothly under the holes
    from rmc_discord.pairs.selection import canonical, laue_operators

    hm = np.unique(canonical(diff.hkl(np.argwhere(mask)), structure, operators=laue_operators(structure)), axis=0)
    print(f"{len(hm)} independent punched bins for the smoothness rows", flush=True)
    t0 = time.time()
    obs = from_volume(diff, structure, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, bragg_reference=v75,
                      q_range=Q_RANGE, merge="mean", twins=twins, held_out=HELD_OUT, seed=0)
    print(f"{obs.info['bragg']} Bragg bins punched", flush=True)
    print(f"{obs.info['bins']} measured bins -> {len(obs)} merged ({obs.held.sum()} held out); "
          f"{time.time() - t0:.0f} s", flush=True)

    # the (h,0,l) plane, averaged over the layers |k| <= K_HALF for statistics (volume axes h, l, k)
    c = v18.centers
    layers = np.flatnonzero(np.abs(c[2]) <= K_HALF + 1e-6)
    A, B = np.meshgrid(c[0], c[1], indexing="ij")
    hk = [np.stack([A.ravel(), B.ravel(), np.full(A.size, c[2][i])], 1) @ v18.W.T for i in layers]
    with np.errstate(invalid="ignore"):
        plane = dict(obs_0=np.nanmean(diff.signal[:, :, layers], axis=2), bragg_0=mask[:, :, layers].any(axis=2),
                     k_layers=c[2][layers])

    OUT.mkdir(exist_ok=True)
    sigma_med = np.median(obs.sigma[~obs.held])
    for r_max, lam in [(r, x) for r in r_values for x in smooth]:
        t = time.time()
        spec = ModelSpec(active=[], r_max=r_max, magnetic=magnetic, magnetic_sites=["Tb3"], ions={"Tb3": "Tb3+"},
                         moments=MOMENTS, g=G, difference=True, free_self=free_self)
        model = PairModel(structure, spec)
        pen = dict(h=hm, delta=SMOOTH_DELTA, sigma=sigma_med / (lam * SMOOTH_LENGTH**2)) if lam else None
        result = model.fit(obs, background="radial", spacing=0.9, ridge=1e-6, smooth=pen)
        print(f"\nr_max {r_max:g} A, lambda {lam:g}: {model.n_coefficients} coefficients ({model.n_free} free), train chi2/N "
              f"{result.chi2_train:.3f}, held-out chi2/N {result.chi2_test:.3f} ({time.time() - t:.0f} s)", flush=True)
        save = dict(l=c[1], h=c[0], r_max=r_max, chi2_train=result.chi2_train, chi2_test=result.chi2_test,
                    n_coefficients=model.n_coefficients)
        save["calc_0"] = np.mean([model.predict(result, h, widths=v18.widths, projection=v18.W) for h in hk],
                                 axis=0).reshape(A.shape)
        save.update(plane)
        tables = model.tables(result, {"Tb3": "Tb"})
        for name, table in tables.items():
            print(f"  [{name}] {len(table.labels)} rows")
        table = tables["spin"]
        try:
            sh = table.shells()
            order = np.argsort(sh["distance"])
            for k in order[:12]:
                print(f"  {sh['label'][k]:12s} {sh['distance'][k]:7.3f} A  C {sh['value'][k]:10.4g} "
                      f"+- {sh['error'][k]:.2g}")
        except Exception as e:  # tensor tables may not reduce to shells
            print("  shells:", e)
        save.update(pair_r=np.asarray(table.r), pair_v=np.asarray(table.value), pair_e=np.asarray(table.error),
                    pair_lab=np.array(table.labels))
        tensors = pair_tensors(model, result)
        if tensors is not None:
            rt, T, E, ti, tj = tensors
            save.update(tensor_r=rt, tensor=T, tensor_e=E, tensor_i=ti, tensor_j=tj)
            d = np.linalg.norm(rt, axis=1)
            for dist in np.unique(np.round(d, 2))[:8]:
                k = np.flatnonzero(np.isclose(d, dist, atol=0.006))
                print(f"  {dist:6.3f} A x{len(k):3d}  diag(a,b,c) {np.round(1e7 * T[k].mean(0).diagonal(), 3)} "
                      f"+- {np.round(1e7 * E[k].mean(0).diagonal(), 3)} 1e-7")
        name = (magnetic + ("_free" if free_self else "_fixed")) if magnetic == "tensor" else magnetic
        np.savez_compressed(npz_path(r_max, name, lam), **save)
        print(f"wrote {npz_path(r_max, name, lam)}", flush=True)


VMAX = 15.0  # 1e-3 arb. unit, top of the intensity colour scale (the layer average lowers the narrow rods)
MAP_LIM = 16.0  # A, half-width of the honeycomb map
ARROW_LENGTH = 3.0  # A, ordered-moment arrows of panel (c)
ORDER_REACH = (7.6, 6.0)  # A, in-plane reach of the reference layer and of the next layer in panel (c)
D_MAX = 16.0  # A, range of the component panel
ERR_MAX = 1.0  # skip components with esd above this fraction of |C_aa(nn)| (twin-degenerate)


def order_panel(ax, f, structure, norm):
    """(c) The reference layer (solid) and the next layer up (dashed, Delta z = c/2) around one Tb (black), viewed down
    c and coloured by the refined C_aa / |C_aa^nn| (the colour scale of (b)), with the ordered moments below T_N as
    arrows (Ye et al. 2021; Cm'cm', along a canted by 6.7 deg towards b; generated from the CIF operators)."""

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator

    from tb2ir3ga9_illustration import SITE, moments

    sites = structure.sites()
    m = moments(structure, sites.x[sites.label == SITE])
    r, T, ti, tj = f["tensor_r"], f["tensor"], f["tensor_i"], f["tensor_j"]
    sel = ti == 0
    r, T, tj = r[sel], T[sel], tj[sel]
    d = np.linalg.norm(r, axis=1)
    scale = abs(T[np.abs(d - d[d > 0.1].min()) < 0.01, 0, 0].mean())
    a_len, b_len, c_len = structure.cell[:3]
    rho = np.hypot(r[:, 0], r[:, 1])
    lay0 = (np.abs(r[:, 2]) < 0.1) & (rho <= ORDER_REACH[0])
    lay1 = (np.abs(r[:, 2] - c_len / 2) < 0.1) & (rho <= ORDER_REACH[1])
    lu = np.array([a_len, b_len])
    for keep, ls in ((lay0, "-"), (lay1, "--")):  # honeycomb bonds of each layer
        q = r[keep, :2]
        for i in range(len(q)):
            for j in range(i):
                if abs(np.linalg.norm(q[i] - q[j]) - 4.33) < 0.1:
                    ax.plot(*(np.c_[q[i], q[j]] / lu[:, None]), color="0.6", lw=0.8, ls=ls, zorder=0)
    for keep, size, ls in ((lay1, 110, "--"), (lay0, 160, "-")):
        cc = np.clip(T[keep, 0, 0] / scale, -1, 1)
        ref = d[keep] < 0.1
        ax.scatter(r[keep][~ref, 0] / a_len, r[keep][~ref, 1] / b_len, c=cc[~ref], cmap="bwr", norm=norm, s=size,
                   edgecolors="k", lw=0.8, linestyles=ls, zorder=1 if ls == "--" else 2)
    ax.scatter([0], [0], s=160, color="k", zorder=2)
    both = lay0 | lay1
    p, mm = r[both, :2], m[tj[both], :2] * ARROW_LENGTH
    ax.quiver((p[:, 0] - mm[:, 0] / 2) / a_len, (p[:, 1] - mm[:, 1] / 2) / b_len, mm[:, 0] / a_len, mm[:, 1] / b_len,
              angles="xy", scale_units="xy", scale=1, color="k", width=0.012, headwidth=3.2, headlength=3.6,
              headaxislength=3.2, zorder=3)
    lim = ORDER_REACH[0] + 1.2
    ax.set(xlim=(-lim / a_len, lim / a_len), ylim=(-lim / b_len, lim / b_len), xlabel=r"$[\Delta x,0,0]$ (l.u.)",
           ylabel=r"$[0,\Delta y,0]$ (l.u.)")
    ax.set_aspect(b_len / a_len)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    handles = [Line2D([], [], marker="o", ls="-", color="0.6", mfc="w", mec="k", ms=9, label=r"$\Delta z = 0$"),
               Line2D([], [], marker="o", ls="--", color="0.6", mfc="w", mec="k", ms=7, label=r"$\Delta z = c/2$")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handletextpad=0.3,
              columnspacing=0.8)
    order = np.sign(m[tj, 0] * m[0, 0])
    print("order panel: C_aa sign vs ordered a component, layer 0:",
          np.c_[np.round(d[lay0], 2), np.round(T[lay0, 0, 0] / scale, 2), order[lay0]].tolist())


def plot(r_max):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(npz_path(r_max))
    _, structure, _ = setup()
    a_len, b_len, c_len = structure.cell[:3]
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)
    hh, ll = f["h"], f["l"]
    H, L = np.meshgrid(hh, ll, indexing="ij")

    # one row: (a) data, (b) C_aa map, (c) the ordered structure on two layers, (d) components vs distance
    figstyle.apply(22)
    fig = plt.figure(figsize=(22, 6.2))
    a = fig.add_axes([0.03, 0.14, 0.17, 0.78])
    calc = 1e3 * f["calc_0"]
    obs = 1e3 * f["obs_0"]
    obs = np.where(f["bragg_0"], np.nan, obs)  # punched in any layer; the model is shown complete
    norm = Normalize(0, VMAX, clip=True)
    below = L / ll[-1] < -H / hh[-1]  # calculated lower left, observed upper right (corner-to-corner diagonal)
    a.pcolormesh(hh, ll, np.where(below, calc, np.nan).T, norm=norm, cmap="viridis", shading="nearest")
    im = a.pcolormesh(hh, ll, np.where(below, np.nan, obs).T, norm=norm, cmap="viridis", shading="nearest")
    a.plot([hh[0], hh[-1]], [ll[-1], ll[0]], color="w", lw=0.8, ls="--")
    a.set(xlim=(hh[0], hh[-1]), ylim=(ll[0], ll[-1]), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,0,l]$ (r.l.u.)")
    a.set_aspect(a_len / c_len)  # equal lengths in Q: one l unit is 2 pi / c, one h unit 2 pi / a
    a.xaxis.set_minor_locator(AutoMinorLocator())
    a.yaxis.set_minor_locator(AutoMinorLocator())
    a.text(0.03, 0.015, r"$\Delta I_\mathrm{calc}$", transform=a.transAxes, ha="left", va="bottom", fontsize="medium", bbox=box)
    a.text(0.97, 0.985, r"$\Delta I_\mathrm{obs}$", transform=a.transAxes, ha="right", va="top", fontsize="medium", bbox=box)
    cb = fig.colorbar(im, ax=a, shrink=0.8, label=r"$\Delta I = I_{18\,\mathrm{K}} - I_{75\,\mathrm{K}}$ (arb. unit)")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # real space: pair tensors normalized by the nearest-neighbour C_aa
    r, T, E = f["tensor_r"], f["tensor"], f["tensor_e"]
    d = np.linalg.norm(r, axis=1)
    nn = np.argmin(np.where(d > 0.1, d, np.inf))
    scale = abs(T[nn, 0, 0])
    T, E = T / scale, E / scale
    cn = Normalize(-1, 1)

    # (c) the honeycomb layer through the origin site (dz = 0): C_aa at each pair vector
    c = fig.add_axes([0.305, 0.14, 0.19, 0.78])
    # all pairs of the layer, averaged per vector: the correlation function C(r) = C(-r), centrosymmetric even
    # though one Tb (site symmetry m) sees its honeycomb neighbours at r and the other sublattice at -r
    layer = (np.abs(r[:, 2]) < 0.1) & (d > 0.1) & (np.abs(r[:, :2]) <= MAP_LIM + 0.1).all(1)
    key, inv = np.unique(np.round(r[layer, :2], 3), axis=0, return_inverse=True)
    caa = np.bincount(inv.ravel(), weights=T[layer, 0, 0]) / np.bincount(inv.ravel())
    lu = np.array([a_len, b_len])
    pts = np.vstack([[0, 0], key])  # bonds between vectors at the nearest-neighbour distance
    for p0 in pts:
        dd = np.linalg.norm(pts - p0, axis=1)
        for p1 in pts[(dd > 4.0) & (dd < 4.5)]:
            c.plot(*(np.c_[p0, p1] / lu[:, None]), color="0.75", lw=0.6, zorder=0)
    sc = c.scatter(key[:, 0] / a_len, key[:, 1] / b_len, c=np.clip(caa, -1, 1), cmap="bwr", norm=cn, s=110,
                   edgecolors="k", lw=0.6, zorder=2)
    c.scatter([0], [0], marker="*", s=220, color="k", zorder=3)
    c.set(xlim=(-MAP_LIM / a_len, MAP_LIM / a_len), ylim=(-MAP_LIM / b_len, MAP_LIM / b_len),
          xlabel=r"$[\Delta x,0,0]$ (l.u.)", ylabel=r"$[0,\Delta y,0]$ (l.u.)")
    c.set_aspect(b_len / a_len)  # true lengths: one l.u. along y is b, along x is a
    c.xaxis.set_minor_locator(AutoMinorLocator())
    c.yaxis.set_minor_locator(AutoMinorLocator())
    c.set_title(r"$\Delta z = 0$")
    cb = fig.colorbar(sc, ax=c, shrink=0.85, label=r"$C_{aa} / |C_{aa}^\mathrm{nn}|$")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # (d) diagonal components vs distance, in-plane (filled) and interlayer (open)
    e = fig.add_axes([0.85, 0.14, 0.14, 0.78])
    key = np.round(np.c_[d, np.abs(r[:, 2])], 2)
    _, first = np.unique(key, axis=0, return_index=True)
    first = first[(d[first] > 0.1) & (d[first] <= D_MAX)]
    colors = {0: "C3", 1: "C2", 2: "C0"}  # a, b, c: red, green, blue
    for k, comp in enumerate("abc"):
        for inplane in (True, False):
            sel = first[(np.abs(r[first, 2]) < 0.1) == inplane]
            sel = sel[E[sel, k, k] < ERR_MAX]
            off = (k - 1) * 0.08
            e.errorbar(d[sel] + off, T[sel, k, k], E[sel, k, k], fmt="o" if inplane else "s", ms=5, color=colors[k],
                       mfc=colors[k] if inplane else "w", lw=0.8, capsize=0)
    e.axhline(0, color="k", lw=0.6)
    e.set(xlim=(3.5, D_MAX), xlabel=r"$|\boldsymbol{r}|$ (Å)", ylabel=r"$C_{\alpha\alpha} / |C_{aa}^\mathrm{nn}|$")
    e.xaxis.set_minor_locator(AutoMinorLocator())
    e.yaxis.set_minor_locator(AutoMinorLocator())
    handles = [Line2D([], [], marker="o", ls="", color=colors[k], label=f"${x}{x}$") for k, x in enumerate("abc")]
    handles += [Line2D([], [], marker="o", ls="", color="0.4", label=r"$\Delta z = 0$"),
                Line2D([], [], marker="s", ls="", color="0.4", mfc="w", label=r"$\Delta z \neq 0$")]
    e.legend(handles=handles, loc="lower right", ncol=1, handletextpad=0.2, borderaxespad=0.6)
    g = fig.add_axes([0.625, 0.14, 0.15, 0.78])
    order_panel(g, f, structure, cn)

    # panel labels on one line, above the tallest panel
    for x in (a, c, e, g):
        x.apply_aspect()
    top = max(x.get_position().y1 for x in (a, c, e, g)) + 0.035
    for x in (g,):
        x.apply_aspect()
    for x, lab, dx in ((a, "a", 0.03), (c, "b", 0.035), (g, "c", 0.035), (e, "d", 0.035)):
        fig.text(x.get_position().x0 - dx, top, f"({lab})", ha="left", va="bottom", fontsize="large")

    out = OUT / f"tb2ir3ga9_figure_{r_max:g}A{TAG}_s{SMOOTH:g}.png"
    figstyle.save(fig, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot"])
    p.add_argument("--r", default=f"{R_MAX:g}")
    p.add_argument("--magnetic", default="tensor")
    p.add_argument("--fixed-self", action="store_true")
    p.add_argument("--smooth", default=f"{SMOOTH:g}")
    a = p.parse_args()
    rs = [float(x) for x in a.r.split(",")]
    if a.stage == "fit":
        fit(rs, a.magnetic, not a.fixed_self, [float(x) for x in a.smooth.split(",")])
    else:
        for r in rs:
            plot(r)
