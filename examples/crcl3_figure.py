"""CrCl3 paper figure: magnetic pair correlations from 18 K - 100 K (CORELLI).

Two stages, so the plot can be tuned without refitting:

    python crcl3_figure.py fit  [--ranges 20x6,30x6,30x12]   # refine, write results/crcl3_fit_<R>x<Rc>.npz
    python crcl3_figure.py plot [--range 30x6]               # read the npz, write the figure

Isotropic spin correlations C = <S_i . S_j> of the Cr3+ honeycomb are
refined against the difference volume 18 K - 100 K. The paramagnetic self
term, the nuclear Bragg peaks and the nuclear stacking diffuse are the
same at both temperatures and cancel, so self orbits are left out (the
correlations are on the scale of the data) and a radial background
absorbs the smooth remainder. The pair range is an ellipsoid with reach R
in the layer and Rc along c (``RxRc`` in Angstrom); held-out chi^2 picks
it. Obverse and reverse R stacking twins are averaged with equal weight.

The figure compares I(100 K) + model difference (left half of the (h,h,l)
plane) with the measured I(18 K) (right half), the in-layer correlations
C(dx, dy) and, inset, the correlations between layers.
"""

import argparse
from pathlib import Path

import numpy as np

import figstyle

from rmc_discord.crystal.structure import Crystal
from rmc_discord.data import volume as vol
from rmc_discord.pairs import Structure
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.workflow import ModelSpec, PairModel

ROOT = Path.home() / "git/discordant-parsimony/local_data/CrCl3"
OUT = Path("results")
BRAGG_RADIUS = 0.3  # 1/A: the (h,h,3n) peaks have long tails (Tukey fences from I(100 K) keep the rods)
Q_RANGE = (0.35, 5.0)  # 1/A; below 0.35 the direct beam leaks into the difference near the origin
HELD_OUT = 0.5
EXTRA = ("-x, -y, z",)  # obverse/reverse twin law (2-fold about c)
TWINS = [(np.eye(3), 0.61), (np.diag([-1.0, -1.0, 1.0]), 0.39)]  # obverse/reverse from 40 Bragg pairs at 100 K
OUTLIER = 1.5  # Tukey's fences within each Bragg sphere (None: punch the whole sphere)
FENCE_100K = True  # fences from I(100 K) rather than the difference (whose rods are themselves outliers)
RANGE = "45x18c36"
DIFF_CLIP = 99.5  # percentile of the model difference at the top of the difference colour scale
CLIP = 98  # percentile of I(18 K) at the top of the panel (a) colour scale
SMOOTH = 0.01  # smoothness weight lambda under the Bragg holes, along c* (0: off; flattens the interlayer terms above ~0.03)
SMOOTH_AXES = (0.0, 0.0, 1.0)  # curvature penalized along z || c* only: the rods are sharp in-plane, smooth along l
SMOOTH_TAG = "z" if SMOOTH_AXES == (0.0, 0.0, 1.0) else ""
SMOOTH_LENGTH = BRAGG_RADIUS  # 1/A, sets the units of lambda
SMOOTH_DELTA = 0.4 * BRAGG_RADIUS  # 1/A, central-difference step (as 0.125/0.31 r.l.u. for Tb5Ru6Sn18)
TAG = f"_f{round(100 * TWINS[0][1])}" + (f"_tk{OUTLIER:g}" if OUTLIER else "")
npz_path = lambda rng, lam=0.0: OUT / f"crcl3_fit_{rng}{TAG}{f'_s{lam:g}{SMOOTH_TAG}' if lam else ''}.npz"


def load(T):
    f = lambda t: next(ROOT.glob(f"CrCl3_{T}_*_{t}.nxs"))
    return vol.load(f("data")) / vol.load(f("norm"))


DISC = 30.0  # A, in-plane disc of the layer sums (about 3 xi)
CYL_RADIUS = 6.0  # A, lateral reach of the pairs along c ("c<length>" suffix of a range)


def parse(rng):
    """``RxRc`` or ``RxRc c<L>``: ellipsoid, plus pairs within CYL_RADIUS of the c axis up to L."""

    base, _, cyl = rng.partition("c")
    R, Rc = (float(v) for v in base.split("x"))
    return R, Rc, (float(cyl) if cyl else None)


def fit(ranges, smooth=(SMOOTH,)):
    crystal = Crystal.from_cif(str(ROOT / "CrCl3.cif"))
    structure = Structure.from_crystal(crystal)
    v18, v100 = load("18K"), load("100K")
    diff = v18 - v100
    # unequal domains: merge by the -3 Laue group only, the model averages the domains with TWINS
    ref = v100 if FENCE_100K else None  # Bragg outliers judged on I(100 K): peaks and tails, little rod
    obs = from_volume(diff, structure, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, bragg_reference=ref,
                      q_range=Q_RANGE,
                      merge="mean", twins=TWINS, held_out=HELD_OUT, seed=0)
    print(f"{obs.info['bragg']} Bragg bins punched", flush=True)
    print(f"{obs.info['bins']} measured bins -> {len(obs)} merged ({obs.held.sum()} held out)", flush=True)
    # independent Bragg-masked bins (asymmetric unit of the twinned Laue group) for the smoothness rows
    from rmc_discord.pairs.selection import canonical, laue_operators

    hm = obs.info["masked"]["bragg"]
    hm = np.unique(canonical(hm, structure, operators=laue_operators(structure)), axis=0)
    sigma_med = np.median(obs.sigma[~obs.held])
    print(f"{len(hm)} independent Bragg-masked bins for the smoothness rows", flush=True)

    # the (h,h,l) plane through the middle of the slab
    c = v18.centers
    ip = np.argmin(np.abs(c[2]))
    U, L = np.meshgrid(c[0], c[1], indexing="ij")
    w = np.stack([U.ravel(), L.ravel(), np.full(U.size, c[2][ip])], 1)
    h = w @ v18.W.T
    plane = dict(u=c[0], l=c[1], obs18=v18.signal[:, :, ip], obs100=v100.signal[:, :, ip],
                 sig18=np.sqrt(v18.variance[:, :, ip]), bragg=punched(diff, structure, ref)[:, :, ip])

    OUT.mkdir(exist_ok=True)
    for rng, lam in [(r, x) for r in ranges for x in smooth]:
        R, Rc, L_cyl = parse(rng)
        spec = ModelSpec(active=[], r_max=(R, R, Rc), magnetic="isotropic", magnetic_sites=["Cr0"],
                         ions={"Cr0": "Cr3+"}, moments={"Cr3+": 3.0}, difference=True,
                         cylinder=((0, 0, 1), CYL_RADIUS, L_cyl) if L_cyl else None)
        model = PairModel(structure, spec)
        pen = (dict(h=hm, delta=SMOOTH_DELTA, sigma=sigma_med / (lam * SMOOTH_LENGTH**2), axes=SMOOTH_AXES)
               if lam else None)
        result = model.fit(obs, background="radial", spacing=0.5, ridge=1e-6, smooth=pen)
        print(f"\n{rng} lambda {lam:g}: {model.n_coefficients} orbits ({model.n_free} free), train chi2/N {result.chi2_train:.3f}, "
              f"held-out chi2/N {result.chi2_test:.3f}", flush=True)
        calc = model.predict(result, h, widths=v18.widths, projection=v18.W).reshape(U.shape)
        table = model.tables(result, {"Cr0": "Cr"})["spin"]
        sh = table.shells()
        order = np.argsort(sh["distance"])
        for k in order[:8]:
            print(f"  {sh['label'][k]:12s} {sh['distance'][k]:7.3f} A  C {sh['value'][k]:10.4g} +- {sh['error'][k]:.2g}")
        # pair vectors (Cartesian, A) and correlations of every pair, for the real-space panels
        np.savez_compressed(
            npz_path(rng, lam), **plane, smooth=lam, calc_diff=calc, R=R, Rc=Rc, L_cyl=L_cyl or 0.0, chi2_train=result.chi2_train,
            chi2_test=result.chi2_test, n_orbits=model.n_coefficients,
            shell_distance=sh["distance"], shell_value=sh["value"], shell_error=sh["error"],
            shell_label=np.array(sh["label"]), **pair_vectors(model, table),
        )
        print(f"wrote {npz_path(rng, lam)}", flush=True)


def punched(volume, structure, reference=None):
    """The fit's Bragg mask on the volume grid (same Q range, domains and Tukey fences as from_volume)."""

    from rmc_discord.pairs.selection import bragg_mask

    valid = np.isfinite(volume.signal) & np.isfinite(volume.variance) & (volume.variance > 0)
    index = np.argwhere(valid)
    h = volume.hkl(index)
    Q = np.linalg.norm(structure.Q(h), axis=1)
    keep = (Q >= Q_RANGE[0]) & (Q <= Q_RANGE[1])
    near = np.zeros(len(h), bool)
    near[keep] = bragg_mask(h[keep], structure, BRAGG_RADIUS, domains=[R for R, _ in TWINS],
                            values=(volume if reference is None else reference).signal[valid][keep], outlier=OUTLIER)
    out = np.zeros(volume.signal.shape, bool)
    out[tuple(index[near].T)] = True
    return out


def pair_vectors(model, table):
    """Cartesian pair vectors (A; z along c) of every pair in the spin table, with C and esd."""

    return dict(pair_r=np.asarray(table.r), pair_c=np.asarray(table.value), pair_e=np.asarray(table.error))


LADDER = (-1, 0, 1)  # layers of the side view, relative to the reference Cr (single pairs two layers apart
# scatter in sign, -0.24 to +0.11; only their sum, the lower inset of (b), is determined)
LADDER_X = 7.5  # A, reach along Delta x
LADDER_ARROW = 2.4  # A


def order_ladder(ax, f, structure, norm):
    """(c) Side view of the Cr sites on the line Delta y = 0 in five layers, coloured by the refined C / C_nn (the
    colour scale of (b)), with the A-type order below T_N as arrows: moments in the layer, parallel within a layer
    and reversed from one layer to the next. The in-plane direction of the moments is not resolved; they are drawn
    along Delta x."""

    import matplotlib.pyplot as plt

    import crcl3_illustration as ill

    ill.LAYERS = LADDER
    r, layer = ill.cr_positions(structure, LADDER_X + 0.5)
    line = (np.abs(r[:, 1]) < 0.05) & (np.abs(r[:, 0]) <= LADDER_X)
    r, layer = r[line], layer[line]
    cc = ill.correlations(f, r)
    a_len, c_len = structure.cell[0], structure.cell[2]
    ref = np.linalg.norm(r, axis=1) < 0.1
    for k in LADDER:  # the layers
        ax.axhline(k * c_len / 3 / c_len, color="0.85", lw=0.6, zorder=0)
    x, z = r[:, 0] / a_len, r[:, 2] / c_len
    ax.scatter(x[~ref], z[~ref], c=np.clip(cc[~ref], -1, 1), cmap="bwr", norm=norm, s=150, edgecolors="k", lw=0.6,
               zorder=2)
    ax.scatter(x[ref], z[ref], s=150, color="k", zorder=2)
    sign = np.where(layer % 2 == 0, 1.0, -1.0)
    ax.quiver(x, z, sign * LADDER_ARROW / a_len, 0 * x, angles="xy", scale_units="xy", scale=1, pivot="middle",
              color="k", width=0.012, headwidth=3.2, headlength=3.6, headaxislength=3.2, zorder=3)
    ax.set_aspect(c_len / a_len)  # true lengths: one l.u. along z is c, along x is a
    ax.set(xlim=(-(LADDER_X + 1.8) / a_len, (LADDER_X + 1.8) / a_len), ylim=(-0.5, 0.5),
           xlabel=r"$\Delta x$ (l.u.)", ylabel=r"$\Delta z$ (l.u.)")
    from fractions import Fraction

    ax.set_yticks([k / 3 for k in LADDER], [str(Fraction(k, 3)) for k in LADDER])
    from matplotlib.ticker import AutoMinorLocator

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.set_title(r"$\Delta y = 0$")
    for k in LADDER:
        sel = layer == k
        print(f"ladder layer {k:+d}: C/C_nn {np.round(cc[sel & ~ref], 3)}")


TOP_REACH = 6.0  # A, in-plane reach of the top view
TOP_ARROW = 2.8  # A


def order_top(ax, f, structure, norm):
    """(c) The reference layer (solid) and the next layer up (dashed squares, Delta z = 1/3) around one Cr (black),
    viewed down c and coloured by the refined C / C_nn (the colour scale of (b)), with the A-type order below T_N as
    arrows: black in the reference layer, grey (offset) in the next. Half of the next-layer Cr lie directly above
    reference Cr; those squares frame the reference sites. The in-plane moment direction is not resolved;
    it is drawn along Delta x."""

    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator

    import crcl3_illustration as ill

    ill.LAYERS = (0, 1)
    r, layer = ill.cr_positions(structure, TOP_REACH + 0.5)
    keep = np.hypot(r[:, 0], r[:, 1]) <= TOP_REACH
    r, layer = r[keep], layer[keep]
    cc = np.clip(ill.correlations(f, r), -1, 1)
    a_len = structure.cell[0]
    nn = a_len / np.sqrt(3)
    p = r[:, :2] / a_len
    for k, ls in ((1, "--"), (0, "-")):  # honeycomb bonds of each layer
        q = r[layer == k, :2]
        for i in range(len(q)):
            for j in range(i):
                if abs(np.linalg.norm(q[i] - q[j]) - nn) < 0.1:
                    ax.plot(*(np.c_[q[i], q[j]] / a_len), color="0.6", lw=0.8, ls=ls, zorder=0)
    up, ref = layer == 1, np.linalg.norm(r, axis=1) < 0.1
    ax.scatter(p[up, 0], p[up, 1], c=cc[up], cmap="bwr", norm=norm, s=260, marker="s", edgecolors="k", lw=0.8, linestyles="--",
               zorder=1)
    lo = ~up & ~ref
    ax.scatter(p[lo, 0], p[lo, 1], c=cc[lo], cmap="bwr", norm=norm, s=140, edgecolors="k", lw=0.8, zorder=2)
    ax.scatter([0], [0], s=140, color="k", zorder=2)
    L = TOP_ARROW / a_len
    for sel, sign, col, frac, z in ((~up, 1.0, "k", 1.0, 1.5), (up, -1.0, "0.45", 1.0, 0.5)):  # each behind its layer
        ax.quiver(p[sel, 0] - sign * frac * L / 2, p[sel, 1], np.full(sel.sum(), sign * frac * L), np.zeros(sel.sum()),
                  angles="xy", scale_units="xy", scale=1, color=col, width=0.012, headwidth=3.2, headlength=3.6,
                  headaxislength=3.2, zorder=z)
    lim = (TOP_REACH + 1.0) / a_len
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel=r"$\Delta x$ (l.u.)", ylabel=r"$\Delta y$ (l.u.)")
    ax.set_aspect(1)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    handles = [Line2D([], [], marker="o", ls="-", color="0.6", mfc="w", mec="k", ms=9, label=r"$\Delta z = 0$"),
               Line2D([], [], marker="s", ls="--", color="0.6", mfc="w", mec="k", ms=11, label=r"$\Delta z = 1/3$")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handletextpad=0.2,
              columnspacing=0.5, handlelength=1.4, borderpad=0.3, fontsize="small")
    for k in (0, 1):
        print(f"top layer {k}: C/C_nn {np.round(cc[(layer == k) & ~ref], 3)}")


def plot(rng, difference=True, punch=True, lam=SMOOTH, split="diagonal"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, SymLogNorm
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(npz_path(rng, lam))
    crystal = Crystal.from_cif(str(ROOT / "CrCl3.cif"))
    structure = Structure.from_crystal(crystal)
    q_hh = np.linalg.norm(structure.Q(np.array([[1.0, 1.0, 0.0]]))[0])
    q_l = np.linalg.norm(structure.Q(np.array([[0.0, 0.0, 1.0]]))[0])
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)

    u, l = f["u"], f["l"]
    left, right = u <= 0, u >= 0
    if difference:  # Delta I = I(18 K) - I(100 K), linear scale
        from matplotlib.colors import Normalize

        calc, obs = f["calc_diff"], f["obs18"] - f["obs100"]
        hi = np.nanpercentile(calc[left], DIFF_CLIP)
        norm = Normalize(0, hi, clip=True)
        labels = (r"$\Delta I_\mathrm{calc}$", r"$\Delta I_\mathrm{obs}$")
        cblabel = r"$\Delta I = I_{18\,\mathrm{K}} - I_{100\,\mathrm{K}}$ (arb. unit)"
    else:
        calc, obs = f["obs100"] + f["calc_diff"], f["obs18"]
        good = obs[right][np.isfinite(obs[right]) & (obs[right] > 0)]
        lo, hi = np.percentile(good, [2, CLIP])
        norm = LogNorm(lo, hi, clip=True)
        labels = (r"$I_{100\,\mathrm{K}} + \Delta I_\mathrm{calc}$", r"$I_{18\,\mathrm{K}}$")
        cblabel = r"Intensity, $I$ (arb. unit)"
    if punch:  # blank the observed bins inside the fit's Bragg mask (both twin domains), as excluded from the fit
        from rmc_discord.pairs.selection import bragg_mask, coset_operators

        U, L = np.meshgrid(u, l, indexing="ij")
        hp = np.stack([U.ravel(), U.ravel(), L.ravel()], 1)  # (h,h,l), perp = 0
        near = (f["bragg"] if "bragg" in f.files else
                bragg_mask(hp, structure, BRAGG_RADIUS, domains=coset_operators(structure, EXTRA)).reshape(U.shape))
        Qp = np.hypot(U * q_hh, L * q_l)  # (h,h,0) and (0,0,l) are orthogonal
        obs = np.where(near | (Qp < Q_RANGE[0]), np.nan, obs)  # also the low-Q cut (direct beam)
    print(f"panel (a) colour range {norm.vmin:.3g} - {norm.vmax:.3g}")

    figstyle.apply(17)
    fig = plt.figure(figsize=(17, 7))
    ax_a = fig.add_axes([0.04, 0.1, 0.232, 0.8])
    ax_b = fig.add_axes([0.385, 0.1, 0.285, 0.8])  # room on the left for the inset that straddles the frame
    ax_c = fig.add_axes([0.775, 0.1, 0.215, 0.8])
    a = ax_a
    if split == "diagonal":  # upper left to lower right: calculated lower left, observed upper right
        X, Y = np.meshgrid(u * q_hh, l * q_l, indexing="ij")
        x1, y1 = u[-1] * q_hh, l[-1] * q_l
        below = Y * x1 < -X * y1
        a.pcolormesh(u * q_hh, l * q_l, np.where(below, calc, np.nan).T, norm=norm, cmap="viridis", shading="nearest")
        im = a.pcolormesh(u * q_hh, l * q_l, np.where(below, np.nan, obs).T, norm=norm, cmap="viridis",
                          shading="nearest")
        a.plot([-x1, x1], [y1, -y1], color="w", lw=0.8, ls="--")
    else:
        a.pcolormesh(u[left] * q_hh, l * q_l, calc[left].T, norm=norm, cmap="viridis", shading="nearest")
        im = a.pcolormesh(u[right] * q_hh, l * q_l, obs[right].T, norm=norm, cmap="viridis", shading="nearest")
        a.axvline(0, color="w", lw=0.8, ls="--")
    a.set_aspect(1)
    a.set_xlim(u[0] * q_hh, u[-1] * q_hh)
    a.set_ylim(l[0] * q_l, l[-1] * q_l)
    ht = np.arange(-1, 2)
    a.set_xticks(ht * q_hh, [f"{t:d}" for t in ht])
    a.set_xticks(np.arange(-1.5, 1.51, 0.25) * q_hh, minor=True)
    lt = np.arange(-12, 13, 3)
    a.set_yticks(lt * q_l, [f"{t:d}" for t in lt])
    a.set_yticks(np.arange(-12, 13, 1) * q_l, minor=True)
    a.set(xlabel="$[h,h,0]$ (r.l.u.)", ylabel="$[0,0,l]$ (r.l.u.)")
    ytop = 0.97 * l[-1] * q_l
    if split == "diagonal":
        a.text(0.97 * u[0] * q_hh, -ytop, labels[0], ha="left", va="bottom", fontsize="medium", bbox=box)
    else:
        a.text(0.97 * u[0] * q_hh, ytop, labels[0], ha="left", va="top", fontsize="medium", bbox=box)
    a.text(0.97 * u[-1] * q_hh, ytop, labels[1], ha="right", va="top", fontsize="medium", bbox=box)
    cb = fig.colorbar(im, ax=a, shrink=0.8, label=cblabel)

    # in-layer correlations C(dx, dy), normalized by the nearest neighbour; lattice units (a)
    r, C, E = f["pair_r"], f["pair_c"], f["pair_e"]
    a_len = structure.cell[0]
    layer = structure.A[2, 2] / 3  # interlayer spacing (A)
    dist = np.linalg.norm(r, axis=1)
    nn = np.argmin(np.where(dist > 0.1, dist, np.inf))
    c0 = C[nn]
    inplane = np.abs(r[:, 2]) < 0.25 * layer
    b = ax_b
    from matplotlib.colors import Normalize

    cn = Normalize(-1, 1)
    wl = np.clip(C[inplane] / c0, -1, 1)
    order = np.argsort(np.abs(wl))
    sc = b.scatter(r[inplane, 0][order] / a_len, r[inplane, 1][order] / a_len, s=60 * np.abs(2 * cn(wl[order]) - 1),
                   c=wl[order], cmap="bwr", norm=cn, edgecolors="none")
    b.scatter([0], [0], s=60, marker="x", color="k", lw=1)
    R, Rc = float(f["R"]), float(f["Rc"])
    L_cyl = float(f["L_cyl"]) if "L_cyl" in f else 0.0
    lim = 1.12 * R / a_len  # leave the corners for the inset
    b.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel=r"$\Delta x$ (l.u.)", ylabel=r"$\Delta y$ (l.u.)")
    b.set_aspect(1)
    b.set_title(r"$\Delta z = 0$")
    cb2 = fig.colorbar(sc, ax=b, shrink=0.8, label=r"$C/C_\mathrm{nn}$")
    cb2.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb2.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # inset: layer-summed correlations. S_n(rho) = sum of C over the pairs n layers apart with in-plane
    # offset <= rho, divided by the same sum within a layer (self excluded), so both sums cover the same disc.
    # The disc must span the in-plane correlations (xi ~ 10 A): rho_n = min(DISC, reach of the ellipsoid at
    # layer n). Layers beyond the ellipsoid exist only in the narrow cylinder along c (rho <= CYL_RADIUS); those
    # truncated sums are shaded. With a 6 A disc for every layer, S_2 came out negative, an artifact of the cut.
    n = np.rint(r[:, 2] / layer).astype(int)
    rho = np.hypot(r[:, 0], r[:, 1])
    rows = []
    for k in range(1, np.abs(n).max() + 1):
        reach = R * np.sqrt(max(0.0, 1 - (k * layer / Rc) ** 2)) - 1e-6
        rho_k = min(DISC, reach)
        if L_cyl and rho_k < CYL_RADIUS:
            rho_k = CYL_RADIUS
        num = (np.abs(n) == k) & (rho <= rho_k)
        den = (n == 0) & (rho <= rho_k) & (dist > 0.1)
        if not num.any() or not den.any():
            continue
        S_k, S_0 = C[num].sum(), C[den].sum()

        def var(sel):  # pairs of one orbit share (C, esd): sum m_k^2 esd_k^2 over orbits
            _, inv, m = np.unique(np.stack([C[sel], E[sel]], 1), axis=0, return_inverse=True, return_counts=True)
            e = np.zeros(len(m))
            e[inv.ravel()] = E[sel]
            return np.sum((m * e) ** 2)

        ratio = S_k / S_0
        err = abs(ratio) * np.sqrt(var(num) / S_k**2 + var(den) / S_0**2)
        rows.append((k, ratio, err, rho_k))
        print(f"layer {k}: rho <= {rho_k:.1f} A, S_n/S_0 = {ratio:.4f} +- {err:.4f}")
    rows = np.array(rows)
    box_in = [-0.04, -0.13, 0.44, 0.48]  # straddles the lower-left frame; C(-r) = C(r), so nothing is lost
    ins = b.inset_axes(box_in, zorder=5)
    # blank the main tick labels the inset would crowd
    ticks = np.arange(-8, 9, 2)
    frac = (ticks + lim) / (2 * lim)
    b.set_xticks(ticks, ["" if t < box_in[0] + box_in[2] + 0.04 else f"{v:g}" for t, v in zip(frac, ticks)])
    b.set_yticks(ticks, ["" if t < box_in[1] + box_in[3] + 0.04 else f"{v:g}" for t, v in zip(frac, ticks)])
    ins.errorbar(rows[:, 0] / 3, rows[:, 1], rows[:, 2], fmt="none", ecolor="k", capsize=1.5, lw=0.8)
    ins.scatter(rows[:, 0] / 3, rows[:, 1], s=16, c=rows[:, 1], cmap="bwr", norm=cn, edgecolors="k", linewidths=0.6,
                zorder=3)  # same colour scale as the map
    ins.axhline(0, color="0.6", lw=0.6, ls="--")
    cyl = rows[:, 3] <= CYL_RADIUS + 1e-3
    if cyl.any():  # sums truncated to the cylinder around c
        x0 = (rows[cyl, 0].min() - 0.5) / 3
        ins.axvspan(x0, (rows[-1, 0] + 0.7) / 3, color="0.92", zorder=0, lw=0)
        ins.text(x0 + 0.02, 0.04, rf"$\rho \leq {CYL_RADIUS:g}$ $\mathrm{{\AA}}$", transform=ins.get_xaxis_transform(),
                 fontsize="small", color="k", ha="left", va="bottom")
    from fractions import Fraction

    ins.set_xticks(rows[:, 0] / 3, [str(Fraction(int(k), 3)) if k % 2 else "" for k in rows[:, 0]])  # label odd layers
    ins.set_xlim(0, (rows[-1, 0] + 0.7) / 3)
    ins.set(xlabel=r"$\Delta z$ (l.u.)", ylabel=r"$S_{\Delta z}/S_0$")
    ins.yaxis.set_minor_locator(AutoMinorLocator())
    ins.set_xticks(np.arange(1, 2 * rows[-1, 0] + 1) / 6, minor=True)
    ins.tick_params(labelsize="small")
    ins.tick_params(which="minor", length=2)
    ins.xaxis.label.set_size("medium")
    ins.yaxis.label.set_size("medium")
    ins.patch.set_facecolor("w")

    # inset: in-plane decay along +Delta x (Delta y = Delta z = 0), one value per distance. It shares the
    # main Delta x axis (0 to the frame), so its points sit above the dots they come from. Fit: (r/xi) K1(r/xi),
    # the 2D squared Lorentzian, flat at the origin (K0, Ornstein-Zernike, fits far worse: chi2/N 255 vs 38);
    # the last distance, at the edge of the pair range, is left out of the fit.
    from scipy.optimize import curve_fit
    from scipy.special import k1

    ax_line = (np.abs(r[:, 1]) < 1e-3) & (np.abs(r[:, 2]) < 1e-3) & (r[:, 0] > 0.1)
    xd, cd, ed = np.unique(np.stack([r[ax_line, 0].round(3), C[ax_line] / c0, E[ax_line] / c0], 1), axis=0).T
    use = xd < 0.98 * R
    forms = {
        "rK1": (lambda x, A, xi: A * (x / xi) * k1(x / xi), r"$(r/\xi)\,K_1(r/\xi)$", "-"),
    }
    ins2 = b.inset_axes([0.5, 0.7, 0.5, 0.3], zorder=5)  # top and right edges on the main frame
    xs = np.linspace(0.3, lim * a_len, 200)
    for key, (fn, lab, ls) in forms.items():
        p_, cov = curve_fit(fn, xd[use], cd[use], p0=(1, 10), sigma=ed[use], absolute_sigma=True)
        chi = np.mean(((cd[use] - fn(xd[use], *p_)) / ed[use]) ** 2)
        print(f"+Delta x decay {key}: xi = {p_[1]:.2f} +- {np.sqrt(cov[1, 1]):.2f} A, chi2/N {chi:.1f}")
        ins2.plot(xs / a_len, fn(xs, *p_), "k", ls=ls, lw=0.8, label=rf"{lab}" + "\n" + rf"$\xi = {p_[1]:.0f}$ $\mathrm{{\AA}}$")
    ins2.errorbar(xd / a_len, cd, ed, fmt="none", ecolor="k", capsize=1.5, lw=0.8, zorder=3)
    ins2.scatter(xd / a_len, cd, s=16, c=np.clip(cd, -1, 1), cmap="bwr", norm=cn, edgecolors="k", linewidths=0.6,
                 zorder=4)
    ins2.set_yscale("log")
    ins2.set_xticks(b.get_xticks(), [])
    ins2.set(xlim=(0, lim), ylim=(0.04, 1.6))  # after the ticks, which would widen the limits
    ins2.xaxis.set_minor_locator(AutoMinorLocator())
    yt = [0.05, 0.1, 0.2, 0.5, 1]
    ins2.set_yticks(yt, [f"{t:g}" for t in yt])
    ins2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ins2.set_ylabel(r"$C/C_\mathrm{nn}$", fontsize="medium", labelpad=1)
    ins2.text(0.04, 0.06, rf"$\xi = {p_[1]:.0f}$ $\mathrm{{\AA}}$", transform=ins2.transAxes, ha="left", va="bottom",
              fontsize="small")  # fit form (r/xi) K1(r/xi) given in the caption
    ins2.tick_params(which="both", labelsize="small", direction="in", top=True)
    ins2.tick_params(which="minor", length=2)
    ins2.patch.set_facecolor("w")

    for x in (ax_a, ax_b):
        if x is ax_b:
            x.xaxis.set_minor_locator(AutoMinorLocator())
            x.yaxis.set_minor_locator(AutoMinorLocator())
        x.tick_params(which="both", direction="out")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator() if difference else matplotlib.ticker.LogLocator(subs="auto"))
    order_top(ax_c, f, structure, cn)
    for x, lab, dx in zip((ax_a, ax_b, ax_c), "abc", (0.035, 0.035, 0.035)):
        x.apply_aspect()
        pos = x.get_position()
        fig.text(pos.x0 - dx, pos.y1 + 0.01, f"({lab})", ha="left", va="bottom", fontsize="large")
    path = OUT / f"crcl3_figure_{rng}{TAG}{'' if difference else '_total'}{'' if punch else '_nopunch'}{f'_s{lam:g}{SMOOTH_TAG}' if lam else ''}{'_diag' if split == 'diagonal' else ''}.png"
    figstyle.save(fig, path)
    print(f"wrote {path}; {rng}: held-out chi2 {float(f['chi2_test']):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot"], nargs="?", default="plot")
    p.add_argument("--ranges", default=RANGE, help="comma-separated RxRc pair ranges (A) to fit")
    p.add_argument("--range", default=RANGE, help="RxRc range to plot")
    p.add_argument("--total", action="store_true", help="panel (a): I(100 K) + model vs I(18 K) instead of the difference")
    p.add_argument("--smooth", default=f"{SMOOTH:g}", help="comma-separated smoothness weights lambda (fit); first one (plot)")
    p.add_argument("--no-punch", action="store_true", help="panel (a): also show the Bragg-masked observed bins")
    p.add_argument("--fence-diff", action="store_true", help="Tukey fences from the difference, not I(100 K)")
    p.add_argument("--split", choices=["diagonal", "vertical"], default="diagonal", help="panel (a) calc/obs split")
    p.add_argument("--bragg", type=float, default=BRAGG_RADIUS, help="Bragg sphere radius (1/A)")
    p.add_argument("--obverse", type=float, default=TWINS[0][1], help="obverse domain fraction")
    a = p.parse_args()
    TWINS = [(TWINS[0][0], a.obverse), (TWINS[1][0], 1 - a.obverse)]
    BRAGG_RADIUS = a.bragg
    FENCE_100K = not a.fence_diff
    TAG = (f"_f{round(100 * a.obverse)}" + (f"_tk{OUTLIER:g}" if OUTLIER else "") + ("_ref100" if FENCE_100K else "")
           + (f"_b{BRAGG_RADIUS:g}" if BRAGG_RADIUS != 0.2 else "") + (f"_q{Q_RANGE[0]:g}" if Q_RANGE[0] != 0.25 else ""))
    if a.stage == "fit":
        fit(a.ranges.split(","), tuple(float(v) for v in a.smooth.split(",")))
    else:
        plot(a.range, difference=not a.total, punch=not a.no_punch, lam=float(a.smooth.split(",")[0]),
             split=a.split)
