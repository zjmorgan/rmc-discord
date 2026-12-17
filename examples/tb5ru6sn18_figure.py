"""Tb5Ru6Sn18 paper figure: occupational fit of the measured 293 K data.

Two stages, so the plot can be tuned without refitting:

    python tb5ru6sn18_figure.py fit  [--cutoff 26 --train 0.5 --smooth 0,1]   # refine, write the npz files
    python tb5ru6sn18_figure.py plot [--cutoff 26 --train 0.5 --smooth 1]     # read the npz, write the figure

Defaults (the paper figure): 26 A pairs, 50% training, Bragg-hole
smoothness lambda = 1 (``--smooth``; 0 switches it off).

``--no-punch`` also draws the Bragg-masked bins (observed and calculated),
to see what the model does underneath the punched regions.

The fit runs the participation scan (units: Tb2/Sn1 lines, Sn2 cages) on
a random training fraction of the independent positions within
``|h| <= H_MAX`` and keeps the best model by held-out chi^2. The npz
holds everything the plots need:

- ``H, K``: in-plane grid; ``obs_L{1,2}``, ``sig_L{1,2}``,
  ``calc_L{1,2}``, ``bragg_L{1,2}`` for the (h,k,1) and (h,k,2) planes;
- ``x``, ``pdf``: model 3D-delta-PDF slab (dx, dy, |dz| <= Z_HALF) in
  lattice units (and ``pdf_binned``, attenuated by the 0.25 r.l.u. bins
  of the measured map);
- ``c, esd, free``, ``scale``, ``background``, orbit distances and site
  labels; the scan table (``scan_units``, ``scan_chi2_*``).
"""

import sys
from pathlib import Path

import numpy as np

import figstyle

from rmc_discord.pairs.constraints import homometric_groups, sum_rule_rows, tie_rows
from rmc_discord.pairs.correlations import fixed_cluster_orbits
from rmc_discord.pairs.design import design_matrix
from rmc_discord.pairs.io import reduce_volume
from rmc_discord.pairs.participation import participation_scan
from rmc_discord.pairs.realspace import delta_pdf_slab
from rmc_discord.pairs.refine import background_basis
from rmc_discord.pairs.selection import bragg_mask, canonical
from rmc_discord.pairs.symmetry import orbit_pair_terms, pair_orbits

from tb5ru6sn18_ice import active, clusters, root, structure

CUTOFF = 26.0  # A, pair orbits
H_MAX = 15  # r.l.u., fitted and plotted region
BRAGG_RADIUS = 0.14  # 1/A
TRAIN = 0.50  # training fraction of the independent positions
PLANES = (1, 2)  # (h,k,L) planes of the figure
X_MAX, DX = 1.3, 0.01  # real-space map, lattice units
Z_HALF = 0.1  # slab half-thickness, lattice units
UNITS = {"Tb2/Sn1 lines": ["Tb2", "Sn1"], "Sn2 cages": ["Sn2"]}
OUT = Path("results")
SMOOTH_DELTA = 0.125  # r.l.u., finite-difference step of the Laplacian
SMOOTH_LENGTH = 0.31  # r.l.u., ~ Bragg mask radius: sets the units of lambda
OUTLIER = 1.5  # Tukey's fences within each Bragg sphere (None: punch the whole sphere)


def npz_path(cutoff, train, smooth=0.0):
    tag = (f"_tk{OUTLIER:g}" if OUTLIER else "") + (f"_s{smooth:g}" if smooth else "")
    return OUT / f"tb5ru6sn18_fit_{cutoff:g}A_t{round(100 * train)}{tag}.npz"


def laplacian_rows(h, orbits, widths):
    """Laplacian (in r.l.u.) of the design columns at ``h``, by central differences."""

    lap = -6 * design_matrix(h, orbits, active, structure, widths=widths)
    for a in range(3):
        for sign in (1, -1):
            step = np.zeros(3)
            step[a] = sign * SMOOTH_DELTA
            lap += design_matrix(h + step, orbits, active, structure, widths=widths)
    return lap / SMOOTH_DELTA**2
LINTHRESH = 0.1  # panel (b) symlog break point (0: linear)
PDF_KEY = "pdf_binned"  # or "pdf" (unbroadened pair Gaussians)


def fit(CUTOFF=CUTOFF, TRAIN=TRAIN, SMOOTH=(0.0,), **_):
    """Refine once per smoothing weight ``SMOOTH`` (lambda), reusing the design columns.

    lambda > 0 adds pseudo-observations s * Laplacian(A c) = 0 at the
    Bragg-masked bins (asymmetric unit), with uncertainty
    median(sigma) / (lambda * SMOOTH_LENGTH^2): at lambda = 1 a curvature
    that changes the model by one typical sigma across a mask radius costs
    as much as a one-sigma residual. They only act where there are no
    data, so the model passes smoothly (harmonically) under the peaks.
    They are always in the training set and never in the held-out score.
    """
    rng = np.random.default_rng(4)
    orbits = pair_orbits(structure, active, CUTOFF)
    fixed = fixed_cluster_orbits(orbits, active, clusters)
    group = homometric_groups(orbits, active)
    rows = np.vstack([sum_rule_rows(orbits, clusters), tie_rows(group, fixed[0])])

    volume = reduce_volume(*[next(root.glob(f"*m-3m_{t}.nxs")) for t in ("data", "norm", "bkg_data", "bkg_norm")])
    index = np.nonzero(np.isfinite(volume.signal) & (volume.sigma > 0))
    h = volume.hkl(index)
    inside = np.all(np.abs(h) <= H_MAX, axis=1)
    punched = np.zeros(volume.signal.shape, bool)  # Bragg mask on the grid (Tukey fences within each sphere)
    punched[tuple(i[inside] for i in index)] = bragg_mask(h[inside], structure, BRAGG_RADIUS,
                                                         values=volume.signal[index][inside], outlier=OUTLIER)
    print(f"{punched.sum()} Bragg bins punched", flush=True)
    keep = inside & ~punched[index]
    hm = np.unique(canonical(h[inside & punched[index]], structure), axis=0)
    index, h = tuple(i[keep] for i in index), h[keep]
    rep, first = np.unique(canonical(h, structure), axis=0, return_index=True)
    index = tuple(i[first] for i in index)
    print(f"{orbits.n_orbits} orbits, {len(rep)} independent positions", flush=True)
    A = design_matrix(rep, orbits, active, structure, widths=volume.widths)
    B = background_basis(np.linalg.norm(structure.Q(rep), axis=1), degree=2)
    train = rng.random(len(rep)) < TRAIN
    y, sigma = volume.signal[index], volume.sigma[index]

    if any(SMOOTH):
        print(f"{len(hm)} independent Bragg-masked bins for the smoothness rows", flush=True)
        Lap = laplacian_rows(hm, orbits, volume.widths)

    # (h,k,L) planes on the measured grid: design columns shared by every lambda
    out = {}
    c = volume.centers
    iH = np.flatnonzero(np.abs(c[0]) <= H_MAX + 1e-6)
    iK = np.flatnonzero(np.abs(c[1]) <= H_MAX + 1e-6)
    out["H"], out["K"] = c[0][iH], c[1][iK]
    HH, KK = np.meshgrid(out["H"], out["K"], indexing="ij")
    planes = {}
    for L in PLANES:
        iL = np.argmin(np.abs(c[2] - L))
        hp = np.stack([HH.ravel(), KK.ravel(), np.full(HH.size, c[2][iL])], 1)
        planes[L] = (design_matrix(hp, orbits, active, structure, widths=volume.widths),
                     background_basis(np.linalg.norm(structure.Q(hp), axis=1), degree=2))
        out[f"obs_L{L}"] = volume.signal[np.ix_(iH, iK, [iL])][..., 0]
        out[f"sig_L{L}"] = volume.sigma[np.ix_(iH, iK, [iL])][..., 0]
        out[f"bragg_L{L}"] = punched[np.ix_(iH, iK, [iL])][..., 0]

    for lam in SMOOTH:
        NPZ = npz_path(CUTOFF, TRAIN, lam)
        if lam:
            s_L = np.median(sigma[train]) / (lam * SMOOTH_LENGTH**2)
            yy = np.concatenate([y, np.zeros(len(hm))])
            ss = np.concatenate([sigma, np.full(len(hm), s_L)])
            AA = np.vstack([A, Lap])
            BB = np.vstack([B, np.zeros((len(hm), B.shape[1]))])
            tt = np.concatenate([train, np.ones(len(hm), bool)])
            # held-out positions are the real ones only: mark pseudo rows as training
            models = participation_scan(yy, ss, AA, orbits, active, UNITS, fixed, rows, tt, BB)
        else:
            models = participation_scan(y, sigma, A, orbits, active, UNITS, fixed, rows, train, B)
        print(f"\nlambda = {lam:g}")
        print(f"{'participating':32s} {'params':>6s} {'chi2 train':>10s} {'chi2 test':>10s} {'wR test':>8s}")
        for m in models:
            name = " + ".join(m.units) if m.units else "none (independent clusters)"
            print(f"{name:32s} {m.n_params:6d} {m.chi2_train:10.3f} {m.chi2_test:10.3f} {m.wR_test:8.4f}")
        best = models[0]
        r = best.refinement
        print(f"best: {' + '.join(best.units)}; scale {r.scale:.5g} +- {r.scale_esd:.2g}", flush=True)
        for L in PLANES:
            Ap, Bp = planes[L]
            out[f"calc_L{L}"] = r.predict(Ap, Bp).reshape(HH.shape)
            out[f"background_L{L}"] = (Bp @ r.background).reshape(HH.shape)
        if lam:
            curv = Lap @ r.c * r.scale
            print(f"rms model curvature at masked bins: {np.sqrt(np.mean(curv**2)):.3g} (per r.l.u.^2); "
                  f"median sigma {np.median(sigma):.3g}")
        save(NPZ, out, r, best, models, orbits, volume, CUTOFF, TRAIN, lam)


def save(NPZ, out, r, best, models, orbits, volume, CUTOFF, TRAIN, lam):
    out = dict(out)
    # model 3D-delta-PDF, (dx, dy, |dz| <= Z_HALF) slab
    x = np.arange(-X_MAX, X_MAX + DX / 2, DX)
    terms = orbit_pair_terms(orbits, active, r.c)
    terms = terms.prune(1e-12 * np.abs(terms.w).max())
    out["x"] = x
    out["pdf"] = delta_pdf_slab(terms, structure, x, x, (-Z_HALF, Z_HALF))
    out["pdf_binned"] = delta_pdf_slab(terms.bin_average(volume.widths), structure, x, x, (-Z_HALF, Z_HALF))
    reps = orbits.representatives()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        NPZ, **out, c=r.c, esd=r.esd, free=r.free, scale=r.scale, scale_esd=r.scale_esd,
        background=r.background, distance=orbits.distance,
        site_i=np.array([active.label[orbits.i[p]] for p in reps]),
        site_j=np.array([active.label[orbits.j[p]] for p in reps]),
        best_units=np.array(best.units), chi2_train=best.chi2_train, chi2_test=best.chi2_test,
        scan_units=np.array([" + ".join(m.units) or "none" for m in models]),
        scan_chi2_train=[m.chi2_train for m in models], scan_chi2_test=[m.chi2_test for m in models],
        scan_params=[m.n_params for m in models], cutoff=CUTOFF, h_max=H_MAX, z_half=Z_HALF, train=TRAIN,
        smooth=lam,
    )
    print(f"wrote {NPZ}")


def slab_terms(f, CUTOFF, TRAIN, SMOOTH=0.0):
    """Pair vectors in the |dz| <= Z_HALF slab and their summed weights (cached next to the fit)."""

    path = npz_path(CUTOFF, TRAIN, SMOOTH).with_suffix(".terms.npz")
    if path.exists():
        t = np.load(path)
        return t["d"], t["w"]
    orbits = pair_orbits(structure, active, float(f["cutoff"]))
    terms = orbit_pair_terms(orbits, active, f["c"])
    z = float(f["z_half"])
    keep = np.abs(terms.d[:, 2]) <= z
    d, w = terms.d[keep, :2], terms.w[keep]
    key, inv = np.unique(np.round(d, 4), axis=0, return_inverse=True)
    w = np.bincount(inv.ravel(), weights=w, minlength=len(key))
    keep = np.abs(w) > 1e-9 * np.abs(w).max()
    np.savez_compressed(path, d=key[keep], w=w[keep])
    return key[keep], w[keep]


def plot(CUTOFF=CUTOFF, TRAIN=TRAIN, punch=True, split="diagonal", SMOOTH=(0.0,)):
    lam = SMOOTH[0]
    NPZ = npz_path(CUTOFF, TRAIN, lam)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(NPZ)
    H, K = f["H"], f["K"]
    lim = float(f["h_max"])
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)

    # quadrants: left calc, right obs; upper l = 1, lower l = 2
    def quadrant(L, use, xs, ys):
        img = np.where(f[f"bragg_L{L}"] & punch & (use == "obs"), np.nan, f[f"{use}_L{L}"])
        mx, my = H * xs >= 0, K * ys >= 0
        return img[np.ix_(mx, my)], H[mx], K[my]

    obs = np.concatenate([f[f"obs_L{L}"][~f[f"bragg_L{L}"]] for L in PLANES])
    vmin, vmax = np.nanpercentile(obs, [2, 99])
    figstyle.apply(13)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    a = ax[0]
    for L, ys in zip(PLANES, (1, -1)):
        for use, xs in (("calc", -1), ("obs", 1)):
            img, h, k = quadrant(L, use, xs, ys)
            im = a.pcolormesh(h, k, img.T, vmin=vmin, vmax=vmax, cmap="viridis", shading="nearest")
    a.axhline(0, color="w", lw=0.8, ls="--")
    a.axvline(0, color="w", lw=0.8, ls="--")
    for txt, (px, py) in {f"$I_\\mathrm{{calc}}\\;({{h}},{{k}},{PLANES[0]})$": (-1, 1), f"$I_\\mathrm{{obs}}\\;({{h}},{{k}},{PLANES[0]})$": (1, 1),
                          f"$I_\\mathrm{{calc}}\\;({{h}},{{k}},{PLANES[1]})$": (-1, -1),
                          f"$I_\\mathrm{{obs}}\\;({{h}},{{k}},{PLANES[1]})$": (1, -1)}.items():
        a.text(px * 0.96 * lim, py * 0.96 * lim, txt, ha="left" if px < 0 else "right",
               va="top" if py > 0 else "bottom", fontsize="medium", bbox=box)
    a.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,k,0]$ (r.l.u.)")
    a.set_aspect(1)
    cbars = [fig.colorbar(im, ax=a, shrink=0.8, label=r"Intensity, $I$ (arb. unit)")]

    x = f["x"]
    pdf = f[PDF_KEY]
    rr = np.hypot(*np.meshgrid(x, x))
    s = np.abs(pdf[rr > 0.15]).max()
    a = ax[1]
    # left half: pair vectors (summed weights, |dz| <= Z_HALF); right half: the calculated map
    d, w = slab_terms(f, CUTOFF, TRAIN, lam)
    lim_r = x[-1]
    X, Y = np.meshgrid(x, x)
    if split == "diagonal":  # split from upper left to lower right: lower-left pair terms, upper-right Delta P
        hide = Y < -X
        left = (d[:, 1] <= -d[:, 0] + 1e-6) & (np.abs(d) <= lim_r).all(1)
        line = dict(xy1=(-lim_r, lim_r), xy2=(lim_r, -lim_r))
        spots = ((-1, -1, "left", "bottom"), (1, 1, "right", "top"))
    else:
        hide = X < 0
        left = (d[:, 0] <= 0) & (np.abs(d) <= lim_r).all(1)
        line = dict(xy1=(0, -lim_r), xy2=(0, lim_r))
        spots = ((-1, 1, "left", "top"), (1, 1, "right", "top"))
    from matplotlib.colors import Normalize, SymLogNorm

    # linscale 1 - 1/base: the linear part takes as much of the bar as one decade, so +-LINTHRESH sit at 0.25 / 0.75
    cnorm = (SymLogNorm(LINTHRESH, linscale=0.9, vmin=-1, vmax=1, base=10) if LINTHRESH else Normalize(-1, 1))
    im = a.imshow(np.where(hide, np.nan, pdf / s), origin="lower", extent=[x[0], x[-1], x[0], x[-1]], cmap="bwr",
                  norm=cnorm)
    ws = w / np.abs(w[np.hypot(*d.T) > 0.15]).max()
    order = np.argsort(np.abs(ws[left]))
    wl = ws[left][order]
    size = 40 * np.abs(2 * cnorm(np.clip(wl, -1, 1)) - 1)  # marker area follows the colour scale
    a.scatter(d[left, 0][order], d[left, 1][order], s=size, c=wl, cmap="bwr", norm=cnorm, edgecolors="none")
    a.axline(**line, color="0.5", lw=0.8, ls="--")
    a.set(xlim=(-lim_r, lim_r), ylim=(-lim_r, lim_r))
    a.set_aspect(1)
    for txt, (px, py, ha, va) in zip((r"$b_ib_jC_p$", r"$\Delta P(\boldsymbol{r})$"), spots):
        a.text(px * 0.96 * lim_r, py * 0.96 * lim_r, txt, ha=ha, va=va, fontsize="medium", bbox=box)
    a.set(xlabel=r"$[\Delta x,0,0]$ (l.u.)", ylabel=r"$[0,\Delta y,0]$ (l.u.)")
    a.set_title(rf"$|\Delta z| \leq {float(f['z_half']):g}$ l.u.")
    cbars.append(fig.colorbar(im, ax=a, shrink=0.8, label=r"3D-$\Delta$PDF (arb. unit)"))
    cbars[0].ax.yaxis.set_minor_locator(AutoMinorLocator())
    if LINTHRESH:
        t = LINTHRESH
        cbars[1].set_ticks([-1, -t, 0, t, 1], labels=["$-1$", f"$-{t:g}$", "0", f"${t:g}$", "1"])
        minor = np.concatenate([np.arange(2, 10) * t, np.arange(1, 10) * t / 10, [0]])
        cbars[1].ax.yaxis.set_ticks(np.concatenate([-minor, minor]), minor=True)
    else:
        cbars[1].ax.yaxis.set_minor_locator(AutoMinorLocator())
    for a, lab in zip(ax, "ab"):
        a.xaxis.set_minor_locator(AutoMinorLocator())
        a.yaxis.set_minor_locator(AutoMinorLocator())
        a.tick_params(which="both", direction="out")
    fig.tight_layout()
    for a, lab in zip(ax, "ab"):
        pos = a.get_position()
        fig.text(pos.x0 - 0.045, pos.y1 + 0.01, f"({lab})", ha="left", va="bottom", fontsize="large")
    path = OUT / f"tb5ru6sn18_figure_{CUTOFF:g}A_t{round(100 * TRAIN)}{f'_tk{OUTLIER:g}' if OUTLIER else ''}{'' if punch else '_nopunch'}{'_diag' if split == 'diagonal' else ''}{f'_s{lam:g}' if lam else ''}.png"
    figstyle.save(fig, path)
    print(f"wrote {path}; {float(f['cutoff']):g} A, best: {' + '.join(f['best_units'])}, "
          f"held-out chi2 {float(f['chi2_test']):.3f}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot"], nargs="?", default="plot")
    p.add_argument("--cutoff", type=float, default=CUTOFF, help="pair cutoff (A)")
    p.add_argument("--train", type=float, default=TRAIN, help="training fraction")
    p.add_argument("--split", choices=["vertical", "diagonal"], default="diagonal", help="panel (b) split")
    p.add_argument("--smooth", default="1", help="comma-separated smoothness weights lambda (fit); first one (plot)")
    p.add_argument("--no-punch", action="store_true", help="show the Bragg-masked bins too")
    a = p.parse_args()
    {"fit": fit, "plot": plot}[a.stage](CUTOFF=a.cutoff, TRAIN=a.train, punch=not a.no_punch, split=a.split,
        SMOOTH=tuple(float(v) for v in a.smooth.split(",")))
