"""Rh0.1Ru0.9Cl3 stacking correlations refined against the volume (CORELLI).

    python rucl3_figure.py fit [--deltas 3,6,9] [--xi 40]   # write results/rucl3_fit_d<D>_xi<xi>.npz

Rigid layers (rigid_layers.pdf): each layer is an exclusive cluster of
|G| = 9 virtual layers, one per lateral offset, each a rigid unit with
the layer structure factor F_L as its prefactor. The data determine
g_Delta(E) = P_Delta(E) - P_inf_Delta(E) for layers Delta apart differing
in offset by E, one coefficient per symmetry orbit (4 per Delta in R-3).
Every voxel is fitted: the rods get a Gaussian in-plane cross-section of
coherence length xi (A), averaged over the in-plane bin; along L the bin
factor is exact. Obverse/reverse twins are averaged 50:50, the Bragg
peaks of both domains are punched (small whole spheres) and a radial background
absorbs the smooth remainder. The bins are not merged: the hexagonal
bin grid is not mapped onto itself by the 3-fold, and merging would mix
rod-centre bins with bins beside the rods. With the Delta = 0 terms free (the offset
distribution of the average structure is not fixed), the coefficients
are on the scale of the data.
"""

import argparse
from pathlib import Path

import numpy as np

import figstyle

from rmc_discord.data import volume as vol
from rmc_discord.pairs import Structure
from rmc_discord.pairs.constraints import parameterize
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.stacking import layer, layer_operators, stacking_design, stacking_orbits
from rmc_discord.pairs.twins import operator_weights
from rmc_discord.pairs.workflow import Block, ModelSpec, PairModel

ROOT = Path.home() / "git/discordant-parsimony/local_data/Rh0p1Ru0p9Cl3"
CIF = ROOT / "RuCl3.cif"
OUT = Path("results")
N_LAYERS = 3  # R-3 in hexagonal axes
Z0 = 1 / 3  # height of the layer holding Ru (0, 0, 1/3)
TWINS = [(np.eye(3), 0.5), (np.diag([-1.0, -1.0, 1.0]), 0.5)]  # obverse/reverse, 2-fold about c
BRAGG_RADIUS = 0.12  # 1/A: only the sharp cores; the broad peaks around them are finite-domain stacking diffuse
OUTLIER = None  # whole sphere (Tukey fences inside larger spheres punch the stacking peaks themselves)
Q_RANGE = (0.5, 6.0)  # 1/A
STRONG = (0.05, 0.5)  # (fraction of the largest |F|^2, radius 1/A[, Tukey factor: adaptive, RMC-style]): punch of the strongest Bragg peaks
SIGMA_L = 0.0  # r.l.u. along l: Gaussian resolution of an optional Bragg term (0: off, punch instead). Tried 0.03-0.1:
# degenerate with the long-range stacking terms (domain fractions and scale follow sigma_l), so off; see the outlook
DRIFT = (2 / 3, 1 / 3)  # obverse R stacking: layer n + 1 offset by t (centring (2/3, 1/3, 1/3))
RCOND = None  # normalized singular-value cutoff (PairModel.fit rcond), chosen by held-out chi^2
HELD_OUT = 0.5
SUB = 4  # in-plane sub-samples per bin axis for the rod profile
npz_path = lambda d, xi: OUT / (f"rucl3_fit_d{d}_xi{xi:g}_b{BRAGG_RADIUS:g}_tk{OUTLIER or 0:g}"
                                f"{f'_st{STRONG[0]:g}x{STRONG[1]:g}' if STRONG else ''}{f't{STRONG[2]:g}' if STRONG and len(STRONG) > 2 else ''}{f'_bg{SIGMA_L:g}' if SIGMA_L else ''}{f'_sm{SMOOTH:g}' if SMOOTH else ''}{f'_sl{SLAB:g}' if SLAB else ''}"
                                f"{f'_rc{RCOND:g}' if RCOND else ''}.npz")


def load(kind=""):
    f = lambda t: next(ROOT.glob(f"volume_*_126x361x126_{kind}{t}.nxs"))
    return vol.load(f("data")) / vol.load(f("norm"))


def strong_mask(h, structure, twins, fraction, radius, tukey=None, y=None):
    """Positions ``h`` within ``radius`` (1/A) of Bragg peaks of any domain with |F|^2 above ``fraction`` of the largest.

    The tails of the strongest peaks reach beyond the core punch; they are not stacking diffuse scattering.
    With ``tukey`` (and the intensities ``y``) the punch is adaptive, as in the RMC workflow: only the points
    outside the Tukey fences [Q1 - tukey IQR, Q3 + tukey IQR] of each peak's sphere are removed.
    """

    from rmc_discord.pairs.bragg import structure_factor

    h = np.asarray(h, float).reshape(-1, 3)
    out = np.zeros(len(h), bool)
    for W, _ in twins:
        hw = h @ np.asarray(W, float)
        G = np.rint(hw)
        uniq, inv = np.unique(G, axis=0, return_inverse=True)
        F2 = np.abs(structure_factor(uniq, structure)) ** 2
        strong = (F2 > fraction * F2.max())[inv.ravel()]
        near = np.linalg.norm(structure.Q(hw - G), axis=1) < radius
        sel = strong & near
        if tukey is None or y is None:
            out |= sel
            continue
        idx = np.flatnonzero(sel)
        grp = inv.ravel()[idx]
        order = np.argsort(grp, kind="stable")
        for members in np.split(idx[order], np.flatnonzero(np.diff(grp[order])) + 1):
            if len(members) < 4:
                continue
            q1, q3 = np.percentile(y[members], [25, 75])
            iqr = q3 - q1
            out[members[(y[members] < q1 - tukey * iqr) | (y[members] > q3 + tukey * iqr)]] = True
    return out


def stacking_block(structure, lay, delta_max, xi, ops):
    """The rigid-layer block: columns g_Delta(E) per orbit (Delta = 0 free), times the bin-averaged rod profile."""

    orbits = stacking_orbits(lay, delta_max, ops)
    A_par = abs(np.linalg.det(structure.A[:2, :2]))  # in-plane cell area (A^2): a and b lie in the xy plane
    n_col = len(orbits)

    def design(h, widths, projection, operators):
        h = np.asarray(h, float).reshape(-1, 3)
        P = np.eye(3) if projection is None else np.asarray(projection, float)
        w = np.zeros(3) if widths is None else np.asarray(widths, float)
        axis_l = int(np.argmax(np.abs(P[2])))  # the volume axis along c*
        inplane = [a for a in range(3) if a != axis_l]
        f = (np.arange(SUB) + 0.5) / SUB - 0.5
        du = np.array([[x, y] for x in f for y in f])  # (SUB^2, 2) offsets in bin units
        dh = (du * w[inplane]) @ P[:, inplane].T  # (SUB^2, 3) in h
        out = np.zeros((len(h), n_col))
        for W, frac in zip(*operator_weights(operators)):
            hp = h @ W
            rod = np.column_stack([np.rint(hp[:, :2]), hp[:, 2]])
            X, _, _ = stacking_design(rod, lay, orbits, widths=w[axis_l] * abs(P[2, axis_l]), long_range="free")
            prof = np.zeros(len(h))
            for d in dh @ W:
                q = hp + d - rod
                q[:, 2] = 0.0
                Qp = np.linalg.norm(structure.Q(q), axis=1)
                prof += np.exp(-0.5 * (xi * Qp) ** 2)
            prof *= 2 * np.pi * xi**2 / A_par / len(dh)
            out += frac * X * prof[:, None]
        return out

    block = Block("stacking", n_col, parameterize(n_col), design, None, None, "orbit", report=False)
    return block, orbits


def bragg_block(structure, lay, xi, sigma_l, twins=TWINS, drift=DRIFT):
    """
    The long-range (Bragg) term of each twin domain, in the units of the stacking columns.

    A perfect domain with drift t has P_inf_Delta(E) = delta(E, Delta t); summed over all Delta,
    I = s |F_L|^2 Pi n_l sum_m delta(L - L_m), L_m / n_l + h.t integer. Each delta is a Gaussian of
    width sigma_l (r.l.u., with the bin width in quadrature); one column per domain, its coefficient
    s times the domain fraction. Pi is the in-plane profile of the stacking block.
    """

    A_par = abs(np.linalg.det(structure.A[:2, :2]))
    n = lay.n_layers
    t = np.asarray(drift, float)

    def design(h, widths, projection, operators):
        h = np.asarray(h, float).reshape(-1, 3)
        P = np.eye(3) if projection is None else np.asarray(projection, float)
        w = np.zeros(3) if widths is None else np.asarray(widths, float)
        axis_l = int(np.argmax(np.abs(P[2])))
        inplane = [a for a in range(3) if a != axis_l]
        f = (np.arange(SUB) + 0.5) / SUB - 0.5
        dh = (np.array([[x, y] for x in f for y in f]) * w[inplane]) @ P[:, inplane].T
        sig = np.sqrt(sigma_l**2 + (w[axis_l] * abs(P[2, axis_l])) ** 2 / 12)
        out = np.zeros((len(h), len(twins)))
        for c, (W, _) in enumerate(twins):
            hp = h @ np.asarray(W, float)
            rod = np.column_stack([np.rint(hp[:, :2]), hp[:, 2]])
            F2 = np.abs(lay.factor(rod)) ** 2
            prof = np.zeros(len(h))
            for d in dh @ np.asarray(W, float):
                q = hp + d - rod
                q[:, 2] = 0.0
                prof += np.exp(-0.5 * (xi * np.linalg.norm(structure.Q(q), axis=1)) ** 2)
            prof *= 2 * np.pi * xi**2 / A_par / len(dh)
            x = rod[:, 2] / n + rod[:, :2] @ t  # Bragg where x is an integer
            dL = (x - np.rint(x)) * n  # distance to the nearest peak, in L
            comb = n * np.exp(-0.5 * (dL / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
            out[:, c] = F2 * prof * comb
        return out

    return Block("bragg", len(twins), parameterize(len(twins)), design, None, None, "orbit", report=False)


def fit(deltas, xis):
    structure = Structure.from_cif(str(CIF))
    lay = layer(structure, N_LAYERS, Z0)
    ops = layer_operators(lay)
    v = load()
    obs = from_volume(v, structure, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, q_range=Q_RANGE, rings=True,
                      merge=None, twins=TWINS, held_out=HELD_OUT, seed=0)
    if STRONG:
        strong = strong_mask(obs.h, structure, TWINS, *STRONG[:2], tukey=STRONG[2] if len(STRONG) > 2 else None, y=obs.y)
        hm = obs.h[strong]
        obs = obs.select(~strong)
        print(f"{strong.sum()} bins near the strongest Bragg peaks removed", flush=True)
    if SLAB:  # fit only the (0,k,l) slab |h| <= SLAB
        obs = obs.select(np.abs(obs.h[:, 0]) <= SLAB + 1e-6)
        if STRONG:
            hm = hm[np.abs(hm[:, 0]) <= SLAB + 1e-6]
    print(f"{obs.info['bins']} measured bins, {obs.info.get('bragg', 0)} punched -> {len(obs)} observations "
          f"({obs.held.sum()} held out); layer {len(lay.sites.label)} atoms, |G| {len(lay.offsets)}, "
          f"{len(ops)} layer operators", flush=True)
    OUT.mkdir(exist_ok=True)
    for d in deltas:
        for xi in xis:
            block, orbits = stacking_block(structure, lay, d, xi, ops)
            blocks = [block] + ([bragg_block(structure, lay, xi, SIGMA_L)] if SIGMA_L else [])
            model = PairModel(structure, ModelSpec(active=[], r_max=1.0), blocks=blocks)
            pen = None
            if SMOOTH and STRONG:  # curvature along c* under the strong-peak holes (CrCl3 style), <= 40000 rows
                hs = hm[np.random.default_rng(0).permutation(len(hm))[:40000]]
                sig = np.median(obs.sigma[~obs.held]) / (SMOOTH * BRAGG_RADIUS**2)
                pen = dict(h=hs, delta=0.4 * BRAGG_RADIUS, sigma=sig, axes=(0.0, 0.0, 1.0))
                print(f"{len(hs)} smoothness rows (lambda {SMOOTH:g})", flush=True)
            result = model.fit(obs, background="radial", spacing=0.5, ridge=1e-8, rcond=RCOND, smooth=pen)
            g, e = result.refinement.c[:len(orbits)], result.refinement.esd[:len(orbits)]
            if SIGMA_L:
                wb, eb = result.refinement.c[len(orbits):], result.refinement.esd[len(orbits):]
                tot = wb.sum()
                print(f"  Bragg: domains {wb} +- {eb}; fractions {wb / tot}; absolute scale s = {tot:.4g}", flush=True)
            print(f"\nDelta_max {d} xi {xi:g} A sigma_l {SIGMA_L:g} rcond {RCOND}: {len(orbits)} coefficients (rank {result.refinement.rank}), train chi2/N {result.chi2_train:.3f}, "
                  f"held-out chi2/N {result.chi2_test:.3f}", flush=True)
            for k in range(len(orbits)):
                if orbits.delta[k] <= 3:
                    print(f"  {orbits.label(k, lay.offsets):45s} {g[k]:+.4g} +- {e[k]:.2g}")
            planes = plane_cuts(v, structure, model, result, obs.info.get("ring_centers"))
            np.savez_compressed(npz_path(d, xi), l=v.centers[1], h=v.centers[2], k=v.centers[0], **planes, g=g, esd=e, delta=orbits.delta,
                                members=np.array([lay.offsets[m] for m in orbits.members], dtype=object),
                                chi2_train=result.chi2_train, chi2_test=result.chi2_test, xi=xi, delta_max=d)


H_HALF = 0.0  # half-width in h of the (0,k,l) cut (r.l.u.); 0: the single bin nearest h = 0
HK_HALF = 0.2  # half-width in l of the (h,k,1/2) band


def plane_cuts(v, structure, model, result, rings=None, ring_half=0.015):
    """Observed, model and background on (0,k,l), (h,h,l), (h,k,0) and (h,k,1/2), with the fit's punch.

    (0,k,l) is the mean of the bins with |h| <= H_HALF (the whole rod cross-section); (h,h,l) is the diagonal of the
    (k, l, h) grid (equal k and h axes); both are (l, u). The (h,k,l0) planes are the single l bins centred on
    l0, as (k, h); (h,k,1/2) averages the bins with |l - 1/2| <= HK_HALF (between Bragg layers).
    """

    c = v.centers
    out = {}
    # (0,k,l): |h| <= H_HALF, or the single bin nearest h = 0 (H_HALF = 0)
    ih = np.flatnonzero(np.abs(c[2]) <= H_HALF + 1e-6) if H_HALF else [int(np.argmin(np.abs(c[2] - 1e-9)))]
    L_, U = np.meshgrid(c[1], c[0], indexing="ij")
    n = len(c[0])
    cuts = {"0kl": [np.stack([U.ravel(), L_.ravel(), np.full(U.size, c[2][i])], 1) for i in ih],
            "hhl": [np.stack([U.ravel(), L_.ravel(), U.ravel()], 1)]}
    obs = {"0kl": np.nanmean([v.signal[:, :, i].T for i in ih], 0),
           "hhl": np.array([v.signal[i, :, i] for i in range(n)]).T}
    shape = {"0kl": L_.shape, "hhl": L_.shape}
    K, H = np.meshgrid(c[0], c[2], indexing="ij")
    for name, l0, half in (("hk0", 0.0, 0.0), ("hk0.5", 0.5, HK_HALF)):
        il = np.flatnonzero(np.abs(c[1] - l0) <= half + 1e-6) if half else [int(np.argmin(np.abs(c[1] - l0)))]
        cuts[name] = [np.stack([K.ravel(), np.full(K.size, c[1][i]), H.ravel()], 1) for i in il]
        obs[name], shape[name] = np.nanmean([v.signal[:, i, :] for i in il], 0), K.shape
    from rmc_discord.pairs.selection import bragg_mask

    for name, ws in cuts.items():
        calc, bkg, hole, ring = 0.0, 0.0, False, False
        for w in ws:
            hp = w @ v.W.T
            calc = calc + model.predict(result, hp, widths=v.widths, projection=v.W) / len(ws)
            bkg = bkg + (result.background(hp) @ result.refinement.background) / len(ws)
            Q = np.linalg.norm(structure.Q(hp), axis=1)
            m = (Q < Q_RANGE[0]) | (Q > Q_RANGE[1])
            if BRAGG_RADIUS:
                m |= bragg_mask(hp, structure, BRAGG_RADIUS, domains=[R for R, _ in TWINS])
            if STRONG:
                m |= strong_mask(hp, structure, TWINS, *STRONG[:2])  # sphere outline (adaptive punch not drawn)
            r = np.zeros(len(Q), bool)
            for q0 in (() if rings is None else np.ravel(rings)):  # the fit's ring shells (bin 0.01, dilated by one)
                r |= np.abs(Q - q0) < ring_half
            hole, ring = hole | m | r, ring | r
        out[f"obs_{name}"], out[f"calc_{name}"] = obs[name], calc.reshape(shape[name])
        out[f"bkg_{name}"], out[f"hole_{name}"] = bkg.reshape(shape[name]), np.broadcast_to(hole, calc.shape).reshape(shape[name])
        out[f"ring_{name}"] = np.broadcast_to(ring, calc.shape).reshape(shape[name])
    return out


PLANE = "hk0.5"  # panel (b): "hk0.5" (diffuse only, no Bragg) or "hk0"
SLAB = 0.0  # fit only |h| <= SLAB (0: the whole volume)
SMOOTH = 0.0  # smoothness weight lambda along c* under the strong-peak holes (0: off)
MASKS = False  # True: fit holes on calc (a), punch outlines (b), ring shells on obs
VMAX = 0.02  # top of the diffuse colour scale (arb. unit)


def registry(f):
    """g_R(Delta) and g_M(Delta), summed over each class's offsets, relative to the in-register Delta = 0 term."""

    g, e, delta, members = f["g"], f["esd"], f["delta"], f["members"]
    is_R = np.array([len(m) == 1 and np.allclose(np.sort(np.round(np.asarray(m)[0] * 3) % 3), [1, 2]) for m in members])
    mult = np.array([len(m) for m in members], float)
    D = np.unique(delta)
    gR = np.array([np.sum((mult * g)[(delta == d) & is_R]) for d in D])
    gM = np.array([np.sum((mult * g)[(delta == d) & ~is_R]) for d in D])
    eR = np.array([np.sqrt(np.sum((mult * e)[(delta == d) & is_R] ** 2)) for d in D])
    eM = np.array([np.sqrt(np.sum((mult * e)[(delta == d) & ~is_R] ** 2)) for d in D])
    g00 = -(gR[0] + gM[0])  # g_0(0) by the sum rule
    return D, gR / g00, eR / abs(g00), gM / g00, eM / abs(g00)


PDF_SIGMA = (0.25, 0.4)  # Gaussian broadening (in-plane, along z) of the interlayer maps, A (cf. ~0.3 A resolution)


def stacking_pdf(f, structure, lay, deltas=(0, 1, 2, 3), n=181):
    """In-plane maps of the stacking pair correlation at z = Delta c / n_layers.

    Rigid layers: the map at separation Delta is sum_E g_Delta(E) P_L(r - E - Delta c/n), where P_L is the
    Patterson function of one layer (b_i b_j at x_j - x_i) and E runs over the |G| layer offsets; g_Delta(0)
    follows from the sum rule sum_E g_Delta(E) = 0. The same construction as the shifted z = 0 copies of a
    3D-DeltaPDF (Sears et al. 2023), with the weights refined.
    """

    g, delta, members = f["g"], f["delta"], f["members"]
    x, b = np.asarray(lay.sites.x, float), np.asarray(lay.sites.b, float).real
    A = np.asarray(structure.A, float)
    uv = (np.arange(n) / (n - 1))
    U, V = np.meshgrid(uv, uv, indexing="ij")
    grid = np.stack([U.ravel(), V.ravel()], 1)
    d = x[None, :, :] - x[:, None, :]  # x_j - x_i
    w = (b[:, None] * b[None, :]).ravel()
    d = d.reshape(-1, 3)
    sp, sz = PDF_SIGMA
    maps = {}
    for D in deltas:
        terms = [(np.asarray(m, float), g[k]) for k, m in enumerate(members) if delta[k] == D]
        g0 = -sum(len(E) * c for E, c in terms)
        terms.append((np.zeros((1, 2)), g0))
        rho = np.zeros(len(grid))
        for E, c in terms:
            for e in E:
                for dv, wv in zip(d, w):
                    dz = dv[2] * A[2, 2]  # height of the pair vector above the cut plane z = Delta c / n
                    fz = np.exp(-0.5 * (dz / sz) ** 2)
                    if fz < 1e-3:
                        continue
                    r = grid - (dv[:2] + e)
                    for i in (-1, 0, 1):
                        for j in (-1, 0, 1):
                            q = r + (i, j)
                            xy = q @ A[:2, :2].T
                            rho += c * wv * fz * np.exp(-0.5 * np.sum(xy**2, 1) / sp**2)
        maps[D] = rho.reshape(U.shape)
    scale = np.abs(maps[deltas[0]]).max()
    return U, V, {D: m / scale for D, m in maps.items()}


def plot_pdf(d, xi, deltas=(0, 1, 2, 3)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = np.load(npz_path(d, xi), allow_pickle=True)
    structure = Structure.from_cif(str(CIF))
    lay = layer(structure, N_LAYERS, Z0)
    U, V, maps = stacking_pdf(f, structure, lay, deltas)
    A = np.asarray(structure.A, float)
    X, Y = A[0, 0] * U + A[0, 1] * V, A[1, 1] * V
    vmax = max(np.abs(m).max() for D, m in maps.items() if D > 0)
    figstyle.apply(3.4 * len(deltas))
    fig, axs = plt.subplots(1, len(deltas), figsize=(3.4 * len(deltas), 3.4))
    for ax, D, lab in zip(axs, deltas, "abcdefgh"):
        im = ax.pcolormesh(X, Y, maps[D], cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud", rasterized=True)
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) @ A[:2, :2].T
        ax.plot(corners[:, 0], corners[:, 1], "k", lw=1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(rf"$\Delta = {D}$, $z = {D}c/3$" if D else r"$\Delta = 0$, $z = 0$", fontsize="medium")
        ax.text(0.0, 1.02, f"({lab})", transform=ax.transAxes, fontsize="large", va="bottom")
    cb = fig.colorbar(im, ax=axs, shrink=0.75, pad=0.02, label="pair correlation (arb. unit)")
    out = OUT / npz_path(d, xi).name.replace("rucl3_fit", "rucl3_pdf").replace(".npz", ".png")
    figstyle.save(fig, out)
    print(f"wrote {out}; Delta=0 map clipped at {vmax:.2f} of its maximum")


QUADRANTS_D = {0: (1, 1), 1: (-1, 1), 2: (-1, -1), 3: (1, -1)}  # Delta -> sector (sign u, sign v) along a, b: counterclockwise from +a +b
PAIR_L = 6.0  # half-width of the pair panel, A
PAIR_EXTENT = 1.0  # sector size along a and b (l.u.)
PAIR_ASPECT = 1.45  # width / height of the pair panel
PAIR_CLIP = 0.4  # colour (and marker size) limit of g_Delta(E) / g_0(0)


def registry_pairs(f):
    """{Delta: {(i, j): (g, esd)}} for the layer offsets E = (i, j)/3, relative to g_0(0) (E = 0 by the sum rule)."""

    g, e, delta, members = f["g"], f["esd"], f["delta"], f["members"]
    out = {}
    for D in np.unique(delta):
        vals = {}
        k = np.flatnonzero(delta == D)
        for i in k:
            for E in np.asarray(members[i], float):
                if D == 0:  # one coefficient for D and -D (the design counts each +-D pair once)
                    for sgn in (1, -1):
                        vals[tuple(int(x) for x in np.rint(sgn * E * 3) % 3)] = (g[i] / 2, e[i] / 2)
                else:
                    vals[tuple(int(x) for x in np.rint(E * 3) % 3)] = (g[i], e[i])
        g0 = -sum(len(members[i]) * g[i] for i in k)
        e0 = np.sqrt(sum((len(members[i]) * e[i]) ** 2 for i in k))
        vals[(0, 0)] = (g0, e0)
        out[int(D)] = vals
    ref = out[0][(0, 0)][0]
    return {D: {E: (v / ref, s / abs(ref)) for E, (v, s) in vals.items()} for D, vals in out.items()}


def pair_axes(fig, rect, structure):
    """Floating axes skewed along a and b (ticks in l.u.), data coordinates Cartesian in units of a."""

    from matplotlib.transforms import Affine2D
    from mpl_toolkits.axisartist import floating_axes
    from mpl_toolkits.axisartist.grid_finder import DictFormatter, FixedLocator

    A = np.asarray(structure.A, float)[:2, :2]
    A = A / np.linalg.norm(A[:, 0])
    T = np.eye(3)
    T[:2, :2] = A  # (u, v) -> (x, y)
    c = PAIR_EXTENT
    ticks = [-2 / 3, -1 / 3, 0, 1 / 3, 2 / 3]  # the layer offsets
    names = {-2 / 3: r"$-\frac{2}{3}$", -1 / 3: r"$-\frac{1}{3}$", 0: "0", 1 / 3: r"$\frac{1}{3}$", 2 / 3: r"$\frac{2}{3}$"}
    helper = floating_axes.GridHelperCurveLinear(Affine2D(T), extremes=(-c, c, -c, c),
                                                 grid_locator1=FixedLocator(ticks), grid_locator2=FixedLocator(ticks),
                                                 tick_formatter1=DictFormatter(names), tick_formatter2=DictFormatter(names))
    ax = fig.add_axes(rect, axes_class=floating_axes.FloatingAxes, grid_helper=helper)
    ax.set_aspect("equal")
    ax.axis["bottom"].label.set_text(r"$[1,0,0]$ (l.u.)")
    ax.axis["left"].label.set_visible(False)  # written horizontally beside the b edge instead
    ax.axis["left"].major_ticklabels.set_visible(False)  # horizontal labels drawn below
    ax.axis["bottom"].major_ticklabels.set_fontsize("medium")
    for t in ticks:
        ax.text(*(A @ (-c, t) + np.array([-0.07, 0])), names[t], ha="right", va="center", fontsize="medium")
    xy = A @ (-c - 0.45, 0)
    ax.text(*xy, r"$[0,1,0]$" + "\n(l.u.)", ha="center", va="center", fontsize="medium")
    return ax


def pair_quadrants(ax, f, structure, cmap="bwr", cells=1):
    """Registry pair correlations g_Delta(E) at the in-plane offset vectors, one parallelogram sector per Delta.

    The plane is split along a and b through the origin; the sector (sign u, sign v) of the fractional
    coordinates holds ``cells`` x ``cells`` unit cells of offsets for one Delta (QUADRANTS_D, counterclockwise
    from +a +b). Disc area is proportional to |g|; discs on a dividing line are split along it.
    """

    from matplotlib.colors import Normalize
    from matplotlib.patches import Wedge
    import matplotlib
    import matplotlib.cm as mcm

    vals = registry_pairs(f)
    A = np.asarray(structure.A, float)[:2, :2]
    a_len = np.linalg.norm(A[:, 0])
    A = A / a_len  # lattice units
    ang_b = np.degrees(np.arctan2(A[1, 1], A[0, 1]))  # direction of b (120 deg)
    norm = Normalize(-PAIR_CLIP, PAIR_CLIP)
    cm = matplotlib.colormaps[cmap]
    rmax = 0.42 / 3  # just under half the offset spacing a/3
    # angular range of each sector at the origin, and of the half-discs on the a and b lines
    sector = {(1, 1): (0, ang_b), (-1, 1): (ang_b, 180), (-1, -1): (180, 180 + ang_b), (1, -1): (180 + ang_b, 360)}
    n = 3 * cells
    for i in range(-n + 1, n):  # the outer frame repeats the dividing lines: left out
        for j in range(-n + 1, n):
            x, y = A @ (np.array([i, j]) / 3)
            for D, (su, sv) in QUADRANTS_D.items():
                if D not in vals or su * i < 0 or sv * j < 0:
                    continue
                v, _ = vals[D].get((i % 3, j % 3), (np.nan, 0))
                if not np.isfinite(v):
                    continue
                if i == 0 and j == 0:
                    t1, t2 = sector[(su, sv)]
                elif j == 0:  # on the a line: the half facing the sector
                    t1, t2 = (0, 180) if sv > 0 else (180, 360)
                elif i == 0:  # on the b line
                    t1, t2 = (ang_b - 180, ang_b) if su > 0 else (ang_b, ang_b + 180)
                else:
                    t1, t2 = 0, 360
                r = rmax * np.sqrt(min(abs(v) / PAIR_CLIP, 1.0))
                if r < 0.003:
                    continue
                ax.add_patch(Wedge((x, y), r, t1, t2, fc=cm(norm(v)), ec="none", zorder=2 + min(abs(v) / PAIR_CLIP, 1)))
    # dividing lines along a and b (the frame and ticks are the skewed axes, see pair_axes)
    c = PAIR_EXTENT
    for d in (np.array([1, 0]), np.array([0, 1])):
        p = np.array([-c * d, c * d]) @ A.T
        ax.plot(p[:, 0], p[:, 1], color="0.5", lw=0.6, ls="--", zorder=1)
    for D, (su, sv) in QUADRANTS_D.items():  # in the margin of each sector, between the outer discs
        ax.text(*(A @ (su * 0.5, sv * (c - 0.12))), rf"$\Delta = {D}$", fontsize="medium", ha="center", va="center", zorder=6)
    return mcm.ScalarMappable(norm=norm, cmap=cm)


HEX_ASPECT = (2 * 5 / 6 + 0.76) / (np.sqrt(3) * 5 / 6 + 0.4)  # width / height of the hexagon panel
HEX_EXTENT = 5 / 6  # circumradius of the hexagon (l.u.): half an offset spacing beyond the outermost discs


def pair_hexagon(ax, f, structure, cmap="bwr", deltas=(0, 1, 2)):
    """Registry pair correlations g_Delta(E) in three 120-degree sectors, one per Delta.

    The plane is split along a, b and -a-b. Sector k is spanned by d_k and d_{k+1}
    (d = a, b, -a-b), holds one unit cell of offsets (p d_k + q d_{k+1}) / 3, p, q = 0, 1, 2, and shows
    Delta = deltas[k]: counterclockwise from +a. The three sectors tile a hexagon. Disc area is
    proportional to |g|; discs on a dividing line are split along it, the origin into three 120-degree wedges.
    """

    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon, Wedge
    import matplotlib
    import matplotlib.cm as mcm

    vals = registry_pairs(f)
    A = np.asarray(structure.A, float)[:2, :2]
    A = A / np.linalg.norm(A[:, 0])  # lattice units
    F = [np.array([1, 0]), np.array([0, 1]), np.array([-1, -1])]  # fractional d_k
    d = [A @ x for x in F]  # Cartesian d_k
    ang = [np.degrees(np.arctan2(v[1], v[0])) % 360 for v in d]
    norm = Normalize(-PAIR_CLIP, PAIR_CLIP)
    cm = matplotlib.colormaps[cmap]
    rmax = 0.42 / 3  # just under half the offset spacing a/3
    for k, D in enumerate(deltas):
        if D not in vals:
            continue
        k1 = (k + 1) % 3
        t0 = ang[k]
        for p in range(3):
            for q in range(3):
                i, j = p * F[k] + q * F[k1]
                v, _ = vals[D].get((i % 3, j % 3), (np.nan, 0))
                if not np.isfinite(v):
                    continue
                x, y = (p * d[k] + q * d[k1]) / 3
                if p == 0 and q == 0:
                    t1, t2 = t0, t0 + 120
                elif q == 0:  # on the d_k line: the half facing the sector
                    t1, t2 = t0, t0 + 180
                elif p == 0:  # on the d_{k+1} line
                    t1, t2 = t0 - 60, t0 + 120
                else:
                    t1, t2 = 0, 360
                r = rmax * np.sqrt(min(abs(v) / PAIR_CLIP, 1.0))
                if r < 0.003:
                    continue
                ax.add_patch(Wedge((x, y), r, t1, t2, fc=cm(norm(v)), ec="none", zorder=2 + min(abs(v) / PAIR_CLIP, 1)))
    c = HEX_EXTENT
    corners = [c * d[0], c * (d[0] + d[1]), c * d[1], c * (d[1] + d[2]), c * d[2], c * (d[2] + d[0])]
    ax.add_patch(Polygon(corners, closed=True, fc="none", ec="k", lw=0.8, zorder=5))
    names = {1: r"$\frac{1}{3}$", 2: r"$\frac{2}{3}$"}
    for k in range(3):
        k1 = (k + 1) % 3
        ax.plot(*np.array([[0, 0], c * d[k]]).T, color="0.5", lw=0.6, ls="--", zorder=1)  # dividing line
        # ticks on the two outer edges of sector k, at the offset rows (labels: offset along the edge)
        for start, along, toward in ((c * d[k], d[k1], d[k]), (c * d[k1], d[k], d[k1])):
            mid = start + along * c / 2
            nrm = mid / np.linalg.norm(mid)  # outward normal of the edge
            for m in (1, 2):
                xy = start + along * m / 3
                ax.plot(*np.array([xy, xy - 0.035 * nrm]).T, color="k", lw=0.8, zorder=5)
                ax.text(*(xy + 0.07 * nrm), names[m], fontsize="small", ha="center", va="center")
            for m in (1, 3):  # minor ticks halfway between the offset rows
                xy = start + along * m / 6
                ax.plot(*np.array([xy, xy - 0.02 * nrm]).T, color="k", lw=0.6, zorder=5)
    hkl = [r"$[1,0,0]$", r"$[0,1,0]$", r"$[\bar{1},\bar{1},0]$"]
    for k, D in enumerate(deltas):
        u = d[k] / np.linalg.norm(d[k])
        ax.text(*((c + 0.17) * u), hkl[k], fontsize="medium", ha="center", va="center")  # direction of the dividing line
        w = d[k] + d[(k + 1) % 3]
        w = w / np.linalg.norm(w)
        ax.text(*((c + 0.17) * w), rf"$\Delta = {D}$", fontsize="medium", ha="center", va="center")  # beyond the outer vertex
    ax.set_aspect("equal")
    ax.set_xlim(-c - 0.38, c + 0.38)
    ax.set_ylim(-c * np.sqrt(3) / 2 - 0.2, c * np.sqrt(3) / 2 + 0.2)
    ax.axis("off")
    return mcm.ScalarMappable(norm=norm, cmap=cm)


def plot(d, xi, panel_b=False, pairs=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(npz_path(d, xi), allow_pickle=True)
    structure = Structure.from_cif(str(CIF))
    a_len, _, c_len = structure.cell[:3]
    astar, cstar = 2 / (a_len * np.sqrt(3)), 1 / c_len  # |a*|, |c*| (1/A, no 2 pi)
    u, l = f["k"], f["l"]
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)
    norm = Normalize(0, VMAX, clip=True)
    W = 16 if panel_b else 11
    W += 9.6 if pairs else 0
    figstyle.apply(W)
    fig = plt.figure(figsize=(W, 5.6))
    fx = 16 / W  # keep panel sizes in inches when (b) is dropped

    # (a) (0,k,l): calc with the fit's holes left, obs with only the Al ring shells removed right
    ax = fig.add_axes([0.04 * fx, 0.12, 0.22 * fx, 0.8])
    U, _ = np.meshgrid(u, l)
    calc = np.where(f["hole_0kl"] & MASKS, np.nan, f["calc_0kl"] - f["bkg_0kl"])
    obs = np.where(f["ring_0kl"] & MASKS, np.nan, f["obs_0kl"] - f["bkg_0kl"])
    img = np.where(U < 0, calc, obs)
    im = ax.pcolormesh(u, l, img, norm=norm, cmap="viridis", shading="nearest", rasterized=True)
    ax.axvline(0, color="w", lw=0.8, ls="--")
    ax.set(xlim=(u[0], u[-1]), ylim=(l[0], l[-1]), xlabel="$[0,k,0]$ (r.l.u.)", ylabel="$[0,0,l]$ (r.l.u.)")
    ax.set_aspect(cstar / astar)
    panels = [ax]

    # (b) (h,k,l0) in orthogonal hexagonal axes: h a* + k b* = (h + k/2) [1,0,0] + (k/2) [-1,2,0];
    # calc is shown everywhere (a prediction inside the punches, outlined), obs without the ring shells
    if panel_b:
        ax = fig.add_axes([0.31, 0.12, 0.22, 0.8])
        K, H = np.meshgrid(f["k"], f["h"], indexing="ij")
        X, Y = H + K / 2, K / 2
        calc = f[f"calc_{PLANE}"] - f[f"bkg_{PLANE}"]
        obs = np.where(f[f"ring_{PLANE}"] & MASKS, np.nan, f[f"obs_{PLANE}"] - f[f"bkg_{PLANE}"])
        img = np.where(X < 0, calc, obs)
        ax.pcolormesh(X, Y, img, norm=norm, cmap="viridis", shading="nearest", rasterized=True)
        punch = (f[f"hole_{PLANE}"] & ~f[f"ring_{PLANE}"]).astype(float)
        if MASKS:
            ax.contour(X, Y, np.where(X < 0, punch, np.nan), levels=[0.5], colors="w", linewidths=0.6, linestyles=":")
        ax.axvline(0, color="w", lw=0.8, ls="--")
        ax.set(xlim=(X.min(), X.max()), ylim=(Y.min(), Y.max()), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[-k,2k,0]$ (r.l.u.)")
        ax.set_aspect(np.sqrt(3))
        lval = {"hk0": "$l=0$", "hk0.5": rf"$|l-\frac{{1}}{{2}}|\leq{HK_HALF:g}$"}[PLANE]
        ax.text(0.5, 1.01, lval, transform=ax.transAxes, ha="center", va="bottom", fontsize="medium")
        panels.append(ax)
    for ax in panels:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.text(0.03, 0.985, r"$I_\mathrm{calc}$", transform=ax.transAxes, ha="left", va="top", fontsize="medium", bbox=box)
        ax.text(0.97, 0.985, r"$I_\mathrm{obs}$", transform=ax.transAxes, ha="right", va="top", fontsize="medium", bbox=box)
    fig.canvas.draw()
    pb = panels[-1].get_position()
    cb = fig.colorbar(im, cax=fig.add_axes([pb.x1 + 0.01 * fx, panels[0].get_position().y0, 0.01 * fx, panels[0].get_position().height]),
                      label="Intensity, $I$ (arb. unit)")
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    inch = 1 / W
    if pairs:  # (b) registry pair correlations, one quadrant per Delta
        fig.canvas.draw()
        pa = panels[0].get_position()
        side = pa.height * 5.6 * inch * HEX_ASPECT  # as tall as (a), wide enough for the hexagon
        x0 = cb.ax.get_position().x1 + 1.9 * inch
        axp = fig.add_axes([x0, pa.y0, side, pa.height])
        sm = pair_hexagon(axp, f, structure)
        cbp = fig.colorbar(sm, cax=fig.add_axes([x0 + side + 0.95 * inch, pa.y0, 0.15 * inch, pa.height]),
                           label=r"$g_\Delta(\mathbf{E}) / g_0(\mathbf{0})$")
        cbp.ax.yaxis.set_minor_locator(AutoMinorLocator())
        cb_last = cbp
    else:
        cb_last = cb

    ax = fig.add_axes([0.63, 0.14, 0.35, 0.76])
    D, gR, eR, gM, eM = registry(f)
    ax.axhline(0, color="k", lw=0.6)
    ax.errorbar(D[1:], gR[1:], eR[1:], fmt="o-", ms=5, color="C3", capsize=0, label=r"R registry, $E=\pm\boldsymbol{t}$")
    ax.errorbar(D[1:], gM[1:], eM[1:], fmt="s-", ms=5, color="C0", capsize=0, label="monoclinic-type registry")
    ax.set(xlabel=r"layer separation $\Delta$", ylabel=r"$g_\Delta / g_0(\boldsymbol{0})$", xlim=(0.5, D[-1] + 0.5))
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend()
    # align (c) with the height of (a) and put all panel labels on one line
    fig.canvas.draw()
    pa, pb = panels[0].get_position(), panels[-1].get_position()
    x0 = cb_last.ax.get_position().x1 + 3.0 * inch
    ax.set_position([x0, pa.y0, 0.98 - x0, pa.height])
    pc = ax.get_position()
    labels = [(pa.x0 - 0.64 * inch, "(a)")] + ([(pb.x0 - 0.04, "(b)")] if panel_b else [])
    if pairs:
        labels.append((axp.get_position().x0 - 0.75 * inch, "(" + "bc"[panel_b] + ")"))
    labels.append((pc.x0 - 0.95 * inch, "(" + "bcd"[panel_b + pairs] + ")"))
    for x, lab in labels:
        fig.text(x, pa.y1 + 0.01, lab, ha="left", va="bottom", fontsize="large")
    out = OUT / npz_path(d, xi).name.replace("rucl3_fit", "rucl3_figure").replace(".npz", ("" if panel_b else "_ac") + ("_pairs" if pairs else "") + ".png")
    figstyle.save(fig, out)
    for k in range(len(D)):
        print(f"  Delta {D[k]:2d}  g_R {gR[k]:+.3f} +- {eR[k]:.3f}  g_M {gM[k]:+.3f} +- {eM[k]:.3f}")
    print(f"wrote {out}; held-out chi2/N {float(f['chi2_test']):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot", "pdf"])
    p.add_argument("--deltas", default="6")
    p.add_argument("--xi", default="21")  # refined by profile least squares: 20.9(5) A
    p.add_argument("--sigma-l", type=float, default=SIGMA_L, help="Bragg resolution along l (r.l.u.; 0: no Bragg term)")
    p.add_argument("--rcond", type=float, default=0.0, help="normalized singular-value cutoff (0: none)")
    p.add_argument("--slab", type=float, default=SLAB, help="fit only the (0,k,l) slab |h| <= SLAB")
    p.add_argument("--smooth", type=float, default=SMOOTH, help="smoothness weight lambda under the strong-peak holes")
    p.add_argument("--strong", default=",".join(f"{x:g}" for x in STRONG), help="fraction,radius[,tukey] of the strong-peak punch (tukey: adaptive, RMC-style)")
    p.add_argument("--bragg", type=float, default=BRAGG_RADIUS, help="Bragg punch radius (1/A)")
    p.add_argument("--tukey", type=float, default=OUTLIER, help="Tukey fence inside the punch (0: the whole sphere)")
    a = p.parse_args()
    BRAGG_RADIUS, OUTLIER = a.bragg, (a.tukey or None)
    RCOND = a.rcond or None
    SIGMA_L = a.sigma_l
    STRONG = tuple(float(x) for x in a.strong.split(",")) if a.strong else None
    SMOOTH = a.smooth
    SLAB = a.slab
    if a.stage == "fit":
        fit([int(x) for x in a.deltas.split(",")], [float(x) for x in a.xi.split(",")])
    elif a.stage == "pdf":
        plot_pdf(int(a.deltas.split(",")[0]), float(a.xi.split(",")[0]))
    else:
        for panel_b in (False,):  # (True,) adds the (h,k,1/2) panel
            plot(int(a.deltas.split(",")[0]), float(a.xi.split(",")[0]), panel_b)
