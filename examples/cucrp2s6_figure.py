"""CuCrP2S6 paper figure: Cu+ occupancy correlations at 230 K (single-crystal X-ray, Mo).

Two stages, so the plot can be tuned without refitting:

    python examples/cucrp2s6_figure.py fit  [--r 6,9,12] [--likelihood poisson] [--size]
    python examples/cucrp2s6_figure.py plot [--r 12]

Above T* ~ 155 K the average structure is the paraelectric C2/c phase: every
CuS6 octahedron has an up and a down Cu site (one 8f position, Cu1, 2.74 A
apart, each half occupied; Guo et al., Adv. Sci. 2026). A cluster distance
of 3 A makes the pair exclusive, so the occupancy of each octahedron sums to
one and the up-down correlation is fixed at -1/4: it sets the absolute scale.
The refined coefficients are <dn_i dn_j> of the Cu sites per pair orbit,
with X-ray form factors.

The volume comes from the maximum-likelihood reduction (I = N/E, Poisson
sigma), so the counts N and exposures E are recovered exactly and the fit can
model the counts as Poisson with mean E (model + background). The data are
2/m symmetrized (one bin per Laue orbit). Stacking faults give sharp rods
along l at h + k even, k != 3n, which no Cu correlation describes: they are
masked. Bragg peaks are punched with Tukey's fences.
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
from rmc_discord.pairs.workflow import ModelSpec, PairModel

ROOT = Path.home() / "git/discordant-parsimony/local_data/CuCrP2S6_230K"
OUT = Path("results")
CLUSTER = 3.0  # A: groups the up and down Cu sites of an octahedron (2.74 A apart)
BRAGG_RADIUS = 0.25  # 1/A: the peaks are elongated, with strong tails
OUTLIER = 1.5  # Tukey's fences within each Bragg sphere
Q_RANGE = (0.6, np.inf)  # 1/A
ROD = (0.05, 0.1)  # half-widths in h and k (r.l.u.) of the masked stacking-fault rods
HELD_OUT = 0.5
KNOTS = 0.5  # 1/A, radial background
PLANES_L = (0, 2)  # (h,k,L) planes saved for the figure
LIKELIHOOD = "poisson"
TAG = f"_tk{OUTLIER or 0:g}_b{BRAGG_RADIUS:g}_q{Q_RANGE[0]:g}"
NEIGHBOURS = ["S1", "S2", "S3"]  # fully occupied sites displaced by the Cu occupancy (--neighbours R)
NB_TAG = "".join(sorted({x.rstrip("0123456789") for x in NEIGHBOURS}))  # "S"; "PS" with P1
SMOOTH = 0.3  # smoothness weight under the Bragg holes: removes the model's peaks there for +0.002 held-out chi2/N
SMOOTH_LENGTH = BRAGG_RADIUS  # 1/A, sets the units of the smoothness weight lambda (--smooth)
SMOOTH_DELTA = 0.4 * BRAGG_RADIUS  # 1/A, central-difference step
npz_path = lambda r, size=False, lik=LIKELIHOOD, br=0, nb=0, sm=0: OUT / (
    f"cucrp2s6_fit_{r:g}A{'_size' if size else ''}{f'_br{br:g}' if br else ''}{f'_nb{NB_TAG}{nb:g}' if nb else ''}"
    f"{f'_s{sm:g}' if sm else ''}_{lik[0]}{TAG}.npz")


def rod_mask(v, half_widths=ROD):
    """Bins on the stacking-fault rods (h, k) along l: h + k even, k != 3n."""

    h, k = v.centers[:2]
    H, K = np.meshgrid(h, k, indexing="ij")
    hi, ki = np.rint(H), np.rint(K)
    on = (np.abs(H - hi) < half_widths[0]) & (np.abs(K - ki) < half_widths[1])
    on &= ((hi + ki) % 2 == 0) & (ki % 3 != 0)
    return np.broadcast_to(on[:, :, None], v.shape)


def load():
    v = vol.load(ROOT / "CuCrP2S6_230K_norm.nxs")
    counts, exposure = vol.poisson_counts(v)
    rods = rod_mask(v)
    signal = np.where(rods, np.nan, v.signal)
    return vol.Volume(signal=signal, variance=v.variance, edges=v.edges, W=v.W), counts, exposure, rods


def setup():
    crystal = Crystal.from_cif(str(ROOT / "CuCrP2S6.cif"))
    return Structure.from_crystal(crystal)


def punched(volume, structure):
    """The fit's Bragg mask on the volume grid (same Q range and Tukey fences as from_volume)."""

    from rmc_discord.pairs.selection import bragg_mask

    valid = np.isfinite(volume.signal) & np.isfinite(volume.variance) & (volume.variance > 0)
    index = np.argwhere(valid)
    h = volume.hkl(index)
    Q = np.linalg.norm(structure.Q(h), axis=1)
    keep = (Q >= Q_RANGE[0]) & (Q <= Q_RANGE[1])
    near = np.zeros(len(h), bool)
    near[keep] = bragg_mask(h[keep], structure, BRAGG_RADIUS, values=volume.signal[valid][keep], outlier=OUTLIER)
    out = np.zeros(volume.signal.shape, bool)
    out[tuple(index[near].T)] = True
    return out


def fit(r_values, size=False, likelihood=LIKELIHOOD, breathing=0.0, neighbours=0.0, smooth=0.0):
    structure = setup()
    t0 = time.time()
    v, counts, exposure, rods = load()
    poisson = likelihood == "poisson"
    obs = from_volume(v, structure, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, q_range=Q_RANGE,
                      merge="first", held_out=HELD_OUT, seed=0,
                      counts=counts if poisson else None, exposure=exposure if poisson else None)
    print(f"{obs.info['bins']} measured bins, {obs.info['bragg']} punched, rods {rods.mean():.4f} -> {len(obs)} "
          f"observations ({obs.held.sum()} held out); {time.time() - t0:.0f} s", flush=True)

    c = v.centers
    bragg = punched(v, structure)
    planes = {}
    for L in PLANES_L:
        i = np.argmin(np.abs(c[2] - L))
        H, K = np.meshgrid(c[0], c[1], indexing="ij")
        w = np.stack([H.ravel(), K.ravel(), np.full(H.size, c[2][i])], 1)
        planes[f"l{L:g}"] = (w, H.shape, v.signal[:, :, i], bragg[:, :, i] | rods[:, :, i])

    pen = None
    if smooth:  # isotropic smoothness under the Bragg holes: the model passes smoothly beneath them
        from rmc_discord.pairs.selection import canonical, laue_operators

        hm = np.unique(canonical(v.hkl(np.argwhere(bragg)), structure, operators=laue_operators(structure)), axis=0)
        sigma = np.median(obs.sigma[~obs.held]) / (smooth * SMOOTH_LENGTH**2)
        pen = dict(h=hm, delta=SMOOTH_DELTA, sigma=sigma)
        print(f"{len(hm)} independent Bragg-hole bins for the smoothness rows (lambda {smooth:g})", flush=True)

    OUT.mkdir(exist_ok=True)
    for r_max in r_values:
        t = time.time()
        spec = ModelSpec(active=["Cu1"], r_max=r_max, cluster_distance=CLUSTER, size_effect=size, radiation="xray",
                         neighbours=NEIGHBOURS if neighbours else None, neighbour_r_max=neighbours or None)
        model = PairModel(structure, spec)
        if breathing:  # PS3 breathing coupled to the Cu occupancy (examples/breathing.py)
            import breathing as br

            block, terms = br.block(model, "Cu1", "P1", ["S1", "S2", "S3"], breathing)
            model.blocks.append(block)
            print(f"breathing: {terms['n']} Cu-P orbits to {breathing:g} A ({len(terms['i'])} Cu-S terms)", flush=True)
        result = model.fit(obs, background="radial", spacing=KNOTS, likelihood=likelihood, smooth=pen)
        extra = f", deviance/N {result.stats['deviance'] / result.n_train:.3f}" if result.stats else ""
        print(f"\nr_max {r_max:g} A{' +size' if size else ''}{f' +{NB_TAG} displacement to {neighbours:g} A' if neighbours else ''} ({likelihood}): {model.n_coefficients} coefficients "
              f"({model.n_free} free), train chi2/N {result.chi2_train:.3f}, held-out chi2/N {result.chi2_test:.3f}"
              f"{extra}, scale {result.refinement.scale:.4g} +- {result.refinement.scale_esd:.2g} "
              f"({time.time() - t:.0f} s)", flush=True)
        for note in result.notes:
            print("  warning:", note)
        tables = model.tables(result)
        table = tables["occupancy"]
        sh = table.shells()
        for k in np.argsort(sh["distance"])[:12]:
            print(f"  {sh['label'][k]:12s} {sh['distance'][k]:7.3f} A  {sh['value'][k]:10.4f} +- {sh['error'][k]:.2g}")
        for name in ("size effect", "neighbour size effect"):  # along the bond (A), nearest pairs
            if name in tables:
                tab = tables[name]
                d = np.linalg.norm(np.asarray(tab.r), axis=1)
                print(f"  {name} (along the bond, A):")
                seen = set()
                for k in np.argsort(d):
                    key = (tab.labels[k], round(d[k], 3))
                    if key in seen or len(seen) >= 12:
                        continue
                    seen.add(key)
                    print(f"    {tab.labels[k]:12s} {d[k]:7.3f} A  {tab.value[k]:+.4f} +- {tab.error[k]:.2g}")
        if breathing:
            k0 = result.offsets[model.blocks.index(block)]
            beta, esd = result.refinement.c[k0:k0 + block.n], result.refinement.esd[k0:k0 + block.n]
            order = np.argsort(terms["distance"])
            print("  breathing <dn_Cu eps_PS3> (A):")
            for k in order[:10]:
                print(f"    Cu-P {terms['distance'][k]:6.3f} A  {beta[k]:+.4f} +- {esd[k]:.2g}")
        save = dict(h=c[0], k=c[1], l=c[2], r_max=r_max, chi2_train=result.chi2_train, chi2_test=result.chi2_test,
                    n_coefficients=model.n_coefficients)
        for key, (w, shape, o, b) in planes.items():
            save[f"obs_{key}"], save[f"bragg_{key}"] = o, b
            save[f"calc_{key}"] = model.predict(result, w @ v.W.T, widths=v.widths, projection=v.W).reshape(shape)
            hw = w @ v.W.T
            ref = result.refinement  # the intensity is linear: each channel's own term, scale * A_block c_block
            for block, cols, start in zip(model.blocks, model._block_columns(hw, v.widths, v.W), result.offsets):
                save[f"part_{key}_{block.name.replace(' ', '_')}"] = \
                    (ref.scale * cols @ ref.c[start:start + block.n]).reshape(shape)
            save[f"bkg_{key}"] = (result.background(hw) @ result.refinement.background).reshape(shape) \
                if result.background is not None else np.zeros(shape)  # the fitted radial background alone
        for name, tab in tables.items():
            key = name.replace(" ", "_")
            save[f"{key}_r"], save[f"{key}_v"] = np.asarray(tab.r), np.asarray(tab.value)
            save[f"{key}_e"], save[f"{key}_lab"] = np.asarray(tab.error), np.array(tab.labels)
            save[f"{key}_sites"] = np.asarray(tab.sites)
        from rmc_discord.pairs.symmetry import coefficient_slots

        for block, start in zip(model.blocks, result.offsets):  # full Cartesian vectors of the vector channels
            if block.kind != "vector" or not block.report or block.groups is not None:
                continue
            index, value = coefficient_slots(block.fields, len(block.orbits), (3,))
            used = index >= 0
            cv = result.refinement.c[start:start + block.n]
            vec = np.einsum("ps,psa->pa", np.where(used, cv[np.maximum(index, 0)], 0.0), value)
            save[f"{block.name.replace(' ', '_')}_vec"] = vec[np.any(used, axis=1)]  # same pairs and order as the table
        if breathing:
            save.update(breathing_d=terms["distance"], breathing_v=beta, breathing_e=esd)
        np.savez_compressed(npz_path(r_max, size, likelihood, breathing, neighbours, smooth), **save)
        print(f"wrote {npz_path(r_max, size, likelihood, breathing, neighbours, smooth)}", flush=True)


SUBTRACT_BKG = True  # show data and models less the fitted radial background (the low-Q scattering is all background)
VMAX = 0.2  # top of the (h,k,0) colour scale, the same for every figure and every quadrant (arb. unit)


def plot(r_max, size=False, likelihood=LIKELIHOOD, breathing=0.0, neighbours=0.0, smooth=0.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(npz_path(r_max, size, likelihood, breathing, neighbours, smooth))
    a_len, b_len, _, _, beta, _ = setup().cell
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)
    hh, kk = f["h"], f["k"]
    H, K = np.meshgrid(hh, kk, indexing="ij")
    bkg = f["bkg_l0"] if SUBTRACT_BKG else 0.0  # the fitted radial background
    obs = np.where(f["bragg_l0"], np.nan, f["obs_l0"] - bkg)  # Bragg peaks and stacking-fault rods punched
    calc = f["calc_l0"] - bkg  # the model is shown complete
    norm = Normalize(0, VMAX, clip=True)

    figstyle.apply(7)
    fig = plt.figure(figsize=(7, 6.2))
    a = fig.add_axes([0.11, 0.1, 0.72, 0.83])
    below = H < 0  # calculated h < 0, observed h > 0: the 2-fold (h,k,l) -> (-h,k,-l) makes the halves equivalent at l = 0
    a.pcolormesh(hh, kk, np.where(below, calc, np.nan).T, norm=norm, cmap="viridis", shading="nearest")
    im = a.pcolormesh(hh, kk, np.where(below, np.nan, obs).T, norm=norm, cmap="viridis", shading="nearest")
    a.axvline(0, color="w", lw=0.8, ls="--")
    a.set(xlim=(hh[0], hh[-1]), ylim=(kk[0], kk[-1]), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,k,0]$ (r.l.u.)")
    a.set_aspect(a_len * np.sin(np.radians(beta)) / b_len)  # equal lengths in Q: b* / a* = a sin(beta) / b
    a.xaxis.set_minor_locator(AutoMinorLocator())
    a.yaxis.set_minor_locator(AutoMinorLocator())
    a.text(0.03, 0.985, r"$I_\mathrm{calc}$", transform=a.transAxes, ha="left", va="top", fontsize="medium", bbox=box)
    a.text(0.97, 0.985, r"$I_\mathrm{obs}$", transform=a.transAxes, ha="right", va="top", fontsize="medium", bbox=box)
    a.text(-0.13, 1.01, "(a)", transform=a.transAxes, ha="left", va="bottom", fontsize="large")
    cb = fig.colorbar(im, ax=a, shrink=0.8, label="Intensity, $I$ (arb. unit)")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())
    out = OUT / npz_path(r_max, size, likelihood, breathing, neighbours, smooth).name.replace("_fit_", "_figure_").replace(".npz", ".png")
    figstyle.save(fig, out)
    print(f"wrote {out}; held-out chi2/N {float(f['chi2_test']):.3f}")


QUADRANTS = (  # (label, channel) of the MODEL refinement's terms; the observed data fill the upper right
    (r"$I_\mathrm{occ}$", "occupancy"),  # upper left
    (r"$I_\mathrm{disp}$", "neighbour_size_effect"),  # lower left
    (r"$I_\mathrm{calc}$", None),  # lower right: the whole model
)


def quadrant_images(f):
    """Background-subtracted obs and the three terms of one refinement on (h,k,0), as one image."""
    hh, kk = f["h"], f["k"]
    H, K = np.meshgrid(hh, kk, indexing="ij")
    bkg = f["bkg_l0"] if SUBTRACT_BKG else 0.0
    total = f["calc_l0"] - bkg
    parts = [f[f"part_l0_{ch}"] for _, ch in QUADRANTS if ch]
    assert np.allclose(sum(parts), total, atol=1e-6 * np.abs(total).max()), "the channel terms must add to the model"
    image = np.where((H >= 0) & (K >= 0), np.where(f["bragg_l0"], np.nan, f["obs_l0"] - bkg), np.nan)
    for q, (_, ch) in zip([(H < 0) & (K >= 0), (H < 0) & (K < 0), (H >= 0) & (K < 0)], QUADRANTS):
        image = np.where(q, f[f"part_l0_{ch}"] if ch else total, image)
    return hh, kk, image


def plot_quadrants(likelihood="gaussian"):
    """(h,k,0) in four quadrants: observed upper right, the three models in the others.

    At l = 0 the 2-fold along b, (h,k,0) -> (-h,k,0), and the mirror, (h,k,0) -> (h,-k,0), make the quadrants
    equivalent, so each model is compared with the observed quadrant by reflection.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(npz_path(*MODEL[:1], False, likelihood, 0, MODEL[1], SMOOTH))
    a_len, b_len, _, _, beta, _ = setup().cell
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)
    hh, kk, image = quadrant_images(f)
    norm = Normalize(0, VMAX, clip=True)

    figstyle.apply(7)
    fig = plt.figure(figsize=(7, 6.2))
    a = fig.add_axes([0.11, 0.1, 0.72, 0.83])
    im = a.pcolormesh(hh, kk, image.T, norm=norm, cmap="viridis", shading="nearest")
    a.axvline(0, color="w", lw=0.8, ls="--")
    a.axhline(0, color="w", lw=0.8, ls="--")
    a.set(xlim=(hh[0], hh[-1]), ylim=(kk[0], kk[-1]), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,k,0]$ (r.l.u.)")
    a.set_aspect(a_len * np.sin(np.radians(beta)) / b_len)  # equal lengths in Q: b* / a* = a sin(beta) / b
    a.xaxis.set_minor_locator(AutoMinorLocator())
    a.yaxis.set_minor_locator(AutoMinorLocator())
    labels = [label for label, _ in QUADRANTS]
    for (x, y, ha, va), text in zip([(0.03, 0.985, "left", "top"), (0.03, 0.015, "left", "bottom"),
                                     (0.97, 0.015, "right", "bottom"), (0.97, 0.985, "right", "top")],
                                    labels + [r"$I_\mathrm{obs}$"]):
        a.text(x, y, text, transform=a.transAxes, ha=ha, va=va, fontsize="medium", bbox=box)
    a.text(-0.13, 1.01, "(a)", transform=a.transAxes, ha="left", va="bottom", fontsize="large")
    cb = fig.colorbar(im, ax=a, shrink=0.8, label="Intensity, $I$ (arb. unit)")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())
    out = OUT / f"cucrp2s6_figure_quadrants_{likelihood[0]}{TAG}.png"
    figstyle.save(fig, out)
    print(f"held-out chi2/N {float(f['chi2_test']):.3f}  ({int(f['n_coefficients'])} coefficients)")
    print(f"wrote {out}")


MODEL = (24.0, 12.0)  # the paper model: Cu occupancy to 24 A, S displacement to 12 A
MAP_LIM = 13.0  # A, half-width of the in-plane polarization map
CAGE = 4.0  # A, Cu-S pairs drawn around the occupied Cu
SE_MAX = 12.0  # A, size-effect panel range
ARROW = 10.0  # displacement arrows drawn this many times their length


def polarization(f, structure):
    """Polarization correlations <sigma(0) sigma(R)> between octahedra from the Cu1 up/down occupancy table.

    sigma = n_up - n_down along the layer normal; with the up/down pair exclusive (<dn_up X> = -<dn_down X>),
    <sigma sigma> = 4 rho_i rho_j C_ij for any pair of sites with roles rho = +1 (upper) or -1 (lower). Returns
    the centre-to-centre vectors R (Cartesian), the layer offset of each, the values and their errors, averaged
    over the pairs that share R.
    """
    A = structure.A
    n = np.cross(A[:, 0], A[:, 1])
    n /= np.linalg.norm(n)
    spacing = abs(A[:, 2] @ n) / 2  # two layers per cell
    r, C, E, sites = f["occupancy_r"], f["occupancy_v"], f["occupancy_e"], f["occupancy_sites"]
    d = np.linalg.norm(r, axis=1)
    partner = np.abs(np.abs(C) - 0.25) < 1e-9
    partner &= (d > 0.1) & (d < CLUSTER)
    rho = {}
    for (i, _), rr in zip(sites[partner], r[partner]):
        rho[i] = 1 if rr @ n < 0 else -1  # the partner lies below an upper site
    half = np.median(np.abs(r[partner] @ n)) / 2  # site height above the octahedron centre
    ri = np.array([rho[i] for i in sites[:, 0]])
    rj = np.array([rho[j] for j in sites[:, 1]])
    R = r + (ri - rj)[:, None] * half * n
    key, inv = np.unique(np.round(R, 2), axis=0, return_inverse=True)
    inv = inv.ravel()
    count = np.bincount(inv)
    value = np.bincount(inv, weights=4 * ri * rj * C) / count
    error = np.bincount(inv, weights=4 * E) / count
    layer = np.rint(key @ n / spacing).astype(int)
    return key, layer, value, error, n, half


def half_height(f, n):
    """Height (A) of a Cu1 site above the centre of its octahedron: half the up/down separation."""
    r, C = f["occupancy_r"], f["occupancy_v"]
    pair = (np.abs(C + 0.25) < 1e-9) & (np.linalg.norm(r, axis=1) > 0.1)
    return np.median(np.abs(r[pair] @ n)) / 2


def plot_correlations(likelihood="gaussian"):
    """(a) the (h,k,0) quadrants, (b) in-plane polarization map, (c) S displacements; in-plane axes in l.u."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator

    structure = setup()
    a_len, b_len, _, _, beta, _ = structure.cell
    A = structure.A
    ea, eb = A[:, 0] / a_len, A[:, 1] / b_len  # in-plane axes (a and b are orthogonal)
    lu = lambda p: (p @ ea / a_len, p @ eb / b_len)  # in-plane coordinates in lattice units
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)
    f = np.load(npz_path(*MODEL[:1], False, likelihood, 0, MODEL[1], SMOOTH))

    figstyle.apply(16)
    fig = plt.figure(figsize=(16, 5.4))

    # (a) quadrants: observed upper right, the three models in the others
    a = fig.add_axes([0.035, 0.11, 0.25, 0.82])
    hh, kk, image = quadrant_images(f)
    norm = Normalize(0, VMAX, clip=True)
    im = a.pcolormesh(hh, kk, image.T, norm=norm, cmap="viridis", shading="nearest", rasterized=True)
    a.axvline(0, color="w", lw=0.8, ls="--")
    a.axhline(0, color="w", lw=0.8, ls="--")
    a.set(xlim=(hh[0], hh[-1]), ylim=(kk[0], kk[-1]), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,k,0]$ (r.l.u.)")
    a.set_aspect(a_len * np.sin(np.radians(beta)) / b_len)
    a.xaxis.set_minor_locator(AutoMinorLocator())
    a.yaxis.set_minor_locator(AutoMinorLocator())
    for (x, y, ha, va), text in zip([(0.03, 0.985, "left", "top"), (0.03, 0.015, "left", "bottom"),
                                     (0.97, 0.015, "right", "bottom"), (0.97, 0.985, "right", "top")],
                                    [label for label, _ in QUADRANTS] + [r"$I_\mathrm{obs}$"]):
        a.text(x, y, text, transform=a.transAxes, ha=ha, va=va, fontsize="medium", bbox=box)
    a.text(-0.16, 1.01, "(a)", transform=a.transAxes, ha="left", va="bottom", fontsize="large")
    cb = fig.colorbar(im, ax=a, shrink=0.8, label="Intensity, $I$ (arb. unit)")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # (b) polarization correlations between octahedra of one layer
    b = fig.add_axes([0.39, 0.11, 0.25, 0.82])
    R, layer, P, Pe, n, _ = polarization(f, structure)
    x, y = lu(R)
    xl, yl = MAP_LIM / a_len, MAP_LIM / b_len
    sel = (layer == 0) & (np.abs(x) <= xl + 0.02) & (np.abs(y) <= yl + 0.02)
    self_ = sel & (np.linalg.norm(R, axis=1) < 0.1)
    sel &= ~self_
    lim = np.max(np.abs(P[sel]))
    sc = b.scatter(x[sel], y[sel], c=P[sel], cmap="bwr", norm=Normalize(-lim, lim), s=150, edgecolors="k", lw=0.6,
                   zorder=2)
    b.scatter([0], [0], marker="*", s=260, color="k", zorder=3)
    b.set(xlim=(-xl, xl), ylim=(-yl, yl), xlabel=r"$\Delta x$ (l.u.)", ylabel=r"$\Delta y$ (l.u.)")
    b.set_aspect(b_len / a_len)
    b.xaxis.set_minor_locator(AutoMinorLocator())
    b.yaxis.set_minor_locator(AutoMinorLocator())
    up = np.flatnonzero(layer == 1)
    above = up[np.argmin(np.linalg.norm(R[up], axis=1))]  # the nearest octahedron of the next layer
    b.text(-0.16, 1.01, "(b)", transform=b.transAxes, ha="left", va="bottom", fontsize="large")
    cb = fig.colorbar(sc, ax=b, shrink=0.8, label=r"$\langle\sigma(\boldsymbol{0})\,\sigma(\boldsymbol{R})\rangle$")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # (c) S displacements <dn_Cu u_S> around an occupied (upper) Cu, viewed down the layer normal
    c = fig.add_axes([0.775, 0.11, 0.16, 0.82])
    key = "neighbour_size_effect"
    r, vec, lab, sites = f[f"{key}_r"], f[f"{key}_vec"], f[f"{key}_lab"].astype(str), f[f"{key}_sites"]
    cu_first = np.char.startswith(lab, "Cu")
    rs = np.linalg.norm(r, axis=1)
    occ_r, occ_c, occ_s = f["occupancy_r"], f["occupancy_v"], f["occupancy_sites"]
    pair = (np.abs(occ_c + 0.25) < 1e-9) & (np.linalg.norm(occ_r, axis=1) > 0.1)
    upper = next(i for (i, _), rr in zip(occ_s[pair], occ_r[pair]) if rr @ n < 0)
    down = occ_r[pair & (occ_s[:, 0] == upper)][0]
    # the S6 octahedron of the Cu: three S of the face it sits in (~2.14 A) and three of the far face (~3.65 A),
    # not the S across the van der Waals gap (3.41 A) nor those of the neighbouring octahedra (3.79 A)
    mine = cu_first & (sites[:, 0] == upper)
    near_face = mine & (rs < 2.5)
    far_face = mine & (np.abs(r @ n + 2 * half_height(f, n)) < 1.0) & (rs > 3.5) & (rs < CAGE)
    m = near_face | far_face
    CU, S = "#C88033", "#FFFF30"  # Jmol colours
    markers = {"S1": "o", "S2": "s", "S3": "^"}
    for face, ls in ((near_face, "-"), (far_face, "--")):
        tri = np.array([lu(p) for p in r[face]])
        order = np.argsort(np.arctan2(tri[:, 1], tri[:, 0]))
        c.add_patch(plt.Polygon(tri[order], closed=True, fill=False, color="0.5", lw=0.8, ls=ls, zorder=1))
    for (p, v, l, nr) in zip(r[m], vec[m], np.char.split(lab[m], "-"), near_face[m]):
        s_lab = l[1]
        c.scatter(*lu(p), s=170 if nr else 120, marker=markers[s_lab], color=S if nr else "w",
                  edgecolors="k", lw=1.0, zorder=2)
        c.annotate("", xy=lu(p + ARROW * v), xytext=lu(p),
                   arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, mutation_scale=10), zorder=3)
    c.scatter([0], [0], s=140, color=CU, edgecolors="k", zorder=4)
    c.scatter(*lu(down), s=60, facecolors="none", edgecolors=CU, ls="--", zorder=4)
    c.set(xlim=(-0.5, 0.5), ylim=(-0.28, 0.28), xlabel=r"$\Delta x$ (l.u.)",
          ylabel=r"$\Delta y$ (l.u.)")
    c.set_aspect(b_len / a_len)
    c.xaxis.set_minor_locator(AutoMinorLocator())
    c.yaxis.set_minor_locator(AutoMinorLocator())
    handles = [Line2D([], [], marker=markers[k], ls="", mfc=S, mec="k", label=k) for k in markers]
    handles += [Line2D([], [], marker="o", ls="-", color="0.5", mfc=S, mec="k", label="Cu face"),
                Line2D([], [], marker="o", ls="--", color="0.5", mfc="w", mec="k", label="far face"),
                Line2D([], [], marker="o", ls="", mfc=CU, mec="k", label="Cu")]
    c.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))
    c.text(1.04, 0.98, rf"arrows $\times{ARROW:g}$", transform=c.transAxes, ha="left", va="top", fontsize="medium")
    c.text(-0.2, 1.01, "(c)", transform=c.transAxes, ha="left", va="bottom", fontsize="large")

    out = OUT / f"cucrp2s6_paper_{MODEL[0]:g}A_nb{NB_TAG}{MODEL[1]:g}_{likelihood[0]}{TAG}.png"
    figstyle.save(fig, out)
    nn = (layer == 0) & (np.linalg.norm(R, axis=1) > 0.1)
    order = np.argsort(np.linalg.norm(R[nn], axis=1))[:8]
    for k in order:
        print(f"  layer 0  |R| {np.linalg.norm(R[nn][k]):6.3f} A  <ss> {P[nn][k]:+.3f} +- {Pe[nn][k]:.3f}")
    print(f"  layer 1 nearest |R| {np.linalg.norm(R[above]):.3f} A  <ss> {P[above]:+.3f} +- {Pe[above]:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot", "quadrants", "paper"])
    p.add_argument("--r", default="6,9,12")
    p.add_argument("--size", action="store_true")
    p.add_argument("--likelihood", default=LIKELIHOOD, choices=["gaussian", "poisson"])
    p.add_argument("--neighbours", type=float, default=0.0, help="Cu-S range (A) of the S size effect (NEIGHBOURS)")
    p.add_argument("--smooth", type=float, default=SMOOTH, help="smoothness weight under the Bragg holes (Gaussian)")
    p.add_argument("--breathing", type=float, default=0.0, help="Cu-P range (A) of the PS3 breathing channel")
    p.add_argument("--tukey", type=float, default=OUTLIER, help="Tukey fence inside the punch (0: the whole sphere)")
    p.add_argument("--bragg", type=float, default=BRAGG_RADIUS, help="Bragg punch radius (1/A), Tukey fences inside")
    a = p.parse_args()
    if a.bragg != BRAGG_RADIUS or a.tukey != OUTLIER:
        BRAGG_RADIUS, OUTLIER = a.bragg, (a.tukey or None)
        TAG = f"_tk{OUTLIER or 0:g}_b{BRAGG_RADIUS:g}_q{Q_RANGE[0]:g}"
    r_values = [float(x) for x in a.r.split(",")]
    if a.stage == "fit":
        fit(r_values, a.size, a.likelihood, a.breathing, a.neighbours, a.smooth)
    elif a.stage == "paper":
        plot_correlations(a.likelihood)
    elif a.stage == "quadrants":
        plot_quadrants(a.likelihood)
    else:
        plot(r_values[0], a.size, a.likelihood, a.breathing, a.neighbours, a.smooth)
