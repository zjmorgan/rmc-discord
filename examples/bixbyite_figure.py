"""Bixbyite (Fe,Mn)2O3 paper figure: magnetic pair correlations from 6 K - 300 K (CORELLI).

Two stages, so the plot can be tuned without refitting:

    python bixbyite_figure.py fit  [--r 6,10,14,18]   # refine, write results/bixbyite_fit_<r>A<tag>.npz
    python bixbyite_figure.py plot [--r 14]           # read the npz, write the figure

Isotropic spin correlations C = <S_i . S_j> on the mixed Fe/Mn 8b and 24d
sites (occupancy-weighted moments) are refined against the m-3 symmetrized
difference volume 6 K - 300 K. The paramagnetic self term cancels in the
difference, so self orbits are left out (correlations on the scale of the
data) and a radial background absorbs the smooth remainder. Bragg peaks are
punched with Tukey's fences taken from I(300 K); the punch covers every
body-centred position, so the glide-forbidden multiple-scattering peaks
(h, k odd in (h,k,0), ~50x weaker than the allowed ones) are removed too.
The pair range r_max is chosen by held-out chi^2.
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

ROOT = Path.home() / "git/discordant-parsimony/local_data/bixbyite"
OUT = Path("results")
BRAGG_RADIUS = 0.2  # 1/A (a* = 0.67 1/A)
Q_RANGE = (0.3, 7.0)  # 1/A
HELD_OUT = 0.5
OUTLIER = 1.5  # Tukey's fences within each Bragg sphere, from I(300 K)
R_MAX = 22.0  # held-out chi2/N 5.77, 2.85, 2.27, 2.07, 2.035, 2.035 at 6, 10, 14, 18, 22, 26 A
NAMES = {"Fe1": "8b", "Fe2": "24d"}
MOMENTS = {"Fe3+": 5.92, "Mn3+": 4.90}
TAG = f"_tk{OUTLIER:g}_b{BRAGG_RADIUS:g}_q{Q_RANGE[0]:g}"
npz_path = lambda r: OUT / f"bixbyite_fit_{r:g}A{TAG}.npz"


def load(T):
    return vol.load(next(ROOT.glob(f"bixbyite_{T}_*")))


def setup():
    crystal = Crystal.from_cif(str(ROOT / "bixbyite.cif"))
    structure = Structure.from_crystal(crystal)
    occ = {s.label: s.occupancy for s in crystal.asymmetric}
    ions = {"Fe1": [(occ["Fe1"], "Fe3+"), (occ["Mn1"], "Mn3+")], "Fe2": [(occ["Fe2"], "Fe3+"), (occ["Mn2"], "Mn3+")]}
    return crystal, structure, ions


def punched(volume, structure, reference):
    """The fit's Bragg mask on the volume grid (same Q range and Tukey fences as from_volume)."""

    from rmc_discord.pairs.selection import bragg_mask

    valid = np.isfinite(volume.signal) & np.isfinite(volume.variance) & (volume.variance > 0)
    index = np.argwhere(valid)
    h = volume.hkl(index)
    Q = np.linalg.norm(structure.Q(h), axis=1)
    keep = (Q >= Q_RANGE[0]) & (Q <= Q_RANGE[1])
    near = np.zeros(len(h), bool)
    near[keep] = bragg_mask(h[keep], structure, BRAGG_RADIUS, values=reference.signal[valid][keep], outlier=OUTLIER)
    out = np.zeros(volume.signal.shape, bool)
    out[tuple(index[near].T)] = True
    return out


def fit(r_values):
    _, structure, ions = setup()
    v6, v300 = load("006K"), load("300K")
    diff = v6 - v300
    t0 = time.time()
    obs = from_volume(diff, structure, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, bragg_reference=v300,
                      q_range=Q_RANGE, merge="first", held_out=HELD_OUT, seed=0)  # symmetrized data
    print(f"{obs.info['bragg']} Bragg bins punched", flush=True)
    print(f"{obs.info['bins']} measured bins -> {len(obs)} merged ({obs.held.sum()} held out); "
          f"{time.time() - t0:.0f} s", flush=True)

    # the (h,k,0) plane
    c = v6.centers
    ip = np.argmin(np.abs(c[2]))
    H, K = np.meshgrid(c[0], c[1], indexing="ij")
    w = np.stack([H.ravel(), K.ravel(), np.full(H.size, c[2][ip])], 1)
    h = w @ v6.W.T
    plane = dict(h=c[0], k=c[1], obs6=v6.signal[:, :, ip], obs300=v300.signal[:, :, ip],
                 bragg=punched(diff, structure, v300)[:, :, ip])

    OUT.mkdir(exist_ok=True)
    for r_max in r_values:
        t = time.time()
        spec = ModelSpec(active=[], r_max=r_max, magnetic="isotropic", magnetic_sites=["Fe1", "Fe2"], ions=ions,
                         moments=MOMENTS, difference=True)
        model = PairModel(structure, spec)
        result = model.fit(obs, background="radial", spacing=0.9, ridge=1e-6)
        print(f"\nr_max {r_max:g} A: {model.n_coefficients} orbits ({model.n_free} free), train chi2/N "
              f"{result.chi2_train:.3f}, held-out chi2/N {result.chi2_test:.3f} ({time.time() - t:.0f} s)", flush=True)
        calc = model.predict(result, h, widths=v6.widths, projection=v6.W).reshape(H.shape)
        table = model.tables(result, NAMES)["spin"]
        sh = table.shells()
        order = np.argsort(sh["distance"])
        for k in order[:12]:
            print(f"  {sh['label'][k]:12s} {sh['distance'][k]:7.3f} A  C {sh['value'][k]:10.4g} +- {sh['error'][k]:.2g}")
        np.savez_compressed(
            npz_path(r_max), **plane, calc_diff=calc, r_max=r_max, chi2_train=result.chi2_train,
            chi2_test=result.chi2_test, n_orbits=model.n_coefficients,
            shell_distance=sh["distance"], shell_value=sh["value"], shell_error=sh["error"],
            shell_label=np.array(sh["label"]),
            pair_r=np.asarray(table.r), pair_c=np.asarray(table.value), pair_e=np.asarray(table.error), pair_lab=np.array(table.labels),
        )
        print(f"wrote {npz_path(r_max)}", flush=True)


LIM = 8.0  # r.l.u., half-width of the (h,k,0) panel
DIFF_CLIP = 99.5  # percentile of the model difference at the top of the colour scale
SLAB_LIM = 2.0  # l.u., half-width of the real-space slabs
SLAB_HALF = 0.05  # l.u., slab half-thickness (0.47 A)
SIGMA = 0.4  # A, Gaussian smearing of the magnetic 3D-delta-PDF
LINTHRESH = 0.1  # symlog threshold of the 3D-delta-PDF colour scale
MU_SITES = {"8b": (("Fe1", "Fe3+"), ("Mn1", "Mn3+")), "24d": (("Fe2", "Fe3+"), ("Mn2", "Mn3+"))}


def moment(site):
    """Occupancy-weighted moment (muB) of a mixed site."""

    crystal = Crystal.from_cif(str(ROOT / "bixbyite.cif"))
    occ = {s.label: s.occupancy for s in crystal.asymmetric}
    return sum(occ[label] * MOMENTS[ion] for label, ion in site)


def plot(r_max):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import AutoMinorLocator

    f = np.load(npz_path(r_max))
    _, structure, _ = setup()
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)
    hh, kk = f["h"], f["k"]
    calc, obs = 1e5 * f["calc_diff"], 1e5 * (f["obs6"] - f["obs300"])  # no offset text on the colour bar
    H, K = np.meshgrid(hh, kk, indexing="ij")
    Q = np.linalg.norm(structure.Q(np.stack([H.ravel(), K.ravel(), 0 * H.ravel()], 1)), axis=1).reshape(H.shape)
    obs = np.where(f["bragg"] | (Q < Q_RANGE[0]) | (Q > Q_RANGE[1]), np.nan, obs)
    inside = (np.abs(H) <= LIM) & (np.abs(K) <= LIM)
    norm = Normalize(0, np.nanpercentile(calc[inside], DIFF_CLIP), clip=True)

    figstyle.apply(18)
    fig = plt.figure(figsize=(18, 6.2))
    a = fig.add_axes([0.03, 0.1, 0.25, 0.8])
    axs = [fig.add_axes([0.39, 0.1, 0.25, 0.8]), fig.add_axes([0.685, 0.1, 0.25, 0.8])]
    below = K < -H  # calculated lower left, observed upper right
    a.pcolormesh(hh, kk, np.where(below, calc, np.nan).T, norm=norm, cmap="viridis", shading="nearest")
    im = a.pcolormesh(hh, kk, np.where(below, np.nan, obs).T, norm=norm, cmap="viridis", shading="nearest")
    a.plot([-LIM, LIM], [LIM, -LIM], color="w", lw=0.8, ls="--")
    a.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,k,0]$ (r.l.u.)")
    a.set_aspect(1)
    a.xaxis.set_minor_locator(AutoMinorLocator())
    a.yaxis.set_minor_locator(AutoMinorLocator())
    a.text(-0.97 * LIM, -0.97 * LIM, r"$\Delta I_\mathrm{calc}$", ha="left", va="bottom", fontsize="medium", bbox=box)
    a.text(0.97 * LIM, 0.97 * LIM, r"$\Delta I_\mathrm{obs}$", ha="right", va="top", fontsize="medium", bbox=box)
    cb = fig.colorbar(im, ax=a, shrink=0.8, label=r"$\Delta I = I_{6\,\mathrm{K}} - I_{300\,\mathrm{K}}$ (arb. unit)")
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # real-space slabs: lower left the pair terms (mu_i mu_j C summed over the pairs at one projected vector),
    # upper right the magnetic 3D-delta-PDF they make, Gaussian-smeared by SIGMA (the magnetic form factor
    # and the Q cut-off limit the resolution). Same scale for both slabs.
    r, C, lab = f["pair_r"], f["pair_c"], f["pair_lab"]
    mu = {"8b": moment(MU_SITES["8b"]), "24d": moment(MU_SITES["24d"])}
    w = C * np.array([mu[s.split("-")[0]] * mu[s.split("-")[1]] for s in lab])
    a_len = structure.cell[0]
    x = np.linspace(-SLAB_LIM, SLAB_LIM, 401)
    X, Y = np.meshgrid(x, x)  # (row y, column x)
    n111 = np.ones(3) / np.sqrt(3)
    slabs = [
        (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]),
         r"$[\Delta x,0,0]$ (l.u.)", r"$[0,\Delta y,0]$ (l.u.)", rf"$|\Delta z| \leq {SLAB_HALF:g}$ l.u."),
        (np.array([1.0, -1, 0]) / np.sqrt(2), np.array([1.0, 1, -2]) / np.sqrt(6), n111,
         r"$[1\bar{1}0]$ (l.u.)", r"$[11\bar{2}]$ (l.u.)", rf"$(111)$: $|\boldsymbol{{r}}\cdot\hat{{n}}| \leq {SLAB_HALF:g}$ l.u."),
    ]
    maps, dots = [], []
    for e1, e2, nrm, *_ in slabs:
        rl = r / a_len
        sel = np.abs(rl @ nrm) <= SLAB_HALF
        u, v = rl[sel] @ e1, rl[sel] @ e2
        key, inv = np.unique(np.round(np.stack([u, v], 1), 4), axis=0, return_inverse=True)
        ws = np.bincount(inv.ravel(), weights=w[sel], minlength=len(key))
        s2 = (SIGMA / a_len) ** 2
        near = (np.abs(key) <= SLAB_LIM + 4 * SIGMA / a_len).all(1)
        pdf = np.zeros_like(X)
        for (ku, kv), wk in zip(key[near], ws[near]):
            pdf += wk * np.exp(-((X - ku) ** 2 + (Y - kv) ** 2) / (2 * s2))
        maps.append(pdf)
        dots.append((key, ws))
    s_map = max(np.abs(m).max() for m in maps)
    s_dot = max(np.abs(ws).max() for _, ws in dots)
    from matplotlib.colors import SymLogNorm

    cnorm = SymLogNorm(LINTHRESH, linscale=0.9, vmin=-1, vmax=1, base=10)
    hide = Y < -X
    for ax_, pdf, (key, ws), (_, _, _, xl, yl, title) in zip(axs, maps, dots, slabs):
        im2 = ax_.imshow(np.where(hide, np.nan, pdf / s_map), origin="lower", extent=[x[0], x[-1], x[0], x[-1]],
                         cmap="bwr", norm=cnorm)
        left = (key[:, 1] <= -key[:, 0] + 1e-6) & (np.abs(key) <= SLAB_LIM).all(1)
        wl = ws[left] / s_dot
        order = np.argsort(np.abs(wl))
        size = 40 * np.abs(2 * cnorm(np.clip(wl[order], -1, 1)) - 1)
        ax_.scatter(key[left, 0][order], key[left, 1][order], s=size, c=wl[order], cmap="bwr", norm=cnorm,
                    edgecolors="none")
        ax_.scatter([0], [0], s=40, marker="x", color="k", lw=1)
        ax_.axline((-SLAB_LIM, SLAB_LIM), (SLAB_LIM, -SLAB_LIM), color="0.5", lw=0.8, ls="--")
        ax_.set(xlim=(-SLAB_LIM, SLAB_LIM), ylim=(-SLAB_LIM, SLAB_LIM), xlabel=xl, ylabel=yl, title=title)
        ax_.set_aspect(1)
        ax_.text(-0.96 * SLAB_LIM, -0.96 * SLAB_LIM, r"$\mu_i\mu_jC_p$", ha="left", va="bottom", fontsize="medium", bbox=box)
        ax_.text(0.96 * SLAB_LIM, 0.96 * SLAB_LIM, r"$\Delta P(\boldsymbol{r})$", ha="right", va="top", fontsize="medium",
                 bbox=box)
    cb2 = fig.colorbar(im2, cax=fig.add_axes([0.945, 0.18, 0.01, 0.64]), label=r"magnetic 3D-$\Delta$PDF (arb. unit)")
    t = LINTHRESH
    cb2.set_ticks([-1, -t, 0, t, 1], labels=["$-1$", f"$-{t:g}$", "0", f"${t:g}$", "1"])
    minor = np.concatenate([np.arange(2, 10) * t, np.arange(1, 10) * t / 10, [0]])
    cb2.ax.yaxis.set_ticks(np.concatenate([-minor, minor]), minor=True)
    for x_ in (a, *axs):
        x_.xaxis.set_minor_locator(AutoMinorLocator())
        x_.yaxis.set_minor_locator(AutoMinorLocator())
        x_.tick_params(which="both", direction="out")
    for x_, lab_ in zip((a, *axs), "abc"):
        pos = x_.get_position()
        fig.text(pos.x0 - 0.035, pos.y1 + 0.01, f"({lab_})", ha="left", va="bottom", fontsize="large")
    path = OUT / f"bixbyite_figure_{r_max:g}A{TAG}.png"
    figstyle.save(fig, path)
    print(f"wrote {path}; held-out chi2 {float(f['chi2_test']):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot"], nargs="?", default="plot")
    p.add_argument("--r", default=f"{R_MAX:g}", help="comma-separated r_max (A)")
    a = p.parse_args()
    if a.stage == "fit":
        fit([float(v) for v in a.r.split(",")])
    else:
        plot(float(a.r.split(",")[0]))
