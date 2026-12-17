"""Plot the bixbyite network test (bixbyite_network.py): observed, free and fcc-tied models on (h,k,0) with residuals.

    PYTHONPATH=src:examples python examples/bixbyite_network_plot.py [--r 18]
"""

import argparse

import numpy as np

import figstyle
from bixbyite_figure import LIM, OUT, Q_RANGE, npz_path, setup


def main(r_max):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    f = np.load(OUT / f"bixbyite_network_{r_max:g}A.npz")
    paper = np.load(npz_path(r_max))  # the Bragg mask of the same fit
    _, structure, _ = setup()
    hh, kk = f["h"], f["k"]
    H, K = np.meshgrid(hh, kk, indexing="ij")
    Q = np.linalg.norm(structure.Q(np.stack([H.ravel(), K.ravel(), 0 * H.ravel()], 1)), axis=1).reshape(H.shape)
    bad = paper["bragg"] | (Q < Q_RANGE[0]) | (Q > Q_RANGE[1])
    obs = np.where(bad, np.nan, 1e5 * f["obs_diff"])
    models = [("real-free", "Ia$\\bar{3}$ orbits, real positions"), ("real-fcc", "fcc-tied, real positions"),
              ("ideal-fcc", "fcc-tied, ideal positions")]
    calc = {m: 1e5 * f[f"calc_{m}"] for m, _ in models}
    inside = (np.abs(H) <= LIM) & (np.abs(K) <= LIM)
    norm = Normalize(0, np.nanpercentile(calc["real-free"][inside], 99.5), clip=True)
    res = {m: np.where(bad, np.nan, obs - calc[m]) for m, _ in models}
    rmax = np.nanpercentile(np.abs(res["real-fcc"][inside]), 99)
    rnorm = TwoSlopeNorm(0, -rmax, rmax)

    figstyle.apply(16)
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.6), constrained_layout=True)
    kw = dict(shading="nearest")
    im = ax[0, 0].pcolormesh(hh, kk, obs.T, norm=norm, cmap="viridis", **kw)
    ax[0, 0].set_title(r"$\Delta I_\mathrm{obs}$")
    ax[1, 0].axis("off")
    for j, (m, title) in enumerate(models, 1):
        ax[0, j].pcolormesh(hh, kk, calc[m].T, norm=norm, cmap="viridis", **kw)
        ax[0, j].set_title(f"{title}\n$\\chi^2_\\mathrm{{held}}/N = {float(f[f'chi2_test_{m}']):.3f}$, "
                           f"{int(f[f'n_free_{m}'])} free")
        ri = ax[1, j].pcolormesh(hh, kk, res[m].T, norm=rnorm, cmap=figstyle.CORR_CMAP, **kw)
        ax[1, j].set_title(r"$\Delta I_\mathrm{obs} - \Delta I_\mathrm{calc}$")
    for a in ax.flat:
        if a.axison:
            a.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), aspect=1, xlabel="$[h,0,0]$ (r.l.u.)", ylabel="$[0,k,0]$ (r.l.u.)")
    fig.colorbar(im, ax=ax[0, :], shrink=0.8, label=r"$\Delta I$ (arb. unit)")
    fig.colorbar(ri, ax=ax[1, 1:], shrink=0.8, label="residual (arb. unit)")
    out = OUT / f"bixbyite_network_{r_max:g}A.png"
    figstyle.save(fig, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--r", type=float, default=18.0)
    main(p.parse_args().r)
