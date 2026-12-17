"""
Layer stacking correlations from the diffuse rods of a measured volume.

Extracts the rod profiles (integrated over the in-plane cross-section,
annulus background), scans the largest layer separation Delta_max by
held-out chi^2, and reports the refined layer-pair coefficients
a_Delta(D) = P_Delta(D) - P_inf(D) with the registry probability
P_Delta(0). See :mod:`rmc_discord.pairs.stacking`.

One axis of the volume must be l and the other two in-plane (e.g.
hexagonal (h,h,l) reduced with projections [1,1,0], [0,0,1], [-1,1,0]).

Usage (examples):

    # RuCl3 / CrCl3 in R-3 hexagonal axes (three layers per c)
    python stacking_rods.py RuCl3.cif volume.nxs --norm norm.nxs --layers 3 --qmax 6

    # C2/m cell (one layer per c)
    python stacking_rods.py RuCl3_C2m.cif volume.nxs --layers 1

Options: --z0 (layer height), --radius and --ring (1/A), --bragg (L
half-width masked at the positions of long-range stacking peaks),
--long-range free (when long-range stacking order puts Bragg peaks on the
diffuse rods: mask them with --bragg; the scale then comes from the
rods' sum rule, Bragg peaks included, or from --scale),
--deltas 2,4,...  (Delta_max values; keep below n_layers / (2 dL)).
"""

import argparse
from pathlib import Path

import numpy as np

from rmc_discord.crystal.structure import Crystal
from rmc_discord.data import volume as vol
from rmc_discord.pairs import Structure
from rmc_discord.pairs.stacking import (bragg_l_mask, extract_rods, layer, scan_stacking, stacking_design,
                                        sum_rule_scale)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("cif")
    p.add_argument("volume")
    p.add_argument("--norm", help="normalization volume (signal = data / norm)")
    p.add_argument("--layers", type=int, default=3, help="layers per cell along c")
    p.add_argument("--z0", type=float, default=0.0)
    p.add_argument("--radiation", default="neutron", choices=["neutron", "xray"])
    p.add_argument("--radius", type=float, default=0.06, help="rod core radius (1/A)")
    p.add_argument("--ring", type=float, nargs=2, default=(0.1, 0.2), help="background annulus (1/A)")
    p.add_argument("--qmax", type=float, default=None)
    p.add_argument("--bragg", type=float, default=0.0, help="L half-width masked at long-range stacking peaks")
    p.add_argument("--long-range", default="uniform", choices=["uniform", "free"])
    p.add_argument("--scale", type=float, default=None)
    p.add_argument("--deltas", default=None, help="comma-separated Delta_max values")
    p.add_argument("--all-rods", action="store_true", help="keep symmetry-equivalent rods (unsymmetrized data)")
    p.add_argument("--out", default="stacking")
    args = p.parse_args()

    structure = Structure.from_crystal(Crystal.from_cif(args.cif))
    v = vol.load(args.volume)
    if args.norm:
        v = v / vol.load(args.norm)
    lay = layer(structure, n_layers=args.layers, z0=args.z0, radiation=args.radiation)
    print(f"layer: {len(lay.sites)} atoms at z0 = {args.z0}; {len(lay.offsets)} lateral offsets")

    rods = extract_rods(v, lay, radius=args.radius, background=tuple(args.ring), q_max=args.qmax,
                        unique=not args.all_rods)
    dL = float(np.median(rods.widths))
    nyquist = int(args.layers / (2 * dL))
    print(f"{len(rods.hk)} diffuse rods, {len(rods)} rows; L bins {dL:.4g} -> Delta < {nyquist}")
    mask = bragg_l_mask(rods, lay, args.bragg) if args.bragg > 0 else None
    if mask is not None:
        print(f"masked {mask.sum()} rows near long-range stacking peaks")

    deltas = ([int(d) for d in args.deltas.split(",")] if args.deltas
              else sorted({max(1, int(f * (nyquist - 1))) for f in np.linspace(0.05, 1, 12)}))
    kwargs = dict(long_range=args.long_range, mask=mask)
    if args.long_range == "free":
        if args.scale is None:
            scale, per_rod = sum_rule_scale(rods, lay)
            print(f"sum-rule scale {scale:.5g} (rods: {np.nanpercentile(per_rod, 16):.4g} - "
                  f"{np.nanpercentile(per_rod, 84):.4g}, {np.isfinite(per_rod).sum()} rods with whole periods)")
        else:
            scale = args.scale
        kwargs["scale"] = scale
    results, best = scan_stacking(rods, lay, deltas, **kwargs)
    print(f"\n{'Delta_max':>9s} {'params':>7s} {'chi2_train':>11s} {'chi2_test':>10s}")
    for d, r in zip(deltas, results):
        print(f"{d:9d} {len(r.a):7d} {r.chi2_train:11.4f} {r.chi2_test:10.4f}")
    r = results[best]
    print(f"held-out minimum at Delta_max = {deltas[best]}; scale {r.scale:.5g} +- {r.scale_esd:.2g}, "
          f"background {r.background:.4g} +- {r.background_esd:.2g}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    reg = r.registry(lay)
    with open(out / "coefficients.csv", "w") as f:
        f.write("delta,offsets,a,esd\n")
        for row in r.table(lay):
            offs = " ".join(f"({a:.4g};{b:.4g})" for a, b in row["offsets"])
            f.write(f"{row['delta']},{offs},{row['a']:.6g},{row['esd']:.3g}\n")
    what = "P_Delta(0)" if r.long_range == "uniform" else "P_Delta(0) - P_inf(0)"
    print(f"\n{what} (same lateral registry): " + ", ".join(f"{d}: {v:.3f}({e:.3f})" for d, (v, e) in
                                                            list(reg.items())[:10]))
    plot(out / "stacking.png", rods, lay, r, results, deltas, best, mask)


def plot(path, rods, lay, r, results, deltas, best, mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, labels, fixed = stacking_design(rods.h, lay, r.orbits, rods.widths, r.long_range)
    calc = r.scale * ((fixed if fixed is not None else 0) + X @ r.a) + r.background
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    reg = r.registry(lay)
    d = np.array(list(reg))
    v = np.array([reg[k] for k in d])
    ax[0].errorbar(d, v[:, 0], v[:, 1], fmt="o", ms=3)
    ax[0].axhline(1 / len(lay.offsets), color="0.6", ls=":", lw=0.8)
    ax[0].set(xlabel=r"$\Delta$ (layers)", ylabel=r"$P_\Delta(\mathbf{0})$", title="same lateral registry")
    ax[1].plot(deltas, [x.chi2_train for x in results], "o-", ms=3, label="train")
    ax[1].plot(deltas, [x.chi2_test for x in results], "s-", ms=3, label="held-out")
    ax[1].axvline(deltas[best], color="0.5", ls=":")
    ax[1].set(xlabel=r"$\Delta_{\max}$", ylabel=r"$\chi^2/N$", title="model selection")
    ax[1].legend()
    colors = plt.cm.Set2.colors
    for k, H in enumerate(rods.hk[:4]):
        sel = rods.rod == k
        top = max(np.nanmax(calc[sel]), 1e-12)
        off = 1.1 * k
        ax[2].plot(rods.h[sel, 2], rods.y[sel] / top + off, ".", ms=2, color=colors[k])
        ax[2].plot(rods.h[sel, 2], calc[sel] / top + off, "-", lw=0.8, color="k")
        ax[2].text(rods.h[sel, 2].min(), off + 0.85, f"({H[0]},{H[1]},L)", fontsize=8)
    ax[2].set(xlabel="L (rlu)", ylabel="intensity / rod maximum (offset)", title="rod profiles")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
