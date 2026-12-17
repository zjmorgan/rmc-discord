"""
CuCrP2S6 at 230 K (single-crystal X-ray, Mo): Cu+ occupancy correlations.

Above T* ~ 155 K the average structure is the paraelectric C2/c phase:
each CuS6 octahedron has an up and a down Cu site, each half occupied
(Guo et al., Adv. Sci. 2026). The two sites are one 8f position (Cu1)
2.74 A apart, an exclusive pair: a cluster distance of 3 A makes the
occupancy of each octahedron sum to one, fixing the up-down correlation.
The refined coefficients are the occupancy correlations
:math:`\\langle \\delta n_i \\delta n_j\\rangle` of Cu sites per pair
orbit, with X-ray form factors (Cu1+, Cr3+, P, S).

The structure is ``CuCrP2S6.cif`` (C2/c): an ordered Pc refinement
projected onto C2/c (Cu split up/down at 1/2, re-exported with VESTA), on the
230 K cell. It is a model of the average structure, not a 230 K
refinement.

Three properties of the volume are handled here:

* its stored lattice is the 2 x 2 x 2 cell, while h, k, l index the
  C2/c cell (h + k even, h0l with l even): the CIF supplies the metric;
* its errors were placeholders (sigma = I in every bin); the file now
  carries a local scatter estimate (``scatter_variance``: second
  differences averaged over 7^3 boxes, injected with ``inject_errors``),
  as the relative noise grows from ~5% at low |Q| to ~40% at the edges.
  A file still holding placeholders gets the same estimate on loading;
* stacking faults give sharp rods along l at h + k even, k != 3n,
  which no Cu correlation describes: they are masked.

The data are 2/m symmetrized (one bin per Laue orbit is used).

Poisson fits (``--likelihood poisson``) need a volume from the maximum-likelihood
reduction (``parallel_reduction_norm.py``: I = N/E, sigma^2 = max(N, 1)/E^2), whose
counts N and exposures E are recovered exactly; the counts are then modeled as
E (model + b). ``--percentile P`` adds a fixed background b: the P-th percentile
of |Q| shells (bins merged 2 x 2 x 2 first), added to the model, not subtracted.

Usage: python cucrp2s6_xray.py [r_max ...] [--h-max 3] [--size-effect] [--scale s]
       [--volume file.nxs] [--background radial|polynomial|none]
       [--likelihood gaussian|poisson] [--percentile 15]
       (default r_max 6 9 12; data under $DIFFUSE_DATA_ROOT/CuCrP2S6_230K)
Writes cucrp2s6_xray/occupancy_<r_max>.h5 and shells_<r_max>.csv.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from rmc_discord.analysis import write_shells
from rmc_discord.crystal.structure import Crystal
from rmc_discord.data import volume
from rmc_discord.pairs import Structure
from rmc_discord.pairs.sampling import from_volume, percentile_background
from rmc_discord.pairs.workflow import ModelSpec, PairModel

ROOT = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data")) / "CuCrP2S6_230K"
CLUSTER = 3.0  # Angstrom: groups the up and down Cu sites of an octahedron (2.74 A apart)
BRAGG_RADIUS = 0.25  # inverse Angstrom: the peaks are elongated, with strong tails
Q_RANGE = (0.6, 7.0)  # inverse Angstrom
ROD = (0.05, 0.1)  # half-widths in h and k (r.l.u.) of the masked stacking-fault rods
ERROR_FLOOR = 0.02


def rod_mask(v, half_widths=ROD):
    """Bins on the stacking-fault rods (h, k) along l: h + k even, k != 3n."""
    h, k = (0.5 * (e[1:] + e[:-1]) for e in v.edges[:2])
    H, K = np.meshgrid(h, k, indexing="ij")
    hi, ki = np.rint(H), np.rint(K)
    on = (np.abs(H - hi) < half_widths[0]) & (np.abs(K - ki) < half_widths[1])
    on &= ((hi + ki) % 2 == 0) & (ki % 3 != 0)
    return np.broadcast_to(on[:, :, None], v.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("r_max", nargs="*", type=float, default=[6.0, 9.0, 12.0])
    p.add_argument("--h-max", type=float, default=None, help="keep max |h_a| <= h_max (a quick test)")
    p.add_argument("--size-effect", action="store_true", help="also refine Cu occupancy-displacement coefficients")
    p.add_argument("--held-out", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=None, help="hold the scale factor (refined by default)")
    p.add_argument("--volume", default="CuCrP2S6_230K_xray.nxs",
                   help="file in the data folder, e.g. CuCrP2S6_230K_xray_p15.nxs (15th-percentile |Q| background "
                        "subtracted)")
    p.add_argument("--background", default="radial", choices=["radial", "polynomial", "none"])
    p.add_argument("--likelihood", default="gaussian", choices=["gaussian", "poisson"])
    p.add_argument("--percentile", type=float, default=None,
                   help="fixed background added to the model: this percentile of each |Q| shell")
    args = p.parse_args()
    out = Path("cucrp2s6_xray")
    out.mkdir(exist_ok=True)

    crystal = Crystal.from_cif(str(ROOT / "CuCrP2S6.cif"))
    structure = Structure.from_crystal(crystal)

    t0 = time.time()
    v = volume.load(ROOT / args.volume)
    rods = rod_mask(v)
    variance = v.variance
    errors = "from the file"
    if volume.placeholder_errors(v.signal, variance):
        variance, errors = volume.scatter_variance(v.signal), "placeholders in the file: local scatter estimate"
    signal = np.where(rods, np.nan, v.signal)
    v = volume.Volume(signal=signal, variance=variance, edges=v.edges, W=v.W)
    print(f"volume {v.shape}: {np.isfinite(v.signal).mean():.3f} measured, rods mask {rods.mean():.4f}; "
          f"errors {errors} (+{ERROR_FLOOR:.0%} floor); {time.time() - t0:.0f} s")

    t0 = time.time()
    poisson = args.likelihood == "poisson"
    obs = from_volume(v, structure, bragg_radius=BRAGG_RADIUS, q_range=Q_RANGE, h_max=args.h_max, merge="first",
                      error_floor=0.0 if poisson else ERROR_FLOOR, held_out=args.held_out, seed=0,
                      counts="infer" if poisson else None)
    print(f"{obs.info['bins']} bins -> {len(obs)} observations ({obs.held.sum()} held out); {time.time() - t0:.0f} s")
    if poisson:
        print(f"  counts per observation: median {obs.info['counts']['median']:.0f}, "
              f"{obs.info['counts']['zero']} zero")
    offset = None
    if args.percentile is not None:
        offset, (q, value, _) = percentile_background(v, structure, args.percentile, width=0.05, coarsen=2,
                                                      counts="infer" if poisson else None)
        print(f"  {args.percentile:g}th-percentile background: {value[0]:.3g} at |Q| {q[0]:.2f} to "
              f"{value[-1]:.3g} at {q[-1]:.2f} 1/A")

    for r_max in args.r_max:
        t = time.time()
        spec = ModelSpec(active=["Cu1"], r_max=r_max, cluster_distance=CLUSTER, size_effect=args.size_effect,
                         radiation="xray")
        model = PairModel(structure, spec)
        fit = model.fit(obs, background=None if args.background == "none" else args.background, spacing=0.5,
                        degree=0, scale=args.scale, likelihood=args.likelihood, offset=offset)
        if fit.stats is not None:
            print(f"  Poisson: {fit.stats['passes']} passes, deviance/N {fit.stats['deviance'] / fit.n_train:.3f}")
        print(f"\nr_max {r_max:g} A: {model.n_coefficients} coefficients ({model.n_free} free), "
              f"train chi2/N {fit.chi2_train:.3f}, held-out chi2/N {fit.chi2_test:.3f}, scale "
              f"{fit.refinement.scale:.4g} ± {fit.refinement.scale_esd:.2g} ({time.time() - t:.0f} s)")
        for note in fit.notes:
            print("  warning:", note)
        table = model.tables(fit)["occupancy"]
        shells = table.shells()
        print(f"  {'pair':12s} {'r (A)':>7s} {'<dn dn>':>10s} {'esd':>9s}")
        for k in np.argsort(shells["distance"])[:12]:
            print(f"  {shells['label'][k]:12s} {shells['distance'][k]:7.3f} {shells['value'][k]:10.4f} "
                  f"{shells['error'][k]:9.2g}")
        table.save(out / f"occupancy_{r_max:g}.h5")
        write_shells(shells, out / f"shells_{r_max:g}.csv")


if __name__ == "__main__":
    main()
