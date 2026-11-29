"""
Known-answer test of the displacement channel: refine the synthetic
displacive-ice data (``make_displacive_ice.py``) through the same
workflow as the GUI and compare with the true correlations.

Every Ho is present and shifted by +/- delta along its local <111> axis,
so the true displacement correlations are
:math:`\\langle\\mathbf{u}_i\\mathbf{u}_j^\\mathsf{T}\\rangle = \\delta^2
\\langle s_i s_j\\rangle\\hat{\\mathbf{a}}_i\\hat{\\mathbf{a}}_j^\\mathsf{T}`,
computed here from the stored configurations. The tables report the trace
per pair, :math:`\\delta^2\\langle s_i s_j\\rangle\\,\\hat{\\mathbf{a}}_i
\\cdot\\hat{\\mathbf{a}}_j`.

Nothing is fixed in a displacement-only model (the self term is not a
coefficient), so the scale is not refined and the correlations come out
in the units of the data, which are absolute here. The self term
(the single-site thermal diffuse scattering, isotropic in |Q| for cubic
symmetry) is left to the radial background.

The synthetic intensities are point values at the bin centers, so the
model is evaluated without bin averaging (zero widths).

Usage: python displacive_ice_recovery.py [delta] [r_max ...]
       (delta selects the data set, default 0.1; r_max default 8 12)
"""

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rmc_discord.crystal.structure import Crystal
from rmc_discord.data import volume
from rmc_discord.pairs import Structure
from rmc_discord.pairs.correlations import covariance_from_configurations
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.workflow import ModelSpec, PairModel

root = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data"))
root = root / "pyrochlore_synthetic"
args = [float(v) for v in sys.argv[1:]]
delta = args[0] if args else 0.1
r_values = args[1:] or [8.0, 12.0]
tag = "" if np.isclose(delta, 0.1) else f"_{delta:g}"
a, L = 10.1, 16
truth = np.load(root / f"truth_disp{tag}.npz")


def truth_fields(active):
    """Map the truth atoms onto (cell, active position) of the refined structure."""
    frac = truth["r"] / a
    cell = np.floor(frac + 1e-6).astype(int)
    x = frac - cell
    d = (x[:, None, :] - active.x[None] + 0.5) % 1 - 0.5
    pos = np.argmin(np.abs(d).max(axis=2), axis=1)
    assert np.abs(d[np.arange(len(pos)), pos]).max() < 1e-4
    return np.mod(cell, L), pos


def true_traces(active, table):
    """delta^2 <s_i s_j> a_i . a_j for every pair of a correlation table."""
    cell, pos = truth_fields(active)
    u = (2 * truth["sigma"] - 1)[..., None] * truth["axis"][None] * float(truth["delta"])
    lattice = np.zeros((u.shape[0], L, L, L, len(active), 3))
    lattice[:, cell[:, 0], cell[:, 1], cell[:, 2], pos] = u
    R, C = covariance_from_configurations(lattice.reshape(*lattice.shape[:4], -1), 3, mean=np.zeros(3 * len(active)))
    look = {tuple(r): k for k, r in enumerate(R)}
    return np.array([np.trace(C[look[tuple(dR)]][3 * i: 3 * i + 3, 3 * j: 3 * j + 3])
                     for (i, j), dR in zip(table.sites, table.dR)])


crystal = Crystal.from_cif(str(root / f"Ho2Ti2O7_disp{tag}.cif"))
structure = Structure.from_crystal(crystal)
t0 = time.time()
obs = from_volume(volume.load(root / f"disp_ice{tag}.nxs"), structure, bragg_radius=0.0, merge="first", held_out=0.2,
                  seed=0)  # symmetrized data: one per orbit
obs = replace(obs, widths=np.zeros(3))  # point values, not bin integrals
print(f"displacive ice, delta {delta:g} A: {len(obs)} observations ({obs.held.sum()} held out); "
      f"{time.time() - t0:.0f} s")

for r_max in r_values:
    t = time.time()
    model = PairModel(structure, ModelSpec(active=["Ho1"], r_max=r_max, occupancy=False, displacement=True))
    fit = model.fit(obs, background="radial", spacing=0.25)
    table = model.tables(fit)["displacement"]
    true = true_traces(model.sites.select(["Ho1"]), table)
    print(f"\nr_max {r_max:g} A: {model.n_free} free, chi2 train {fit.chi2_train:.3f} test {fit.chi2_test:.3f}, "
          f"scale {fit.refinement.scale:.4g} ({time.time() - t:.0f} s)")
    shells = np.unique(np.round(table.distance, 3))
    print(f"  {'r (A)':>7s} {'pairs':>5s} {'refined':>10s} {'esd':>9s} {'truth':>10s} {'ratio':>7s}")
    for r in shells[:12]:
        on = np.isclose(table.distance, r, atol=1e-3)
        fit_v, err, true_v = table.value[on].mean(), table.error[on].mean(), true[on].mean()
        ratio = fit_v / true_v if abs(true_v) > 1e-12 else np.nan
        print(f"  {r:7.3f} {on.sum():5d} {fit_v:+10.6f} {err:9.6f} {true_v:+10.6f} {ratio:7.3f}")
    off = table.distance > 1e-6
    big = off & (np.abs(true) > 0.1 * np.abs(true[off]).max())
    z = (table.value - true)[big] / np.maximum(table.error[big], 1e-15)
    slope = np.sum(table.value[off] * true[off]) / np.sum(true[off] ** 2)
    print(f"  per pair ({big.sum()} above 10% of max): median |refined - truth| / esd {np.median(np.abs(z)):.2f}, "
          f"median relative error {np.median(np.abs(table.value - true)[big] / np.abs(true[big])):.3f}; "
          f"least-squares refined/truth {slope:.3f}")
