"""
Known-answer test of the occupancy, size-effect, and displacement channels:
refine the synthetic fcc size-effect alloy (``make_size_effect.py``) through
the same workflow as the GUI and compare with the true correlations.

The structure has Ni1 and Cr1 sharing each fcc position (occupancy 1/2,
an exclusive cluster). The true correlations come from the stored
occupancies n and displacements u of every (occupancy, snapshot), in the
conventions of the model (v = n u for present atoms):

* occupancy: :math:`\\langle\\delta n_i\\,\\delta n_j\\rangle`;
* size effect: :math:`\\boldsymbol{\\sigma} = \\langle\\delta n_i
  \\mathbf{v}_j\\rangle - \\langle\\mathbf{v}_i\\delta n_j\\rangle`, reported
  as its projection on the bond (> 0: the pair expands);
* displacement: :math:`\\langle\\mathbf{v}_i\\mathbf{v}_j^\\mathsf{T}\\rangle`,
  reported as its trace.

For the size effect and displacements one data set determines only the
b-weighted mean over the species pairs on the same positions (e.g.
:math:`\\sum_{st} b_s b_t \\boldsymbol{\\sigma}_{st} / \\sum_{st} b_s b_t`),
which the refinement reports and the truth is compared as.

Nested models (occupancy, + size effect, + displacement) are compared by
held-out chi2. The single-site thermal diffuse term is left to the radial
background. The synthetic intensities are point values at the bin centers,
so the model is evaluated without bin averaging.

Usage: python size_effect_recovery.py [r_max] [q_max]   (default 6 A, all Q)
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
root = root / "size_effect_synthetic"
r_max = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
q_max = float(sys.argv[2]) if len(sys.argv) > 2 else np.inf
truth = np.load(root / "truth.npz")
a, L = float(truth["a"]), 16
LABELS = {0: "Cr1", 1: "Ni1"}  # species index of the configurations -> CIF label


def configurations(sites):
    """Joint (n, v) lattice arrays, (m, L, L, L, n_sites + 3 n_sites), one row per (occupancy, snapshot)."""
    frac = truth["r"] / a
    cell = np.floor(frac + 1e-6).astype(int)
    x = frac - cell
    cell = np.mod(cell, L)
    sigma, u = truth["sigma"], truth["u"].astype(float)  # (n_occ, atoms), (n_snap, n_occ, atoms, 3)
    k = len(sites)
    out = np.zeros((u.shape[0] * u.shape[1], L, L, L, 4 * k))
    for species, label in LABELS.items():
        for s in np.flatnonzero(sites.label == label):
            at = np.flatnonzero(np.all(np.abs((x - sites.x[s] + 0.5) % 1 - 0.5) < 1e-4, axis=1))
            for o in range(sigma.shape[0]):
                here = at[sigma[o, at] == species]
                c = cell[here]
                for t in range(u.shape[0]):
                    m = t * sigma.shape[0] + o
                    out[m, c[:, 0], c[:, 1], c[:, 2], s] = 1.0
                    out[m, c[:, 0], c[:, 1], c[:, 2], k + 3 * s: k + 3 * s + 3] = u[t, o, here]
    return out


def true_values(joint, k, table, kind):
    mean = np.concatenate([joint[..., :k].mean(axis=(0, 1, 2, 3)), np.zeros(3 * k)])
    R, C = covariance_from_configurations(joint, 3, mean=mean)
    look = {tuple(r): q for q, r in enumerate(R)}
    out = np.zeros(len(table.value))
    for q, ((i, j), dR, r) in enumerate(zip(table.sites, table.dR, table.r)):
        Bk = C[look[tuple(dR)]]
        if kind == "occupancy":
            out[q] = Bk[i, j]
        elif kind == "size effect":
            sigma = Bk[i, k + 3 * j: k + 3 * j + 3] - Bk[k + 3 * i: k + 3 * i + 3, j]
            out[q] = sigma @ (r / np.linalg.norm(r))
        else:
            out[q] = np.trace(Bk[k + 3 * i: k + 3 * i + 3, k + 3 * j: k + 3 * j + 3])
    return out


def species_mean(values, table, sites):
    """b-weighted mean of a per-pair quantity over the species sharing each pair of positions."""
    position = np.unique(np.round(sites.x, 6), axis=0, return_inverse=True)[1].ravel()
    w = sites.b[table.sites[:, 0]] * sites.b[table.sites[:, 1]]
    key = np.column_stack([position[table.sites[:, 0]], position[table.sites[:, 1]], table.dR])
    _, group = np.unique(key, axis=0, return_inverse=True)
    group = group.ravel()
    return (np.bincount(group, w * values) / np.bincount(group, w))[group]


crystal = Crystal.from_cif(str(root / "NiCr_fcc.cif"))
structure = Structure.from_crystal(crystal)
t0 = time.time()
obs = from_volume(volume.load(root / "size_effect.nxs"), structure, bragg_radius=0.0, q_range=(0.0, q_max),
                  merge="first", held_out=0.2, seed=0)  # symmetrized data: one per orbit
obs = replace(obs, widths=np.zeros(3))  # point values, not bin integrals
print(f"fcc size effect, epsilon {float(truth['epsilon']):g}: {len(obs)} observations ({obs.held.sum()} held out), "
      f"|Q| <= {q_max:g}; r_max {r_max:g} A ({time.time() - t0:.0f} s)")

joint = None
for channels in (dict(occupancy=True), dict(occupancy=True, size_effect=True),
                 dict(occupancy=True, size_effect=True, displacement=True)):
    t = time.time()
    model = PairModel(structure, ModelSpec(active=["Ni1", "Cr1"], r_max=r_max, cluster_distance=0.5, **channels))
    fit = model.fit(obs, background="radial", spacing=0.25)
    name = " + ".join(b.name for b in model.blocks if b.report)
    print(f"\n{name}: {model.n_free} free, {fit.ties} ties, chi2 train {fit.chi2_train:.3f} test {fit.chi2_test:.3f}, "
          f"scale {fit.refinement.scale:.4f} ({time.time() - t:.0f} s)")
    sites = model.blocks[0].sites
    if joint is None:
        joint = configurations(sites)
    for kind, table in model.tables(fit, {"Ni1": "Ni", "Cr1": "Cr"}).items():
        true = true_values(joint, len(sites), table, kind)
        if kind != "occupancy":
            # one data set determines only the b-weighted mean over the species pairs of a mixed
            # site on the same positions (the refinement reports it); compare the truth likewise
            true = species_mean(true, table, sites)
        off = table.distance > 1e-6
        big = off & (np.abs(true) > 0.1 * np.abs(true[off]).max())
        z = (table.value - true)[big] / np.maximum(table.error[big], 1e-15)
        print(f"  {kind}: median |refined - truth| / esd {np.median(np.abs(z)):.2f}, median relative error "
              f"{np.median(np.abs(table.value - true)[big] / np.abs(true[big])):.3f} ({big.sum()} pairs)")
        names = np.array(table.labels)
        print(f"    {'pair':8s} {'r (A)':>7s} {'refined':>11s} {'esd':>9s} {'truth':>11s}")
        for r in np.unique(np.round(table.distance[off], 3))[:3]:
            on = off & np.isclose(table.distance, r, atol=1e-3)
            keys = names[on] if names is not None else np.array([""] * on.sum())
            for key in dict.fromkeys(keys):
                sel = np.flatnonzero(on)[keys == key]
                print(f"    {key:8s} {r:7.3f} {table.value[sel].mean():+11.6f} {table.error[sel].mean():9.6f} "
                      f"{true[sel].mean():+11.6f}")
