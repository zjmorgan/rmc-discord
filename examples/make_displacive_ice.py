"""
Synthetic known-answer data for the displacement channel: displacive ice on
the Ho sublattice of Ho2Ti2O7.

The same nearest-neighbor ice model as ``make_pyrochlore_data.py``
(16 x 16 x 16 conventional cells, loop moves at T = 0.5 J, 40 chains x 8
samples by default) is read as displacements: every Ho is present and shifted by
+/- delta along its local <111> axis, into one or the other of its two
tetrahedra, two in and two out per tetrahedron. Only the displacements
scatter, so the diffuse intensity tests the displacement correlations
alone,

.. math::

    \\langle \\mathbf{u}_i \\mathbf{u}_j^{\\mathsf{T}} \\rangle
    = \\delta^2 \\langle s_i s_j \\rangle \\hat{\\mathbf{a}}_i
    \\hat{\\mathbf{a}}_j^{\\mathsf{T}}, \\qquad s = \\pm 1,

the spin-ice correlations times delta^2. The intensity is exact in
the displacements (discord-tools ``scattering.nuclear``, Taylor order set
by a 1e-8 tolerance), so it also tests the small-displacement expansion
of the refinement: Q delta reaches 0.86 at h = k = l = 8 for delta = 0.1 A.

The volume is on (h, k, l) with steps of 1/8 rlu over [-8, 8] by default, diffuse only
(Bragg points NaN), with 3% multiplicative noise, symmetrized over m-3m
(unless ``--raw``), as reduced data are. The CIF has Ho fully
occupied with the exact anisotropic ADPs of the displacements,
U = delta^2 a a^T (U11 = U22 = U33 = U12 = U13 = U23 = delta^2 / 3 on the
<111> axis of the Ho site).

Writes into ``$DIFFUSE_DATA_ROOT/pyrochlore_synthetic`` (default
``~/git/discordant-parsimony/local_data``): ``disp_ice.nxs`` (or
``disp_ice_<delta>.nxs`` for another delta), ``Ho2Ti2O7_disp.cif`` (or
``Ho2Ti2O7_disp_<delta>.cif``), and ``truth_disp.npz`` (or
``truth_disp_<delta>.npz``).

Usage: python make_displacive_ice.py [delta] [--chains 40] [--hmax 8] [--raw]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from discord.material import Crystal as DTCrystal
from discord.disorder import DisorderModel, ReplicaExchange, SiteGraph, scattering
from rmc_discord.data.volume import Volume, save

a = 10.1
N = 16
parser = argparse.ArgumentParser(description="Synthetic displacive-ice volume.")
parser.add_argument("delta", nargs="?", type=float, default=0.1, help="displacement (A), default 0.1")
parser.add_argument("--chains", type=int, default=40, help="independent chains averaged, default 40")
parser.add_argument("--hmax", type=float, default=8.0, help="h, k, l range [-hmax, hmax], default 8")
parser.add_argument("--raw", action="store_true", help="do not symmetrize over m-3m")
opts = parser.parse_args()
n_chains, n_samples = opts.chains, 8
step, h_max = 1 / 8, opts.hmax
noise = 0.03
b_Ho = 8.01  # fm
RAW = opts.raw
delta = opts.delta
tag = "" if np.isclose(delta, 0.1) else f"_{delta:g}"
root = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data"))
out = root / "pyrochlore_synthetic"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

t0 = time.time()
crystal = DTCrystal([a] * 3 + [90] * 3, "F d -3 m :2", [["Ho", 0.5, 0.5, 0.5]], (N,) * 3)
graph = SiteGraph(crystal, d_cut=0.36 * a)
tets = graph.cliques([0], 4)
color, axis = graph.ice_gauge(tets)
model = DisorderModel(graph, 2)
model.set_loop_clusters(tets)
model.add_cluster_term(tets, lambda s: 1.0 * (sum(s) - 2) ** 2)
start = (axis[:, 2] > 0).astype(np.int64)

h = np.arange(-h_max, h_max + step / 2, step)
n = len(h)
hkl = np.stack(np.meshgrid(h, h, h, indexing="ij"), -1).reshape(-1, 3)

# species 1 ("in" to the color-0 tetrahedron) moves along +axis, species 0 along -axis
shift = np.stack([-delta * axis, delta * axis], axis=1)


def measure(sig, u):
    return {"Id": scattering.nuclear(graph, hkl, sig, b=[b_Ho, b_Ho], offset=shift)}


def cubic_average(I, n):
    """Average over the 48 operations of m-3m on a centered cubic grid (a smooth expectation)."""
    import itertools
    V = I.reshape(n, n, n)
    out = np.zeros_like(V)
    for perm in itertools.permutations(range(3)):
        P = np.transpose(V, perm)
        for flips in itertools.product((False, True), repeat=3):
            out += np.flip(P, [k for k in range(3) if flips[k]]) if any(flips) else P
    return (out / 48).ravel()


BATCH = 10  # chains per batch: every sample's intensity is kept in memory during a run
sums, sigmas = {}, []
for b0 in range(0, n_chains, BATCH):
    nb = min(BATCH, n_chains - b0)
    re = ReplicaExchange(model, [0.5] * nb, seed=1 + b0)
    re.initialize(np.array([start] * nb))
    res = re.run(n_samples * 5, n_thermal=50, sample_interval=5, measure=measure, exchange=False, loop=2, flip=0.2)
    for key, value in res["samples"].items():
        sums[key] = sums.get(key, 0) + value.sum(axis=(0, 1))
    sigmas.append(re.sigma.copy())
    del res
    print(f"  chains {b0 + nb}/{n_chains} ({time.time() - t0:.0f} s)", flush=True)
sigma = np.concatenate(sigmas)
I = sums["Id"] / (n_chains * n_samples)
n_in = np.array([s[tets].sum(1) for s in sigma])
print(f"truth: {n_chains} x {n_samples} samples, 2:2 tetrahedra {np.mean(n_in == 2):.3f}; delta {delta:g} A, "
      f"Q delta at most {2 * np.pi * h_max * np.sqrt(3) / a * delta:.2f} ({time.time() - t0:.0f} s)")

bragg = np.all(np.abs(hkl - np.round(hkl)) < 1e-9, axis=1)
edges = [np.linspace(-h_max - step / 2, h_max + step / 2, n + 1)] * 3
# uncertainties from the smooth (symmetry-averaged) intensity, not the speckled value itself, which
# would weight low speckle points up and bias merged and refined intensities low; the speckle of a
# finite set of configurations (relative 1 / sqrt(number of independent samples)) is included
# by default the volume is symmetrized over m-3m like reduced data (speckle down by up to sqrt(48));
# --raw keeps every point independent (then merge equivalents with "mean")
smooth = cubic_average(I, n)
speckle = 1 / np.sqrt(n_chains * n_samples)
y = I * (1 + noise * rng.standard_normal(len(hkl)))
var = ((noise**2 + speckle**2) * smooth**2 + (1e-3 * I.mean()) ** 2)
if not RAW:
    y = cubic_average(y, n)
    var = var / 48
y[bragg], var[bragg] = np.nan, np.nan
save(Volume(signal=y.reshape(n, n, n), variance=var.reshape(n, n, n), edges=edges, W=np.eye(3)),
     out / f"disp_ice{tag}.nxs")
print(f"disp_ice{tag}: {n}^3 points, mean {np.nanmean(y):.3g} ({time.time() - t0:.0f} s)")

# exact average ADP of the Ho at (1/2, 1/2, 1/2): delta^2 a a^T with a along the site's <111> axis
site = np.argmin(np.linalg.norm(graph.r / a - 0.5, axis=1))
U = delta**2 * np.outer(axis[site], axis[site])
assert np.allclose(U, U[0, 0]), "the (1/2, 1/2, 1/2) site's axis should be along [111]"
cif = f"""data_Ho2Ti2O7_displacive_ice
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F d -3 m :2'
_space_group_IT_number 227
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ho1 Ho3+ 0.5 0.5 0.5 1 {delta**2 / 3:.6g}
Ti1 Ti4+ 0 0 0 1 0.003
O1 O2- 0.3302 0.125 0.125 1 0.005
O2 O2- 0.375 0.375 0.375 1 0.005
loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_12
_atom_site_aniso_U_13
_atom_site_aniso_U_23
Ho1 {U[0, 0]:.6g} {U[1, 1]:.6g} {U[2, 2]:.6g} {U[0, 1]:.6g} {U[0, 2]:.6g} {U[1, 2]:.6g}
"""
(out / f"Ho2Ti2O7_disp{tag}.cif").write_text(cif)
np.savez_compressed(out / f"truth_disp{tag}.npz", sigma=sigma, axis=axis, r=graph.r, tets=tets, delta=delta,
                    I_displacive=I, hkl=hkl)
print(f"wrote {out} ({time.time() - t0:.0f} s)")
