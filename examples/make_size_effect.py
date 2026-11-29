"""
Synthetic known-answer data for the size-effect channel: a 3-D analogue of
the square-lattice models of Welberry, J. Appl. Cryst. 19, 382 (1986) and
Butler, Withers & Welberry, Acta Cryst. A48, 737 (1992).

A binary fcc alloy A_0.5 B_0.5 (a = 3.6 A, 16 x 16 x 16 conventional cells,
16384 atoms) with A the larger atom and the stronger scatterer (A = Ni,
b = 10.3 fm; B = Cr, b = 3.635 fm; the labels only set the scattering
lengths). As in Welberry (1986), the occupancy is generated first and held
fixed while the displacements relax:

1. Occupancy: nearest-neighbor pair energy favoring unlike neighbors,
   sampled with composition-conserving swaps (short-range order, Warren-
   Cowley alpha_1 < 0), 48 independent chains by default.
2. Displacements: central Hooke's-law springs on nearest-neighbor bonds
   with rest lengths d (1 + epsilon) for AA, d for AB and d (1 - epsilon)
   for BB (size-effect strains +/- epsilon), Metropolis Monte Carlo at
   temperature T, ``n_snap`` snapshots per occupancy. fcc nearest-neighbor
   central springs are mechanically stable (unlike simple cubic or the
   square lattice without a planar constraint).

The intensity of every (occupancy, snapshot) is exact in the displacements
(discord-tools ``scattering.nuclear``), so the data test the
occupancy, size-effect, and displacement channels together, and the
first- and second-order expansions of the refinement: with rms
displacements of a few hundredths of an Angstrom, Q u reaches about 0.5
at h = k = l = 4.

The volume is on (h, k, l) with steps of 1/8 rlu over [-4, 4], diffuse only
(Bragg points NaN), with 3% multiplicative noise, symmetrized over m-3m
(unless ``--raw``), as reduced data are. The CIF is Fm-3m with Ni1
and Cr1 sharing (0, 0, 0) at occupancy 1/2 and the isotropic mean-square
displacement of each species measured from the snapshots.

Writes into ``$DIFFUSE_DATA_ROOT/size_effect_synthetic`` (default
``~/git/discordant-parsimony/local_data``): ``size_effect.nxs``,
``NiCr_fcc.cif``, and ``truth.npz`` (occupancies, displacements, positions).

Usage: python make_size_effect.py [epsilon] [--runs 48] [--hmax 4] [--raw]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from discord.material import Crystal as DTCrystal
from discord.disorder import DisorderModel, ReplicaExchange, SiteGraph, correlations, scattering
from discord.parameters.constants import kB
from rmc_discord.crystal.tables import scattering_length
from rmc_discord.data.volume import Volume, save

a = 3.6
N = 16
parser = argparse.ArgumentParser(description="Synthetic fcc size-effect alloy volume.")
parser.add_argument("epsilon", nargs="?", type=float, default=0.03, help="size-effect strain, default 0.03")
parser.add_argument("--runs", type=int, default=48, help="independent occupancies averaged, default 48")
parser.add_argument("--hmax", type=float, default=4.0, help="h, k, l range [-hmax, hmax], default 4")
parser.add_argument("--raw", action="store_true", help="do not symmetrize over m-3m")
opts = parser.parse_args()
n_occ, n_snap = opts.runs, 8  # independent occupancies, displacement snapshots per occupancy
step, h_max = 1 / 8, opts.hmax
noise = 0.03
RAW = opts.raw
epsilon = opts.epsilon
T_occ, V_AB = 600.0, -15.0  # K, meV: unlike nearest neighbors favored (alpha_1 < 0)
T = float(os.environ.get("SE_T", 300.0))  # K, displacement relaxation
k_long = 2000.0  # meV / A^2 per bond, rms thermal displacement ~ 0.04 A at 300 K
B, A = 0, 1  # species labels: A large
b = np.array([scattering_length("Cr").real, scattering_length("Ni").real], float)  # [b_B, b_A]
root = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data"))
out = root / "size_effect_synthetic"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

t0 = time.time()
crystal = DTCrystal([a] * 3 + [90] * 3, "F m -3 m", [["Ni", 0, 0, 0]], (N,) * 3)
graph = SiteGraph(crystal, d_cut=0.75 * a)  # nearest neighbors only (0.707 a)
nn = graph.clusters_from_template([[0, 0, 0], [0.5, 0.5, 0]])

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


# 1. quenched occupancy with short-range order
occ = DisorderModel(graph, 2)
occ.set_pair_energies([0], [[0.0, V_AB], [V_AB, 0.0]])
sig0 = np.array([occ.random_occupancy([0.5, 0.5], r) for r in range(n_occ)])
re = ReplicaExchange(occ, [T_occ] * n_occ, seed=1)
re.initialize(sig0)
re.run(1, n_thermal=300, swap=1, exchange=False)
sigma = re.sigma.copy()
alpha1 = np.mean([correlations.cluster_correlation(s, nn, A) for s in sigma])
print(f"occupancy: {n_occ} chains, c_A {sigma.mean():.3f}, nearest-neighbor <s s> {alpha1:+.3f} "
      f"({time.time() - t0:.0f} s)")

# 2. thermal displacements with size-effect springs, occupancy fixed
h = np.arange(-h_max, h_max + step / 2, step)
n = len(h)
hkl = np.stack(np.meshgrid(h, h, h, indexing="ij"), -1).reshape(-1, 3)
disp = DisorderModel(graph, 2)
disp.set_springs([0], k_long=k_long, epsilon=[[-epsilon, 0.0], [0.0, epsilon]])


def measure(s, u):
    u = u - u.mean(axis=0)  # the free translation does not scatter
    return {"I": scattering.nuclear(graph, hkl, s, u, b=b), "u": u.astype(np.float32)}


BATCH = 12  # occupancies per batch: every snapshot's intensity is kept in memory during a run
I, us, acceptance = 0.0, [], []
for b0 in range(0, n_occ, BATCH):
    nb = min(BATCH, n_occ - b0)
    re = ReplicaExchange(disp, [T] * nb, seed=2 + b0)
    re.initialize(sigma[b0 : b0 + nb])
    res = re.run(n_snap * 20, n_thermal=300, displace=1, sample_interval=20, exchange=False, measure=measure)
    I = I + res["samples"]["I"].sum(axis=(0, 1))
    us.append(res["samples"]["u"])
    acceptance.append(res["acceptance"]["displace"].mean())
    del res
    print(f"  occupancies {b0 + nb}/{n_occ} ({time.time() - t0:.0f} s)", flush=True)
I = I / (n_occ * n_snap)
u = np.concatenate(us, axis=1)  # (n_snap, n_occ, n_sites, 3)
msd = [np.mean(np.sum(u[:, sigma == sp] ** 2, axis=-1)) / 3 for sp in (B, A)]
print(f"displacements: {n_snap} snapshots per occupancy, acceptance {np.mean(acceptance):.2f}; "
      f"U_iso Cr {msd[B]:.5f}, Ni {msd[A]:.5f} A^2; Q u at most "
      f"{2 * np.pi * h_max * np.sqrt(3) / a * np.sqrt(3 * max(msd)):.2f} ({time.time() - t0:.0f} s)")

bragg = np.all(np.abs(hkl - np.round(hkl)) < 1e-9, axis=1)
edges = [np.linspace(-h_max - step / 2, h_max + step / 2, n + 1)] * 3
# uncertainties from the smooth (symmetry-averaged) intensity, not the speckled value itself, which
# would weight low speckle points up and bias merged and refined intensities low; the speckle of a
# finite set of configurations (relative 1 / sqrt(number of independent occupancies)) is included
# by default the volume is symmetrized over m-3m like reduced data (speckle down by up to sqrt(48));
# --raw keeps every point independent (then merge equivalents with "mean")
smooth = cubic_average(I, n)
speckle = 1 / np.sqrt(n_occ)
y = I * (1 + noise * rng.standard_normal(len(hkl)))
var = ((noise**2 + speckle**2) * smooth**2 + (1e-3 * I.mean()) ** 2)
if not RAW:
    y = cubic_average(y, n)
    var = var / 48
y[bragg], var[bragg] = np.nan, np.nan
save(Volume(signal=y.reshape(n, n, n), variance=var.reshape(n, n, n), edges=edges, W=np.eye(3)),
     out / "size_effect.nxs")
print(f"size_effect: {n}^3 points, mean {np.nanmean(y):.3g} ({time.time() - t0:.0f} s)")

cif = f"""data_NiCr_fcc_size_effect
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0 0 0 0.5 {msd[A]:.6g}
Cr1 Cr 0 0 0 0.5 {msd[B]:.6g}
"""
(out / "NiCr_fcc.cif").write_text(cif)
np.savez_compressed(out / "truth.npz", sigma=sigma, u=u, r=graph.r, a=a, b=b, epsilon=epsilon, T=T,
                    k_long=k_long, I=I, hkl=hkl)
print(f"wrote {out} ({time.time() - t0:.0f} s)")
