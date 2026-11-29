"""
Synthetic known-answer data for in-plane size effects: the square-lattice
models of Welberry, J. Appl. Cryst. 19, 382 (1986) and Butler, Withers &
Welberry, Acta Cryst. A48, 737 (1992), as a tetragonal crystal of
decoupled layers.

A binary alloy A_0.5 B_0.5 on a square lattice (P4/mmm, a = 3 A), layers
c = 10 A apart with no bonds between them, displacements in the plane only
(the planar models of the papers), 64 x 64 cells x 8 layers. The diffuse
scattering is rods along l; only in-plane pair correlations are present, so
a per-axis pair range with a short reach along c fits it.

``--model welberry`` (default): A = Ni (large, b = 10.3 fm), B = Cr
(3.635 fm). Preferred nearest-neighbor contacts 34, 32, 30 for AA, AB, BB
(a0 = 32 units: size-effect strains +1/16, 0, -1/16), central springs with
kappa / kT = 0.5 per unit^2 on nearest and diagonal bonds (the same strains on
both; nearest-neighbor central springs alone have no shear stiffness on a
square lattice, so thermal displacements would drift), thermal Monte Carlo
with the occupancy held fixed. The occupancy (``--case``) is random, or has zero pair correlations
but nonzero multi-site ones: plaquette phi_ijkl = +/-0.8 or triangle
tau_jkl = 0.4 (Welberry's Hamiltonians on unit squares and three of their
corners).

``--model butler``: A = Zn (large, 5.68 fm), B = Cu (7.718 fm), similar
scatterers so displacement scattering dominates. Random occupancy, rest
lengths a0 (1 +/- 0.05), 50 zero-temperature Monte Carlo steps with a
fixed trial step of 0.02 a0 (halted early, as in the paper).

The intensity is exact in the displacements (discord-tools). The volume is
on (h, k, l) with steps of 1/16 rlu in h and k over [-4.5, 4.5] and 1/2 rlu
in l over [-2, 2], diffuse only, 3% noise, symmetrized over 4/mmm (unless
``--raw``). The CIF has A1 and B1 sharing (0, 0, 0) at occupancy 1/2 with
the measured in-plane mean-square displacement of each species (U33 = 0).

Writes into ``$DIFFUSE_DATA_ROOT/square_<model>[_<case>]`` (default
``~/git/discordant-parsimony/local_data``): ``size_effect.nxs``,
``square.cif``, and ``truth.npz``.

Usage: python make_square_size_effect.py [--model welberry|butler]
       [--case random|plaquette+|plaquette-|triangle] [--runs 40] [--raw]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from discord.material import Crystal as DTCrystal
from discord.disorder import DisorderModel, ReplicaExchange, SiteGraph, correlations, scattering
from discord.parameters.constants import kB
from rmc_discord.crystal.structure import Crystal
from rmc_discord.crystal.tables import scattering_length
from rmc_discord.pairs import Structure
from synthetic_utils import write_volume

parser = argparse.ArgumentParser(description="Synthetic square-lattice size-effect volume.")
parser.add_argument("--model", choices=("welberry", "butler"), default="welberry")
parser.add_argument("--case", choices=("random", "plaquette+", "plaquette-", "triangle"), default="random",
                    help="Welberry occupancy (default random)")
parser.add_argument("--runs", type=int, default=40, help="independent occupancies averaged, default 40")
parser.add_argument("--snapshots", type=int, default=4, help="thermal snapshots per occupancy (welberry), default 4")
parser.add_argument("--raw", action="store_true", help="do not symmetrize over 4/mmm")
opts = parser.parse_args()

a, c = 3.0, 10.0
N, Nz = 64, 8
B, A = 0, 1  # species labels: A large
names = {"welberry": ("Ni", "Cr"), "butler": ("Zn", "Cu")}[opts.model]  # (A, B)
b = np.array([scattering_length(names[1]).real, scattering_length(names[0]).real])  # [b_B, b_A]
tag = opts.model if opts.model == "butler" else f"welberry_{opts.case.replace('+', 'p').replace('-', 'm')}"
root = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data"))
out = root / f"square_{tag}"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
t0 = time.time()

crystal = DTCrystal([a, a, c, 90, 90, 90], "P 4/m m m", [["Ni", 0, 0, 0]], (N, N, Nz))
graph = SiteGraph(crystal, d_cut=1.5 * a)  # in-plane nearest (a) and diagonal (sqrt(2) a) neighbors
square = graph.clusters_from_template([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
triangle = square[:, [0, 1, 2]]
pairs1 = graph.clusters_from_template([[0, 0, 0], [1, 0, 0]])
n_runs = opts.runs

# --- occupancy
occ = DisorderModel(graph, 2)
sigma = np.array([occ.random_occupancy([0.5, 0.5], 100 + r) for r in range(n_runs)])
if opts.model == "welberry" and opts.case != "random":
    T_occ = 1.0
    value = {"plaquette+": 0.8, "plaquette-": -0.8, "triangle": 0.4}[opts.case]
    J = np.arctanh(value if opts.case.startswith("plaquette") else 2 * value) * kB * T_occ
    clusters = square if opts.case.startswith("plaquette") else triangle
    occ.add_cluster_term(clusters, lambda s: -J * np.prod([2 * x - 1 for x in s]))
    re = ReplicaExchange(occ, [T_occ] * n_runs, seed=1)
    re.initialize(sigma)
    re.run(1, n_thermal=400, flip=1, exchange=False)
    sigma = re.sigma.copy()
alpha1 = np.mean([correlations.cluster_correlation(s, pairs1, A) for s in sigma])
phi = np.mean([correlations.cluster_correlation(s, square, A) for s in sigma])
print(f"occupancy ({opts.model}{'' if opts.model == 'butler' else ', ' + opts.case}): {n_runs} runs, c_A "
      f"{sigma.mean():.3f}, <s s>_10 {alpha1:+.3f}, phi_ijkl {phi:+.3f} ({time.time() - t0:.0f} s)")

# --- displacements, occupancy fixed
hk = np.arange(-4.5, 4.5 + 1 / 32, 1 / 16)
l = np.arange(-2.0, 2.0 + 1 / 4, 1 / 2)
axes = [hk, hk, l]
hkl = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
disp = DisorderModel(graph, 2)
disp.set_free_axes([1, 1, 0])


def measure(s, u):
    u = u - u.mean(axis=0)  # the free translation does not scatter
    return {"I": scattering.nuclear(graph, hkl, s, u, b=b), "u": u.astype(np.float32)}


if opts.model == "welberry":
    T = 1.0
    kT = kB * T
    # nearest and diagonal springs: central nearest-neighbor springs alone have no shear stiffness on a
    # square lattice, so thermal displacements across the bonds would drift
    eps = [[-1 / 16, 0.0], [0.0, 1 / 16]]
    disp.set_springs([0, 1], k_long=[0.5 * (32 / a) ** 2 * kT] * 2, epsilon=[eps, eps])
    re = ReplicaExchange(disp, [T] * n_runs, seed=2)
    re.initialize(sigma)
    res = re.run(opts.snapshots * 20, n_thermal=300, displace=1, sample_interval=20, exchange=False, measure=measure)
    I = res["samples"]["I"].mean(axis=(0, 1))
    u = res["samples"]["u"]  # (n_snap, n_runs, n_sites, 3)
    n_patterns = n_runs * opts.snapshots
else:
    disp.set_springs([0], k_long=1.0, epsilon=[[-0.05, 0.0], [0.0, 0.05]])  # any k at T = 0
    re = ReplicaExchange(disp, [1e-9] * n_runs, seed=3)
    re.initialize(sigma)
    re.step[:] = 0.02 * a  # fixed trial step: the early-stopped state depends on it
    re.run(50, displace=1, exchange=False)
    u = np.array(re.u)[None] - np.array(re.u).mean(axis=1, keepdims=True)[None]
    I = np.mean([scattering.nuclear(graph, hkl, s, uu, b=b) for s, uu in zip(sigma, u[0])], axis=0)
    u = u.astype(np.float32)
    n_patterns = n_runs
msd = [np.mean(u[:, sigma == sp][..., :2] ** 2) for sp in (B, A)]  # per in-plane component
print(f"displacements: in-plane U {names[1]} (B) {msd[B]:.5f}, {names[0]} (A) {msd[A]:.5f} A^2; Q u at most "
      f"{2 * np.pi * 4.5 * np.sqrt(2) / a * np.sqrt(2 * max(msd)):.2f} ({time.time() - t0:.0f} s)")

cif = f"""data_square_{tag}
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {c}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 4/m m m'
_space_group_IT_number 123
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
{names[0]}1 {names[0]} 0 0 0 0.5 {2 * msd[A] / 3:.6g}
{names[1]}1 {names[1]} 0 0 0 0.5 {2 * msd[B] / 3:.6g}
loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_12
_atom_site_aniso_U_13
_atom_site_aniso_U_23
{names[0]}1 {msd[A]:.6g} {msd[A]:.6g} 0 0 0 0
{names[1]}1 {msd[B]:.6g} {msd[B]:.6g} 0 0 0 0
"""
(out / "square.cif").write_text(cif)
structure = Structure.from_crystal(Crystal.from_cif(str(out / "square.cif")))
write_volume(out / "size_effect.nxs", I, axes, structure, n_patterns, rng, raw=opts.raw)
np.savez_compressed(out / "truth.npz", sigma=sigma, u=u, r=graph.r, a=a, c=c, N=N, Nz=Nz, b=b,
                    species=np.array([names[1], names[0]]), I=I, hkl=hkl, model=opts.model, case=opts.case)
print(f"wrote {out}: {len(hkl)} points, mean {np.nanmean(I):.3g} ({time.time() - t0:.0f} s)")
