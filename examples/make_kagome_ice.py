"""
Synthetic known-answer data for the magnetic channel: kagome spin ice.

Ising moments of 10 muB on decoupled kagome layers (P6/mmm, a = 6 A,
c = 6 A, Ho at 3f), each along its local in-plane axis joining the centers
of the two triangles that share the site, with the kagome ice rule of two
in and one out or one in and two out on every triangle (the [111] kagome
layers of spin ice). The nearest-neighbor model has an extensive ground-
state degeneracy and pinch points in the diffuse scattering, the 2-D
analogue of spin ice.

The configurations come from discord-tools (``DisorderModel`` on the
triangles, single flips, annealed through T = 5, 2, 1, 0.5 K with an ice-rule
cost of 2 meV per defect), 24 x 24 x 8 cells, ``--chains`` independent chains
x 8 samples. Layers do not interact, so the scattering is rods along l
(modulated only by the Ho3+ form factor).

The volume is on (h, k, l) with steps of 1/8 rlu in h and k over [-6, 6]
and 1/4 rlu in l over [-2, 2], diffuse only, with 3% noise, symmetrized
over 6/mmm (unless ``--raw``). The CIF is Ho fully occupied.

Writes into ``$DIFFUSE_DATA_ROOT/kagome_synthetic`` (default
``~/git/discordant-parsimony/local_data``): ``kagome_ice.nxs``,
``kagome.cif``, and ``truth.npz`` (configurations, local axes, positions).

Usage: python make_kagome_ice.py [--chains 40] [--hmax 6] [--raw]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from discord.material import Crystal as DTCrystal
from discord.disorder import DisorderModel, ReplicaExchange, SiteGraph, scattering
from rmc_discord.crystal.structure import Crystal
from rmc_discord.crystal.tables import magnetic_form_factor
from rmc_discord.pairs import Structure
from synthetic_utils import write_volume

parser = argparse.ArgumentParser(description="Synthetic kagome-ice volume.")
parser.add_argument("--chains", type=int, default=40, help="independent chains averaged, default 40")
parser.add_argument("--hmax", type=float, default=6.0, help="h, k range [-hmax, hmax], default 6")
parser.add_argument("--raw", action="store_true", help="do not symmetrize over 6/mmm")
opts = parser.parse_args()

a, c = 6.0, 6.0
N, Nz = 24, 8
n_chains, n_samples = opts.chains, 8
moment = 10.0
root = Path(os.environ.get("DIFFUSE_DATA_ROOT", Path.home() / "git/discordant-parsimony/local_data"))
out = root / "kagome_synthetic"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

cif = f"""data_kagome_ice
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {c}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_space_group_name_H-M_alt 'P 6/m m m'
_space_group_IT_number 191
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ho1 Ho3+ 0.5 0 0 1 0.003
"""
(out / "kagome.cif").write_text(cif)
structure = Structure.from_crystal(Crystal.from_cif(str(out / "kagome.cif")))

t0 = time.time()
crystal = DTCrystal([a, a, c, 90, 90, 120], "P 6/m m m", [["Ho", 0.5, 0.0, 0.0]], (N, N, Nz))
graph = SiteGraph(crystal, d_cut=0.55 * a)  # in-plane nearest neighbors (a / 2); layers 6 A apart
triangles = graph.cliques([0], 3)
color, axis = graph.ice_gauge(triangles)
model = DisorderModel(graph, 2)
model.add_cluster_term(triangles, lambda s: 2.0 * (sum(s) - 1.5) ** 2)  # 0 or 3 in: +2 meV

hk = np.arange(-opts.hmax, opts.hmax + 1 / 16, 1 / 8)
l = np.arange(-2.0, 2.0 + 1 / 8, 1 / 4)
axes = [hk, hk, l]
hkl = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
form = magnetic_form_factor("Ho3+", np.linalg.norm(structure.Q(hkl), axis=1))


def measure(sig, u):
    return {"I": scattering.magnetic(graph, hkl, (2 * sig - 1)[:, None] * axis * moment, form=form)}


BATCH = 10  # chains per batch: every sample's intensity is kept in memory during a run
total, sigmas = 0.0, []
for b0 in range(0, n_chains, BATCH):
    nb = min(BATCH, n_chains - b0)
    sig = np.array([model.random_occupancy([0.5, 0.5], 100 + b0 + r) for r in range(nb)])
    for stage, T in enumerate((5.0, 2.0, 1.0)):  # anneal into the ice manifold (beta is set per instance)
        re = ReplicaExchange(model, [T] * nb, seed=1000 * (stage + 1) + b0)
        re.initialize(sig)
        re.run(1, n_thermal=200, flip=1, exchange=False)
        sig = re.sigma.copy()
    re = ReplicaExchange(model, [0.5] * nb, seed=1 + b0)
    re.initialize(sig)
    res = re.run(n_samples * 5, n_thermal=200, sample_interval=5, measure=measure, exchange=False, flip=1)
    total = total + res["samples"]["I"].sum(axis=(0, 1))
    sigmas.append(re.sigma.copy())
    del res
    print(f"  chains {b0 + nb}/{n_chains} ({time.time() - t0:.0f} s)", flush=True)
sigma = np.concatenate(sigmas)
I = total / (n_chains * n_samples)
n_in = np.array([np.where(color == 0, s[triangles].sum(1), 3 - s[triangles].sum(1)) for s in sigma])
print(f"truth: {n_chains} x {n_samples} samples, ice-rule triangles {np.mean((n_in == 1) | (n_in == 2)):.4f} "
      f"({time.time() - t0:.0f} s)")

write_volume(out / "kagome_ice.nxs", I, axes, structure, n_chains * n_samples, rng, raw=opts.raw)
np.savez_compressed(out / "truth.npz", sigma=sigma, axis=axis, r=graph.r, triangles=triangles, color=color,
                    moment=moment, a=a, c=c, N=N, Nz=Nz, I=I, hkl=hkl)
print(f"wrote {out}: {len(hkl)} points, mean {np.nanmean(I):.3g} ({time.time() - t0:.0f} s)")
