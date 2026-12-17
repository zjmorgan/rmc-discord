"""Bixbyite: is the anisotropic magnetic bond network needed? A 2 x 2 test on the 6 K - 300 K difference.

The cations of bixbyite (Ia-3) lie close to an fcc lattice of edge a/2: 8b at (0, 0, 0) and 24d at (0, 1/4, z) with
z = 0.2913 instead of the ideal 1/4. The distortion splits the fcc shells into Ia-3 orbits of different bond length
and angle. Two independent changes to the paper model (bixbyite_figure.py, same data, mask, split and background):

- positions: real (CIF) or ideal (24d at z = 1/4, every cation coordinate rounded to a multiple of 1/4). Tests
  whether the data resolve the cation geometry; every orbit keeps its own coefficient.
- correlations: free (one per Ia-3 orbit) or fcc-tied (one per m-3m orbit of the ideal fcc pair vector, keyed by
  its sorted absolute components in units of a/4). Tests whether bonds that an undistorted fcc lattice would make
  equivalent need different <S_i . S_j>.

    PYTHONPATH=src:examples python examples/bixbyite_network.py [--r 18] [--only real-free,real-fcc,...]

Writes results/bixbyite_network_<r>A.npz (held-out chi2, parameter counts, the (h,k,0) calculated plane of every
variant for a misfit panel) and prints the table.
"""

import argparse
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from rmc_discord.crystal.structure import Crystal
from rmc_discord.pairs import Structure
from rmc_discord.pairs.constraints import parameterize
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.workflow import ModelSpec, PairModel

from bixbyite_figure import BRAGG_RADIUS, HELD_OUT, MOMENTS, OUT, OUTLIER, Q_RANGE, ROOT, load, setup

Z_REAL = r"0\.29128(?:\(4\)|0)"  # 24d z in the CIF (atom loop and the later block)


def ideal_structure():
    """The structure with 24d at z = 1/4 (CIF copy in a temporary file; the original is not touched)."""
    text = (ROOT / "bixbyite.cif").read_text()
    new, n = re.subn(Z_REAL, "0.25", text)
    assert n >= 2, "24d z not found"
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as f:
        f.write(new)
    return Structure.from_crystal(Crystal.from_cif(f.name)), n


def fcc_rows(block):
    """Homogeneous rows c_a - c_b = 0 tying the spin columns of one ideal-fcc (m-3m) orbit."""
    orbits, sites, cols = block.orbits, block.sites, block.columns
    reps = orbits.representatives()[cols]
    quarter = lambda x: np.round(4 * x) / 4
    d = orbits.R[reps] + quarter(sites.x[orbits.j[reps]]) - quarter(sites.x[orbits.i[reps]])
    keys = [tuple(sorted(np.abs(np.rint(4 * v)).astype(int))) for v in d]
    rows = []
    for key in set(keys):
        members = [k for k, kk in enumerate(keys) if kk == key]
        for m in members[1:]:
            r = np.zeros(len(cols))
            r[members[0]], r[m] = 1.0, -1.0
            rows.append(r)
    return np.array(rows), len(set(keys))


def tie_fcc(model):
    block = next(b for b in model.blocks if b.name == "spin")
    new, n_shells = fcc_rows(block)
    rows = new if block.rows is None or not len(block.rows) else np.vstack([np.asarray(block.rows), new])
    par = parameterize(block.n, block.fixed, rows)
    block.rows = rows
    block.raw = (block.rows, block.fixed, par)
    block.parameterization = block.finish(par)
    return n_shells


def main(r_max, only):
    _, real, ions = setup()
    ideal, n_sub = ideal_structure()
    print(f"ideal structure: 24d z -> 1/4 ({n_sub} CIF entries)", flush=True)
    v6, v300 = load("006K"), load("300K")
    diff = v6 - v300
    obs = from_volume(diff, real, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, bragg_reference=v300,
                      q_range=Q_RANGE, merge="first", held_out=HELD_OUT, seed=0)  # same bins and split for all
    print(f"{len(obs)} merged bins ({obs.held.sum()} held out)", flush=True)
    c = v6.centers
    ip = np.argmin(np.abs(c[2]))
    H, K = np.meshgrid(c[0], c[1], indexing="ij")
    h = np.stack([H.ravel(), K.ravel(), np.full(H.size, c[2][ip])], 1) @ v6.W.T

    out = dict(h=c[0], k=c[1], obs_diff=diff.signal[:, :, ip], r_max=r_max)
    rows = []
    for name in only:
        pos, corr = name.split("-")
        structure = real if pos == "real" else ideal
        t = time.time()
        spec = ModelSpec(active=[], r_max=r_max, magnetic="isotropic", magnetic_sites=["Fe1", "Fe2"], ions=ions,
                         moments=MOMENTS, difference=True)
        model = PairModel(structure, spec)
        free0 = model.n_free
        shells = tie_fcc(model) if corr == "fcc" else None
        result = model.fit(obs, background="radial", spacing=0.9, ridge=1e-6)
        out[f"calc_{name}"] = model.predict(result, h, widths=v6.widths, projection=v6.W).reshape(H.shape)
        out[f"chi2_test_{name}"], out[f"chi2_train_{name}"] = result.chi2_test, result.chi2_train
        out[f"n_free_{name}"] = model.n_free
        rows.append((name, model.n_coefficients, free0, model.n_free, result.chi2_train, result.chi2_test))
        print(f"{name:10s} orbits {model.n_coefficients}, free {free0} -> {model.n_free}"
              f"{f' ({shells} fcc shells)' if shells else ''}; chi2/N train {result.chi2_train:.4f}, "
              f"held-out {result.chi2_test:.4f} ({time.time() - t:.0f} s)", flush=True)

    path = OUT / f"bixbyite_network_{r_max:g}A.npz"
    np.savez_compressed(path, **out)
    print(f"\n{'model':10s} {'orbits':>6s} {'free':>6s} {'chi2 train':>10s} {'chi2 held':>10s}")
    for name, n, _, f, tr, te in rows:
        print(f"{name:10s} {n:6d} {f:6d} {tr:10.4f} {te:10.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--r", type=float, default=18.0)
    p.add_argument("--only", default="real-free,real-fcc,ideal-free,ideal-fcc")
    a = p.parse_args()
    main(a.r, a.only.split(","))
