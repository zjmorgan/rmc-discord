"""Ba3Co2O6(CO3)0.7 paper figure: carbonate correlations along the channels (CORELLI, 50 K).

Two stages, so the plot can be tuned without refitting:

    python examples/co3_figure.py fit  [--models chain,chain+plane] [--cells 10]
    python examples/co3_figure.py plot [--model chain]

The partially occupied carbonate groups (C1 + 3 O7 at z = 1/2, C2 + 3 O8 at
z = +/-0.187) sit in channels along c and are rigid units found from the
occupancies; their within-unit covariances are fixed by the average structure
and set the absolute scale. The diffuse sheets at l = 0.8, 2.8, 4.8 are sharp
along l and broad in-plane: the units order along each channel over many cells
while neighbouring channels are uncorrelated. The ``chain`` model therefore
keeps only the pairs within one channel (a cylinder of CHAIN_RADIUS) out to
``cells`` lattice constants along c, with every inter-channel correlation
zero; ``chain+plane`` adds all pairs within R_PLANE (neighbouring channels)
for comparison by held-out chi^2. The data are symmetrized to 6/mmm while the
structure is P-6, so the model is averaged over the extra mirror.
"""

import argparse
import time
from pathlib import Path

import numpy as np

import figstyle

from rmc_discord.crystal.cif import read_cif
from rmc_discord.crystal.structure import Crystal
from rmc_discord.data import volume as vol
from rmc_discord.pairs import Structure
from rmc_discord.pairs.sampling import from_volume
from rmc_discord.pairs.constraints import parameterize
from rmc_discord.pairs.twins import operator_weights
from rmc_discord.pairs.workflow import Block, ModelSpec, PairModel

ROOT = Path.home() / "git/discordant-parsimony/local_data/Ba3Co2O6_CO3_0p7_50K"
OUT = Path("results")
EXTRA = ("y, x, z",)  # data symmetrized to 6/mmm, structure is P-6 (6/m)
CARBONATE = ("C1", "C2", "O7", "O8")
X_CIF, X = 0.6, 0.7  # carbonate content of the CIF and of the sample
BRAGG_RADIUS = 0.2  # 1/A
OUTLIER = None  # Tukey fence within each Bragg sphere (adaptive punch, as in RMC); None: the whole sphere
HELD_OUT = 0.5
KNOTS = 0.25  # 1/A, knot spacing of the radial background
RING_DILATE = 3  # shells (0.01 1/A) added on each side of a ring: the can rings are broad
Q_MIN = 0.6  # 1/A, the direct-beam region over-subtracts (empty-can subtraction only)
SAT_RADIUS = 0.0  # 1/A: punch the sqrt3 x sqrt3 satellites (h, k = n+1/3 or n+2/3, h-k integer; |l| = 0.8 mod 2)
SAT_L = 0.8  # sheets at |l| = 0.8, 2.8, 4.8
LR_OBSERVED = False  # satellites only at the observed |l| = 0.8 mod 2 (empirical) instead of every l = +-0.2 mod 1
ENV_XI = 0.0  # A: envelope test (short-range pattern x satellite lattice); 0 = off
NEIGHBOURS = ["Ba1", "Ba2", "Ba3"]  # host sites lining the channel (3.3-4.0 A from C), displaced by the carbonate occupancy
SMOOTH = 0.0  # smoothness weight lambda of the pair model under the Bragg punch (0: off)
SMOOTH_LENGTH = BRAGG_RADIUS  # 1/A, sets the units of lambda
SMOOTH_DELTA = 0.4 * BRAGG_RADIUS  # 1/A, central-difference step
DISP = False  # displacement-displacement channel <u u> of the carbonate (same range and direction as the size effect)
PAPER = "ell30_10c_size_s30_b0.2t1.5"  # the paper model: occupancy (30 A in-plane) + size effect to 30 A, adaptive punch
SIZE_CHAIN = False  # size effect only along one channel (CHAIN_RADIUS cylinder, SIZE_R or the full length); occupancy keeps the full range
FREE_DIR = False  # size effect in any symmetry-allowed direction instead of along c only
SIZE_R = 0.0  # A: range of the carbonate size effect (shorter than the occupancy range); 0 = same
NB_R = 0.0  # A: range of that neighbour size-effect channel (shorter than the occupancy range); 0 = off
LR_XI = 0.0  # A: long-range sqrt3 x sqrt3 term (Gaussian satellites of coherence length LR_XI); 0 = off
UNITS = {"U1": ("C1", "O7", 0.5), "U2": ("C2", "O8", 0.187), "U3": ("C2", "O8", 0.813)}  # carbonate units by height
CHAIN_RADIUS = 3.0  # A: one channel (the neighbouring channels are a / sqrt(3) = 5.6 A away)
R_PLANE = 12.0  # A, all pairs of the chain+plane model
CELLS = 10  # lattice constants along c
SIZE = False  # size-effect channel
SUBTRACT = 0.0  # scale of the empty-can background (~10% of the sample); otherwise the radial background absorbs it
PLANES_L = (0.8, 2.8)  # in-plane sheets
TAG = f"_b{BRAGG_RADIUS:g}"
npz_path = lambda model, cells, size=SIZE, ridge=0.0, sub=SUBTRACT: OUT / (
    f"co3_fit_{model}_{cells:g}c{'_size' if size else ''}{f'_r{ridge:g}' if ridge else ''}"
    f"{f'_bkg{sub:g}' if sub else ''}{f'_sat{SAT_RADIUS:g}' if SAT_RADIUS else ''}{f'_lr{LR_XI:g}' if LR_XI else ''}{'obs' if LR_XI and LR_OBSERVED else ''}{f'_env{ENV_XI:g}' if ENV_XI else ''}{f'_nb{NB_R:g}' if NB_R else ''}{f'_s{SIZE_R:g}' if size and SIZE_R else ''}{'_free' if size and FREE_DIR else ''}{'_chain' if size and SIZE_CHAIN else ''}{'_disp' if DISP else ''}{f'_sm{SMOOTH:g}' if SMOOTH else ''}{TAG}.npz")


def load(subtract=None):
    subtract = SUBTRACT if subtract is None else subtract
    f = lambda t: next(ROOT.glob(f"*6_mmm_{t}.nxs"))
    sample = vol.load(f("data")) / vol.load(f("norm"))
    if not subtract:
        return sample
    out = sample - (vol.load(f("bkg_data")) / vol.load(f("bkg_norm"))) * float(subtract)
    empty = ~(np.isfinite(sample.signal) & (sample.variance > 0))  # zero-count sample bins (variance 0) stay out:
    out.signal[empty], out.variance[empty] = np.nan, np.nan  # subtracted, they would read -background with its tiny error
    # aluminium rings, found in the unsubtracted sample: the can's rings are stronger than what reaches them through
    # the sample, so subtracted they turn negative, which the ring finder (positive excess) would miss
    from rmc_discord.pairs.selection import powder_ring_mask

    index = np.argwhere(~empty)
    h = sample.hkl(index)
    Q = ring_q(sample, h)
    ring, _ = powder_ring_mask(Q, sample.signal[~empty], dilate=RING_DILATE)
    out.signal[tuple(index[ring].T)] = np.nan
    out.variance[tuple(index[ring].T)] = np.nan
    print(f"{ring.sum()} ring bins masked from the unsubtracted sample", flush=True)
    return out


def satellite_mask(h, structure, radius):
    """Bins within ``radius`` (1/A) of the sqrt3 x sqrt3 satellites at (n+t, m+t, +-SAT_L + 2p), t = 1/3, 2/3."""

    best = np.full(len(h), np.inf)
    for t in (1 / 3, 2 / 3):
        hk = np.rint(h[:, :2] - t) + t
        for sgn in (1, -1):
            l0 = sgn * SAT_L
            ls = np.rint((h[:, 2] - l0) / 2) * 2 + l0
            d = h - np.column_stack([hk, ls])
            best = np.minimum(best, np.linalg.norm(structure.Q(d), axis=1))
    return best < radius


def satellite_profile(structure, hp, widths, projection, xi):
    """Sum of bin-averaged Gaussians (width 1/xi, 1/A) at the satellites (LR_OBSERVED: |l| = 0.8 mod 2 only)."""
    from scipy.special import erf

    sig = 1.0 / xi
    P = np.eye(3) if projection is None else np.asarray(projection, float)
    w = np.zeros(3) if widths is None else np.asarray(widths, float)
    E = np.array([structure.Q(P[:, a] * max(w[a], 1e-9)) for a in range(3)])  # bin edge vectors (1/A)
    L = np.linalg.norm(E, axis=1)
    e = E / L[:, None]
    best = np.zeros(len(hp))
    for t in (1 / 3, 2 / 3):
        hk = np.rint(hp[:, :2] - t) + t
        for r in ((0.8, -0.8) if LR_OBSERVED else (0.2, 0.8)):
            ls = (np.rint((hp[:, 2] - r) / 2) * 2 + r) if LR_OBSERVED else (np.rint(hp[:, 2] - r) + r)
            d = structure.Q(hp - np.column_stack([hk, ls]))  # (m, 3)
            val = np.ones(len(hp))
            for a in range(3):
                x = d @ e[a]
                if w[a] > 0:
                    val *= (erf((x + L[a] / 2) / (np.sqrt(2) * sig)) - erf((x - L[a] / 2) / (np.sqrt(2) * sig))) / (2 * L[a])
                else:
                    val *= np.exp(-0.5 * (x / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
            best += val
    return best


def envelope_block(structure, base, base_result, xi):
    """One column: the fitted short-range pattern (no background) times the satellite lattice S(Q).

    Tests whether the spots are the short-range clusters repeated coherently on the sqrt3 x sqrt3
    superlattice: I = I_short(Q) [1 + s S(Q)], with the short-range part refitted jointly.
    """

    def design(h, widths, projection, operators):
        h = np.asarray(h, float).reshape(-1, 3)
        out = np.empty((len(h), 1))
        for i in range(0, len(h), 50000):
            hh = h[i:i + 50000]
            short = base_result.refinement.predict(base.design(hh, widths, projection), None)
            out[i:i + 50000, 0] = short * satellite_profile(structure, hh, widths, projection, xi) * 1e-2
        return out

    return Block("envelope", 1, parameterize(1), design, None, None, "orbit", report=False)


def satellite_block(structure, xi):
    """Long-range sqrt3 x sqrt3 order of the carbonate units, model-free in the unit amplitudes.

    I(Q) = sum_{u,u'} M_{uu'} F_u(Q) F_u'(Q)^* S(Q), M a free Hermitian 3 x 3 matrix (the long-range
    correlation of the three units of a channel: z = 0.187, 0.5, 0.813), S a sum of Gaussians of width
    1/xi at the satellites (n+t, m+t, p +- 0.2), t = 1/3, 2/3, averaged exactly over the (orthogonal) bin.
    Columns: 3 diagonal |F_u|^2, 3 Re and 3 Im of the cross terms; averaged over the data operators.
    """
    from scipy.special import erf

    S = structure.sites()
    units = []
    for name, (cl, ol, z) in UNITS.items():
        idx = [i for i, l in enumerate(S.label) if l in (cl, ol) and abs(S.x[i][2] - z) < 0.02]
        units.append(np.array(idx))
    sig = 1.0 / xi
    pairs = [(0, 1), (0, 2), (1, 2)]
    n_col = 3 + 2 * len(pairs)

    def F(hp):
        Q2 = np.sum(structure.Q(hp) ** 2, axis=1)
        out = []
        for idx in units:
            ph = 2 * np.pi * hp @ np.asarray(S.x)[idx].T  # (m, n_atoms)
            amp = np.asarray(S.b)[idx] * np.asarray(S.occupancy)[idx] * np.exp(-0.5 * Q2[:, None] * np.asarray(S.U)[idx][:, 0, 0])
            out.append(np.sum(amp * np.exp(1j * ph), axis=1))
        return np.array(out)  # (3, m)

    profile = lambda hp, widths, projection: satellite_profile(structure, hp, widths, projection, xi)

    def design(h, widths, projection, operators):
        h = np.asarray(h, float).reshape(-1, 3)
        out = np.zeros((len(h), n_col))
        for W, frac in zip(*operator_weights(operators)):
            hp = h @ W
            f = F(hp)
            prof = profile(hp, widths, projection)
            cols = [np.abs(f[u]) ** 2 for u in range(3)]
            cols += [2 * np.real(f[u] * np.conj(f[v])) for u, v in pairs]
            cols += [2 * np.imag(f[u] * np.conj(f[v])) for u, v in pairs]
            out += frac * np.column_stack(cols) * prof[:, None]
        return out * 1e-3  # column scale near the pair columns'

    return Block("satellites", n_col, parameterize(n_col), design, None, None, "orbit", report=False)


def ring_q(volume, h):
    """|Q| (1/A) of Miller indices on the volume's hexagonal lattice."""

    a, c = volume.lattice[0], volume.lattice[2]
    hh, kk, ll = h.T
    return 2 * np.pi * np.sqrt(4 / 3 * (hh**2 + kk**2 + hh * kk) / a**2 + ll**2 / c**2)


def setup(volume):
    cif = read_cif(next(ROOT.glob("*.cif")))
    crystal = Crystal(volume.lattice[:3] + (90, 90, 120), cif.space_group, cif.sites, operators=cif.operators,
                      number=cif.number)
    crystal = crystal.with_occupancies({s.label: min(1.0, s.occupancy * X / X_CIF) for s in crystal.asymmetric
                                        if s.label in CARBONATE})
    return Structure.from_crystal(crystal)


def spec(model, cells, size):
    c = 9.518
    chain = ((0, 0, 1), CHAIN_RADIUS, cells * c)
    if model.startswith("ell"):  # ellipsoid: in-plane reach R (A) and the chain length along c, e.g. "ell20"
        R = float(model[3:])
        return ModelSpec(r_max=(R, R, cells * c), axis=(0, 0, 1) if (size or DISP) and not FREE_DIR else None, extra=EXTRA, size_effect=size,
                         displacement=DISP,
                         neighbours=NEIGHBOURS if NB_R else None, neighbour_r_max=NB_R or None,
                         size_r_max=None if SIZE_CHAIN else SIZE_R or None,
                         size_cylinder=((0, 0, 1), CHAIN_RADIUS, SIZE_R or cells * c) if SIZE_CHAIN else None)
    r_max = CHAIN_RADIUS if model == "chain" else R_PLANE
    return ModelSpec(r_max=r_max, cylinder=chain, axis=(0, 0, 1), extra=EXTRA, size_effect=size)


def fit(models, cells_values, size, ridges=(0.0,), subtract=None):
    t0 = time.time()
    subtract = SUBTRACT if subtract is None else subtract
    v = load(subtract)
    structure = setup(v)
    obs = from_volume(v, structure, bragg_radius=BRAGG_RADIUS, bragg_outlier=OUTLIER, rings=True, q_range=(Q_MIN if subtract else 0.0, np.inf),
                      merge="first", extra=EXTRA, held_out=HELD_OUT, seed=0)
    if SAT_RADIUS:
        sat = satellite_mask(obs.h, structure, SAT_RADIUS)
        obs = obs.select(~sat)
        print(f"{sat.sum()} bins near the sqrt3 x sqrt3 satellites removed", flush=True)
    print(f"{obs.info['bins']} measured bins, {obs.info['bragg']} near Bragg, {obs.info['rings']} on rings "
          f"-> {len(obs)} merged ({obs.held.sum()} held out); {time.time() - t0:.0f} s", flush=True)

    pen = None
    if SMOOTH:  # pseudo-observations Laplacian(pair model) = 0 at the independent Bragg-punched bins
        from rmc_discord.pairs.selection import canonical, laue_operators

        hm = obs.info["masked"]["bragg"]
        hm = np.unique(canonical(hm, structure, operators=laue_operators(structure, extra=EXTRA)), axis=0)
        sigma_med = np.median(obs.sigma[~obs.held])
        pen = dict(h=hm, delta=SMOOTH_DELTA, sigma=sigma_med / (SMOOTH * SMOOTH_LENGTH**2))
        print(f"{len(hm)} independent Bragg-punched bins for the smoothness rows", flush=True)

    # planes: (h-k, h+k) at the sheets, and (h+k, l) at h-k = 0 (volume axes [1,-1,0], [1,1,0], [0,0,l])
    c = v.centers
    planes = {}
    for L in PLANES_L:
        i = np.argmin(np.abs(c[2] - L))
        A, B = np.meshgrid(c[0], c[1], indexing="ij")
        planes[f"l{L:g}"] = (np.stack([A.ravel(), B.ravel(), np.full(A.size, c[2][i])], 1), A.shape, v.signal[:, :, i])
    i = np.argmin(np.abs(c[0]))
    A, B = np.meshgrid(c[1], c[2], indexing="ij")
    planes["hhl"] = (np.stack([np.full(A.size, c[0][i]), A.ravel(), B.ravel()], 1), A.shape, v.signal[i])

    OUT.mkdir(exist_ok=True)
    for model in models:
        for cells, ridge in [(x, y) for x in cells_values for y in ridges]:
            t = time.time()
            m = PairModel(structure, spec(model, cells, size), blocks=[satellite_block(structure, LR_XI)] if LR_XI else ())
            result = m.fit(obs, background="radial", spacing=KNOTS, ridge=ridge, smooth=pen)
            if ENV_XI:  # second step: the short-range fit sets the envelope, refitted jointly with one satellite scale
                print(f"  short-range only: held-out chi2/N {result.chi2_test:.3f}", flush=True)
                m = PairModel(structure, spec(model, cells, size), blocks=[envelope_block(structure, m, result, ENV_XI)])
                result = m.fit(obs, background="radial", spacing=KNOTS, ridge=ridge)
                k = next(o for b, o in zip(result.blocks, result.offsets) if b.name == "envelope")
                print(f"  envelope scale {result.refinement.c[k]:.4g} +- {result.refinement.esd[k]:.2g}", flush=True)
            print(f"\n{model} {cells:g}c ridge {ridge:g}{' +size' if size else ''}: {m.n_coefficients} coefficients ({m.n_free} free), "
                  f"train chi2/N {result.chi2_train:.3f}, held-out chi2/N {result.chi2_test:.3f} ({time.time() - t:.0f} s)",
                  flush=True)
            save = dict(u=c[0], v=c[1], l=c[2], chi2_train=result.chi2_train, chi2_test=result.chi2_test,
                        n_coefficients=m.n_coefficients)
            for key, (w, shape, o) in planes.items():
                save[f"obs_{key}"] = o
                save[f"calc_{key}"] = m.predict(result, w @ v.W.T, widths=v.widths, projection=v.W).reshape(shape)
            tables = m.tables(result, {s: s for s in CARBONATE})
            for name, table in tables.items():
                save[f"{name.replace(' ', '_')}_r"] = np.asarray(table.r)
                save[f"{name.replace(' ', '_')}_v"] = np.asarray(table.value)
                save[f"{name.replace(' ', '_')}_e"] = np.asarray(table.error)
                save[f"{name.replace(' ', '_')}_lab"] = np.array(table.labels)
            np.savez_compressed(npz_path(model, cells, size, ridge, subtract), **save)
            if LR_XI:
                k = next(o for b, o in zip(result.blocks, result.offsets) if b.name == "satellites")
                print("  satellite M (|F1|2 |F2|2 |F3|2, Re 12 13 23, Im 12 13 23):",
                      np.array2string(result.refinement.c[k:k + 9], precision=3), "+-",
                      np.array2string(result.refinement.esd[k:k + 9], precision=2), flush=True)
            print(f"wrote {npz_path(model, cells, size, ridge, subtract)}", flush=True)


VMAX = {0.8: None, 2.8: None}  # intensity colour limits of the sheets (None: 99th percentile of I_obs)
SHELLS = ((0.0, "same channel", "k", "o"), (9.7, "1st channel shell", "C0", "s"),
          (16.8, "2nd shell", "C3", "^"), (19.4, "3rd shell", "C2", "v"))  # in-plane distance (A) of the channel pairs
U_LIM, V_LIM = 10.0, 17.0  # r.l.u., half-ranges of the sheets along [h,h,0] and [-k,k,0]
Z_MAX = 5.0 * 9.5988  # A, separation range along c in (c) and (e): 5 lattice units
SE_Z_MAX = 30.0  # A, separation range along c in (d)
UNIT_PAIRS = ("C1-C1", "C1-C2", "C2-C1", "C2-C2")  # the C atoms stand for the rigid carbonate units

C_LATTICE = 9.5988  # A
Z_MAX_FIT = 95.0  # A, the same-channel pairs used for the wave fit (the whole 10c chain)
PAIR_TYPES = {0.0: "$nc$ (same site)", 0.31: "$(n+0.31)c$, C1–C2", 0.37: "$(n+0.37)c$, C2–C2",
              0.63: "$(n+0.63)c$, C2–C2", 0.69: "$(n+0.69)c$, C1–C2"}  # offsets along c within the channel


SUBLATTICE = {0.0: (0, 0, 0), 0.63: (0, -2, 2), 0.37: (1, 2, 2), 0.31: (0, -1, 1), 0.69: (1, 1, 1)}
# pair type -> (extra cell offset m, multiple of the phase theta, amplitude index): C1 (U1, z = 1/2) carries phase 0,
# the mirror-related C2 units U2 (z = 0.187) and U3 (z = 0.813) carry -theta and +theta; e.g. U3(n) -> U2(n + 1)
# is (n + 0.37) c apart and goes as cos(2 pi q (n + 1) + 2 theta)


def channel_wave(z, a, frac):
    """Sublattice occupancy waves along a channel: alpha = A_k exp(-z / xi) cos(2 pi q m + phase).

    Every carbonate site of cell m follows one modulation cos(2 pi q m + theta_s) with theta = 0 for C1 and
    -/+theta for the mirror-related C2 units; A_k is the amplitude of the same-site, C1-C2 and C2-C2 pairs.
    Descriptive (fitted to the refined alpha, not part of the refinement). Returns the parameters and a function
    of (z, pair type) for drawing.
    """
    from scipy.optimize import least_squares

    n = np.floor(z / C_LATTICE + 1e-6)

    def wave(p, zz, nn, t):
        q, xi, a0, a1, a2, th = p
        dm, mult, k = SUBLATTICE[t]
        return (a0, a1, a2)[k] * np.exp(-zz / xi) * np.cos(2 * np.pi * q * (nn + dm) + mult * th)

    def model(p):
        out = np.zeros_like(z)
        for t in SUBLATTICE:
            m = np.abs(frac - t) < 0.02
            out[m] = wave(p, z[m], n[m], t)
        return out

    best = None
    for q0 in np.arange(0.1, 0.3, 0.02):
        for th0 in np.radians(np.arange(-180, 180, 30)):
            r = least_squares(lambda p: model(p) - a, [q0, 20, 0.4, 0.5, 0.8, th0],
                              bounds=([0, 2, -3, -3, -3, -np.pi], [1, 500, 3, 3, 3, np.pi]))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x.copy()
    if p[3] < 0:  # same curves with a positive C1-C2 amplitude: theta -> theta + pi flips only the odd multiples
        p[3], p[5] = -p[3], (p[5] + 2 * np.pi) % (2 * np.pi) - np.pi
    r2 = 1 - np.sum((model(p) - a) ** 2) / np.sum(a**2)
    curve = lambda zz, t: wave(p, zz, zz / C_LATTICE - t, t)  # smooth in z, equal to the model at (n + t) c
    return dict(q=p[0], xi=p[1], theta=np.degrees(p[5]), r2=r2), curve


A_LATTICE = 9.6789  # A
IN_PLANE_MAX = 3.1 * 9.6789  # A: out to 3 a


def inplane_series(f, var):
    """Unit (C1-C1 = C2-C2) occupancy correlations between channels at the same height, against the distance."""

    r, v, e, lab = f["occupancy_r"], f["occupancy_v"], f["occupancy_e"], f["occupancy_lab"]
    rp = np.linalg.norm(r[:, :2], axis=1)
    k = np.isin(lab, ("C1-C1", "C2-C2")) & (np.abs(r[:, 2]) < 0.01) & (rp > 0.1) & (rp <= IN_PLANE_MAX + 0.1)
    d = np.round(rp[k], 1)
    u = np.unique(d)
    return u, np.array([v[k][d == x].mean() for x in u]) / var, np.array([e[k][d == x].mean() for x in u]) / var


def sublattice_same(distance):
    """Whether channels this far apart lie on the same sublattice of the sqrt3 x sqrt3 superlattice."""

    for i in range(-6, 7):  # channel lattice vectors i a + j b with i + j = 0 mod 3 join the same sublattice
        for j in range(-6, 7):
            if abs(A_LATTICE * np.sqrt(i * i + j * j - i * j) - distance) < 0.15:
                return (i + j) % 3 == 0
    return False


def channel_series(f, name, shell, z_max, norm=1.0):
    """Unit (C-C) correlations at in-plane distance ``shell`` against the separation along c (z >= 0)."""

    r, v, e, lab = f[f"{name}_r"], f[f"{name}_v"], f[f"{name}_e"], f[f"{name}_lab"]
    rp = np.linalg.norm(r[:, :2], axis=1)
    k = np.isin(lab, UNIT_PAIRS) & (np.abs(rp - shell) < 0.15) & (r[:, 2] > -0.01) & (r[:, 2] <= z_max + 0.01)
    z = np.round(r[k, 2], 2)
    zz = np.unique(z)
    val = np.array([v[k][z == x].mean() for x in zz]) / norm
    err = np.array([e[k][z == x].mean() for x in zz]) / norm
    return zz, val, err


def plot(tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import AutoMinorLocator, ScalarFormatter

    f = np.load(OUT / f"co3_fit_{tag}.npz", allow_pickle=True)
    c_occ = min(1.0, 0.817)  # carbonate occupancy of the model (X / X_CIF scaled)
    var = c_occ * (1 - c_occ)
    u, v = f["u"], f["v"]
    U, V = np.meshgrid(u, v, indexing="ij")
    box = dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=1.0)

    figstyle.apply(18)
    fig = plt.figure(figsize=(18, 9.5))
    width = 0.24
    for i, L in enumerate(PLANES_L):  # (a), (b): calculated h < 0, observed h > 0 (6/mmm data: the halves are equivalent)
        ax = fig.add_axes([0.05 + i * 0.33, 0.56, width, 0.41])
        o, c = f[f"obs_l{L:g}"], f[f"calc_l{L:g}"]
        c = np.where(np.isfinite(o) | np.isfinite(o[::-1]), c, np.nan)  # no model where there are no data
        view = (U >= 0) & (U <= U_LIM) & (np.abs(V) <= V_LIM)
        vmax = VMAX.get(L) or np.nanpercentile(o[view], 99)
        norm = Normalize(0, vmax, clip=True)
        im = ax.pcolormesh(U, V, np.where(U < 0, c, o), norm=norm, cmap="viridis", shading="nearest", rasterized=True)
        ax.axvline(0, color="w", lw=0.8, ls="--")
        ax.set(xlim=(-U_LIM, U_LIM), ylim=(-V_LIM, V_LIM), xlabel="$[h,h,0]$ (r.l.u.)", ylabel="$[-k,k,0]$ (r.l.u.)")
        if i:
            ax.set_ylabel("")  # shared with (a)
        ax.set_aspect(1 / np.sqrt(3))  # |[1,1,0]*| = sqrt(3) |[-1,1,0]*| on the hexagonal lattice
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.text(0.03, 0.985, r"$I_\mathrm{calc}$", transform=ax.transAxes, ha="left", va="top", fontsize="medium", bbox=box)
        ax.text(0.97, 0.985, r"$I_\mathrm{obs}$", transform=ax.transAxes, ha="right", va="top", fontsize="medium", bbox=box)
        ax.text(0.97, 0.015, f"$l = {L:g}$", transform=ax.transAxes, ha="right", va="bottom", fontsize="medium", bbox=box)
        ax.text(-0.25, 1.01, "(" + "ab"[i] + ")", transform=ax.transAxes, ha="left", va="bottom", fontsize="large")
        pos = ax.get_position()
        cb = fig.colorbar(im, cax=fig.add_axes([pos.x1 + 0.006, pos.y0, 0.007, pos.height]),
                          label="Intensity, $I$ (arb. unit)")
        cb.formatter = ScalarFormatter(useMathText=True)
        cb.formatter.set_powerlimits((-2, 2))
        cb.update_ticks()
        cb.ax.yaxis.set_minor_locator(AutoMinorLocator())

    # (c) occupancy correlations along one channel, by pair type: (n + fraction) c apart, one damped wave
    ax = fig.add_axes([0.765, 0.56, 0.225, 0.41])
    ax.axhline(0, color="k", lw=0.6)
    z, a, e = channel_series(f, "occupancy", 0.0, Z_MAX_FIT, var)
    keep = z > 0.01  # the self term (alpha = 1) is fixed
    z, a, e = z[keep], a[keep], e[keep]
    frac = np.round((z / C_LATTICE) % 1, 2) % 1
    par, curve = channel_wave(z, a, frac)
    print(f"same-channel occupancy waves: q = {par['q']:.3f} c* (period {C_LATTICE / par['q']:.1f} A), "
          f"xi = {par['xi']:.0f} A, C2 phase = +-{abs(par['theta']):.0f} deg, R2 = {par['r2']:.2f}")
    for (t, label), color, marker in zip(PAIR_TYPES.items(), ("k", "C0", "C1", "C3", "C2"), "osD^v"):
        m = (np.abs(frac - t) < 0.02) & (z <= Z_MAX + 0.01)
        if not m.any():
            continue
        ax.errorbar(z[m] / C_LATTICE, a[m], e[m], fmt=marker, ms=8, mew=0, elinewidth=1.6, color=color, capsize=0, label=label,
                    zorder=3)
        zt = np.linspace((t or 1.0) * C_LATTICE, Z_MAX, 400)  # from the first pair of this type
        ax.plot(zt / C_LATTICE, curve(zt, t), color=color, lw=0.7, alpha=0.7, zorder=2)
    ax.set(xlim=(0, Z_MAX / C_LATTICE), xlabel=r"separation along $c$, $\Delta z$ (l.u.)",
           ylabel=r"$\alpha = \langle\delta_i\delta_j\rangle / c(1-c)$")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(ncol=3, loc="upper right", bbox_to_anchor=(1.0, -0.2), handletextpad=0.3, columnspacing=0.8)  # below the x label
    ax.text(0.03, 0.03, rf"$q = {par['q']:.3f}\,c^*$, $\xi = {par['xi'] / C_LATTICE:.1f}$ l.u., $\theta_\mathrm{{C2}} = \pm{abs(par['theta']):.0f}^\circ$",
            transform=ax.transAxes, fontsize="small")
    ax.text(-0.19, 1.01, "(c)", transform=ax.transAxes, ha="left", va="bottom", fontsize="large")
    # (d) neighbouring channels at the same height against the in-plane distance, with the sqrt3 x sqrt3
    # three-sublattice pattern (+1 on the same sublattice, -1/2 on the others) scaled to the refined values
    ax = fig.add_axes([0.06, 0.07, 0.38, 0.27])
    ax.axhline(0, color="k", lw=0.6)
    d, al, er = inplane_series(f, var)
    ax.errorbar(d / A_LATTICE, al, er, fmt="o", ms=8, mew=0, elinewidth=1.6, color="k", capsize=0, label="refined", zorder=3)
    ideal = np.array([1.0 if sublattice_same(x) else -0.5 for x in d])
    scale = (ideal @ al) / (ideal @ ideal)
    ax.plot(d / A_LATTICE, scale * ideal, "s", mfc="none", mec="C3", ms=11, mew=1.6, label=r"$\sqrt{3}\times\sqrt{3}$ pattern", zorder=2)
    ax.set(xlim=(0, IN_PLANE_MAX / A_LATTICE), xlabel="in-plane distance (l.u.)", ylabel=r"$\alpha(\Delta z = 0)$")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_ylim(top=1.9 * max(np.max(al), np.max(scale * ideal)))
    ax.legend(fontsize="small", loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    ax.text(-0.11, 1.01, "(d)", transform=ax.transAxes, ha="left", va="bottom", fontsize="large")

    # (e) size effect along the channel: displacement of unit j along the bond when unit i is present
    ax = fig.add_axes([0.58, 0.07, 0.41, 0.27])
    ax.axhline(0, color="k", lw=0.6)
    z, s, e = channel_series(f, "size_effect", 0.0, SE_Z_MAX)
    keep = z > 0.01
    ax.errorbar(z[keep] / C_LATTICE, s[keep], e[keep], fmt="o", ms=8, mew=0, elinewidth=1.6, color="k", capsize=0)
    ax.set(xlim=(0, Z_MAX / C_LATTICE), xlabel=r"separation along $c$, $\Delta z$ (l.u.)",
           ylabel=r"$\langle\delta_i\,\mathbf{u}_j\rangle\cdot\hat{\mathbf{r}}$ (Å)")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.text(-0.11, 1.01, "(e)", transform=ax.transAxes, ha="left", va="bottom", fontsize="large")

    out = OUT / f"co3_figure_{tag}.png"
    figstyle.save(fig, out)
    print(f"wrote {out}; held-out chi2/N {float(f['chi2_test']):.3f} ({int(f['n_coefficients'])} coefficients)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "plot"])
    p.add_argument("--models", default="chain")
    p.add_argument("--tag", default=PAPER, help="plot: fit tag, e.g. ell30_10c_size_s30_b0.2t1.5")
    p.add_argument("--cells", default=f"{CELLS:g}")
    p.add_argument("--size", action="store_true")
    p.add_argument("--ridge", default="0")
    p.add_argument("--knots", type=float, default=KNOTS)
    p.add_argument("--subtract", type=float, default=SUBTRACT, help="empty-can background scale")
    p.add_argument("--lr", type=float, default=LR_XI, help="long-range satellite term, coherence length (A)")
    p.add_argument("--env", type=float, default=ENV_XI, help="envelope test: satellite coherence length (A)")
    p.add_argument("--lr-observed", action="store_true", help="satellites only at |l| = 0.8 mod 2")
    p.add_argument("--bragg", type=float, default=BRAGG_RADIUS, help="Bragg punch radius (1/A)")
    p.add_argument("--outlier", type=float, default=OUTLIER, help="Tukey fence of the adaptive Bragg punch")
    p.add_argument("--smooth", type=float, default=SMOOTH, help="smoothness weight under the Bragg punch")
    p.add_argument("--disp", action="store_true", help="add the <u u> displacement channel")
    p.add_argument("--size-chain", action="store_true", help="size effect within one channel only")
    p.add_argument("--free-dir", action="store_true", help="size effect in any direction")
    p.add_argument("--size-r", type=float, default=SIZE_R, help="carbonate size-effect range (A)")
    p.add_argument("--nb", type=float, default=NB_R, help="Ba neighbour size-effect range (A)")
    p.add_argument("--sat", type=float, default=SAT_RADIUS, help="satellite punch radius (1/A)")
    a = p.parse_args()
    cells = [float(x) for x in a.cells.split(",")]
    KNOTS = a.knots
    SAT_RADIUS = a.sat
    LR_XI = a.lr
    LR_OBSERVED = a.lr_observed
    ENV_XI = a.env
    NB_R = a.nb
    SIZE_R = a.size_r
    FREE_DIR = a.free_dir
    SIZE_CHAIN = a.size_chain
    DISP = a.disp
    SMOOTH = a.smooth
    BRAGG_RADIUS = a.bragg
    OUTLIER = a.outlier
    TAG = f"_b{BRAGG_RADIUS:g}" + (f"t{OUTLIER:g}" if OUTLIER else "")
    if a.stage == "fit":
        fit(a.models.split(","), cells, a.size or SIZE, [float(x) for x in a.ridge.split(",")], a.subtract)
    else:
        plot(a.tag)
