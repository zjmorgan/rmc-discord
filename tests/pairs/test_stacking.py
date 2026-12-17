import numpy as np
import pytest

from rmc_discord.pairs import Structure
from rmc_discord.pairs.stacking import (bragg_l_mask, extract_rods, fit_stacking, layer, layer_operators, rod_intensity,
                                        scan_stacking, stacking_design, stacking_orbits)

C2M = [np.diag(d) for d in ([1, 1, 1], [-1, 1, -1], [-1, -1, -1], [1, -1, 1])]
INCREMENTS = [(0, 0), (0, 1), (0, 2), (1, 0)]  # thirds of a, b: none, +-b/3 faults, a/3 (R-type) drift


def site(label, species, x, U=0.008):
    return {"label": label, "species": species, "occupancy": 1.0, "x": np.array(x, float), "U": U * np.eye(3)}


@pytest.fixture
def c2m():
    """RuCl3-like C2/m honeycomb layer (approximate coordinates), one layer per cell."""
    ops = [(W, np.array(t, float)) for W in C2M for t in ([0, 0, 0], [0.5, 0.5, 0])]
    sites = [site("Ru", "Ru", [0, 0.3326, 0]), site("Cl1", "Cl", [0.227, 0, 0.735]),
             site("Cl2", "Cl", [0.2507, 0.1743, 0.7672])]
    return Structure((5.976, 10.342, 6.013, 90, 108.87, 90), ops, sites)


@pytest.fixture
def r3():
    """Honeycomb layers in R-3 (hexagonal axes, three layers per cell)."""
    three = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], float)
    rot = [np.linalg.matrix_power(three, n) * s for s in (1, -1) for n in range(3)]
    cen = [(0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)]
    sites = [site("Cr", "Cr", [1 / 3, 2 / 3, 0]), site("Cl", "Cl", [0.31, 0.0, 0.08])]
    return Structure((5.94, 5.94, 17.3, 90, 90, 120), [(W, np.array(t)) for W in rot for t in cen], sites)


def chain_correlations(lay, alpha=0.15, gamma=0.1, rho=0.6, tol=1e-12):
    """Exact P_Delta(D) of a Markov stacking chain, columns in the order of ``lay.offsets``."""
    base = [1 - 2 * alpha - gamma, alpha, alpha, gamma]
    T = np.array([base, base, base, [1 - rho, 0, 0, rho]])
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))])
    pi /= pi.sum()
    p = np.zeros((4, 3, 3))
    p[:, 0, 0] = pi
    out = [p.sum(0)]
    while np.abs(out[-1] - 1 / 9).max() > tol:
        q = np.zeros_like(p)
        for s2, (di, dj) in enumerate(INCREMENTS):
            q[s2] = np.roll(np.roll(np.einsum("s,sij->ij", T[:, s2], p), di, 0), dj, 1)
        p = q
        out.append(p.sum(0))
    P = np.array(out)
    from rmc_discord.pairs.stacking import _canonical

    key = lambda D: tuple(np.round(_canonical(D, lay.centring), 6))
    cls = {key(np.array([i, j]) / 3): (i, j) for i in range(3) for j in range(3)}
    ij = np.array([cls[key(D)] for D in lay.offsets])  # canonical offsets (e.g. (1/6, 1/2) = (2/3, 0) + C)
    return P[:, ij[:, 0], ij[:, 1]]


def rods_of(lay, q_max=5.0, width=0.01, l_max=8):
    hk = [(H, K) for H in range(-8, 9) for K in range(-15, 16)]
    hk = np.array([x for x in hk if lay.allowed([x])[0] and not lay.sharp([x])[0]])
    L = np.arange(-l_max, l_max, width) + width / 2
    h = np.array([(H, K, l) for H, K in hk for l in L], float)
    return h[np.linalg.norm(lay.structure.Q(h), axis=1) <= q_max]


def test_offset_group_and_orbits(c2m, r3):
    lay = layer(c2m)
    assert len(lay.offsets) == 9 and np.allclose(lay.offsets[0], 0)
    assert len(lay.sites) == 16  # RuCl3, Z = 4: one layer per cell
    ops = layer_operators(lay)
    assert len(ops) == 4  # 2/m
    orb = stacking_orbits(lay, 2, ops)
    per_delta = [int((orb.delta == d).sum()) for d in range(3)]
    assert per_delta == [3, 5, 5]  # m: (i,j) ~ (i,-j); at Delta = 0 also D ~ -D

    hexl = layer(r3, n_layers=3)
    assert len(hexl.offsets) == 9 and len(layer_operators(hexl)) == 6  # -3
    orb = stacking_orbits(hexl, 1)
    fixed = [m for d, m in zip(orb.delta, orb.members) if d == 1 and len(m) == 1]
    # the 3-fold-invariant offsets are the rhombohedral drifts (1/3, 2/3) and (2/3, 1/3)
    drifts = sorted(tuple(np.round(hexl.offsets[m[0]] * 3).astype(int)) for m in fixed)
    assert drifts == [(1, 2), (2, 1)]
    assert [int((orb.delta == d).sum()) for d in range(2)] == [2, 4]  # Delta = 0: inversion pairs the drifts


def test_design_reproduces_the_rod_intensity(c2m):
    lay = layer(c2m)
    P = chain_correlations(lay, 0.3, 0.2, 0.3)  # short-ranged: converges quickly
    h = rods_of(lay, q_max=4.0, width=0.05)[::7]
    widths = np.full(len(h), 0.05)
    orb = stacking_orbits(lay, len(P) - 1)
    X, labels, fixed = stacking_design(h, lay, orb, widths)
    a = np.array([P[orb.delta[k], orb.members[k][0]] - 1 / 9 for k in labels])
    # the orbit members share one value: the chain is mirror symmetric
    assert all(np.allclose(P[orb.delta[k], orb.members[k]], P[orb.delta[k], orb.members[k][0]]) for k in labels)
    I = rod_intensity(h, lay, P, widths)
    assert np.allclose(fixed + X @ a, I, rtol=1e-9, atol=1e-9 * np.abs(I).max())


def test_markov_stacking_recovered(c2m):
    from rmc_discord.pairs.stacking import Rods

    lay = layer(c2m)
    P = chain_correlations(lay)
    width = 0.01
    h = rods_of(lay, q_max=4.0, width=width, l_max=5)
    widths = np.full(len(h), width)
    I = rod_intensity(h, lay, P, widths)
    scale, bkg = 2.0 / I.mean(), 0.2
    rng = np.random.default_rng(5)
    sigma = 0.05 * np.sqrt(np.maximum(scale * I, 0) + bkg + 0.5)
    y = scale * I + bkg + sigma * rng.normal(size=len(h))
    rods = Rods(h, y, sigma, widths, np.zeros(len(h), int), np.zeros((1, 2)))
    results, best = scan_stacking(rods, lay, [10, 25, 40, 48])  # Nyquist: Delta < 1 / (2 * 0.01)
    assert results[best].chi2_test < 1.2 and results[0].chi2_test > results[best].chi2_test
    r = results[3]  # Delta_max = 48: the truth beyond it is below 2e-4 (at 40 it is 8e-4, several esds)
    truth = np.array([P[r.orbits.delta[k], r.orbits.members[k][0]] - 1 / 9 for k in r.labels])
    z = (r.a - truth) / r.esd
    assert 0.7 < np.sqrt(np.mean(z**2)) < 1.4 and np.abs(z).max() < 5
    assert abs(r.scale / scale - 1) < 5 * r.scale_esd / scale and abs(r.background - bkg) < 5 * r.background_esd
    reg = r.registry(lay)
    assert abs(reg[1][0] - P[1, 0]) < 5 * reg[1][1]


def test_free_long_range_needs_the_scale(c2m):
    from rmc_discord.pairs.stacking import Rods

    lay = layer(c2m)
    h = rods_of(lay, q_max=3.0, width=0.05)
    rods = Rods(h, np.ones(len(h)), np.ones(len(h)), np.full(len(h), 0.05), np.zeros(len(h), int), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        fit_stacking(rods, lay, 3, long_range="free")
    mask = bragg_l_mask(rods, lay, 0.1)
    # C2/m: peaks of constant drifts sit at L in Z/3
    assert np.all(np.abs(rods.h[mask, 2] * 3 - np.rint(rods.h[mask, 2] * 3)) < 0.31)


def test_extract_rods_from_a_volume(c2m):
    from rmc_discord.data.volume import Volume

    lay = layer(c2m)
    n = (81, 81, 41)
    edges = [np.linspace(-4.025, 4.025, n[0] + 1), np.linspace(-4.025, 4.025, n[1] + 1),
             np.linspace(-2.05, 2.05, n[2] + 1)]
    v = Volume(signal=np.full(n, 0.3), variance=np.full(n, 1e-4), edges=edges, W=np.eye(3))
    u = v.centers
    H, K = np.meshgrid(u[0], u[1], indexing="ij")
    profile = lambda HK, L: 1.0 + 0.5 * np.cos(2 * np.pi * L) + 0.1 * HK[0]
    truth = {}
    for HK in [(1, 1), (0, 2), (2, 2)]:
        on = (np.abs(H - HK[0]) < 0.02) & (np.abs(K - HK[1]) < 0.02)  # a single column of voxels
        v.signal[on] += profile(HK, u[2])
        truth[HK] = profile(HK, u[2])
    rods = extract_rods(v, lay, radius=0.04, background=(0.1, 0.25), unique=False)
    for HK, prof in truth.items():
        r = np.where((rods.hk == HK).all(1))[0][0]
        y = rods.y[rods.rod == r]
        assert np.allclose(y, prof, atol=1e-6)
    assert not any((rods.hk == (0, 3)).all(1))  # a sharp rod (K = 3n, H = 0) is not extracted


def test_sum_rule_scale(c2m):
    from rmc_discord.pairs.stacking import Rods, sum_rule_scale

    lay = layer(c2m)
    P = chain_correlations(lay, 0.3, 0.2, 0.3)
    width = 0.01
    h = rods_of(lay, q_max=50.0, width=width, l_max=3)  # whole periods on every rod
    h = h[(np.abs(h[:, 0]) <= 2) & (np.abs(h[:, 1]) <= 3)]
    I = rod_intensity(h, lay, P, np.full(len(h), width))
    rod = np.unique(h[:, :2], axis=0, return_inverse=True)[1].ravel()
    rods = Rods(h, 3.0 * I + 0.5, np.ones(len(h)), np.full(len(h), width), rod, np.unique(h[:, :2], axis=0))
    scale, per_rod = sum_rule_scale(rods, lay, background=0.5, method="exact")
    assert np.isclose(scale, 3.0, rtol=2e-2) and np.nanmax(np.abs(per_rod / 3.0 - 1)) < 0.05
    scale, per_rod = sum_rule_scale(rods, lay, background=0.5)  # ratio of integrals: approximate
    assert np.isclose(scale, 3.0, rtol=0.1)


def test_rigid_layer_block_in_a_pair_model(r3):
    # the stacking channel built by the spec: columns of the rods, a table of layer-pair vectors,
    # and a refinement that recovers coefficients from its own model
    from rmc_discord.pairs.workflow import ModelSpec, PairModel

    spec = ModelSpec(active=[], r_max=1.0, stacking=dict(n_layers=3, z0=0.0, delta_max=2, xi=30.0))
    model = PairModel(r3, spec)
    (block,) = model.blocks
    assert block.kind == "stacking" and block.n == len(block.orbits)
    li, lj = model.column_labels()
    assert all(l is None for l in li) and all(l is None for l in lj)
    rng = np.random.default_rng(1)
    hk = rng.integers(-3, 4, (400, 2)).astype(float)
    h = np.column_stack([hk + rng.normal(0, 0.01, hk.shape), rng.uniform(-6, 6, 400)])
    A = model.design(h, np.full(3, 0.02), np.eye(3))
    assert A.shape == (400, block.n) and np.any(A != 0)
    c = rng.normal(0, 0.02, block.n)

    from rmc_discord.pairs.sampling import Observations

    y = A @ c
    sigma = np.full(len(y), 1e-3 * np.abs(y).mean() + 1e-12)
    obs = Observations(h, y + sigma * rng.normal(size=len(y)), sigma, np.zeros((400, 3), int), np.ones(400, int),
                       np.full(3, 0.02), np.eye(3), rng.random(400) < 0.2)
    fit = model.fit(obs, background=None)
    assert np.allclose(fit.refinement.c, c, atol=5 * fit.refinement.esd.max() + 1e-9)
    table = model.tables(fit)["stacking"]
    assert table.quantity == "stacking" and len(table) >= 2 * block.n
    # every layer-pair vector of an orbit carries its coefficient; +-r both present
    r = np.round(table.r, 6)
    assert {tuple(v) for v in r} == {tuple(v) for v in -r}


def test_strong_bragg_mask(r3):
    from rmc_discord.pairs.bragg import structure_factor
    from rmc_discord.pairs.sampling import strong_bragg_mask

    G = np.array([[h, k, l] for h in range(-2, 3) for k in range(-2, 3) for l in range(-6, 7)], float)
    F2 = np.abs(structure_factor(G, r3)) ** 2
    top = G[np.argmax(F2)]
    near = top + [0.0, 0.0, 0.02]
    far = top + [0.0, 0.0, 0.45]
    mask = strong_bragg_mask(np.array([near, far]), r3, 0.5, 0.1)
    assert mask[0] and not mask[1]
    assert not strong_bragg_mask(near[None], r3, 1.1, 0.1)[0]  # nothing above the largest


def test_forward_includes_the_stacking_block(r3):
    from rmc_discord.pairs.fast import forward
    from rmc_discord.pairs.sampling import Observations
    from rmc_discord.pairs.workflow import ModelSpec, PairModel

    model = PairModel(r3, ModelSpec(active=[], r_max=1.0, stacking=dict(n_layers=3, z0=0.0, delta_max=1, xi=30.0)))
    rng = np.random.default_rng(2)
    h = np.column_stack([rng.integers(-2, 3, (200, 2)) + rng.normal(0, 0.01, (200, 2)), rng.uniform(-4, 4, 200)])
    w = np.full(3, 0.02)
    y = model.design(h, w, np.eye(3)) @ rng.normal(0, 0.02, model.blocks[0].n)
    obs = Observations(h, y, np.full(200, 1e-3 * np.abs(y).mean()), np.zeros((200, 3), int), np.ones(200, int), w,
                       np.eye(3), rng.random(200) < 0.2)
    fit = model.fit(obs, background="polynomial", degree=0)
    assert np.allclose(forward(model, fit, h=h, widths=w, projection=np.eye(3)),
                       model.predict(fit, h, w, np.eye(3)), rtol=1e-8, atol=1e-12 * np.abs(y).max())
