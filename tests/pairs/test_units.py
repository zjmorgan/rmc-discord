import numpy as np
import pytest

from rmc_discord.pairs import Structure
from rmc_discord.pairs.constraints import stack_parameterizations
from rmc_discord.pairs.normal import parameter_transform
from rmc_discord.pairs.workflow import ModelSpec, PairModel

from test_workflow import synthetic


def carbonate_model(crystal, **kw):
    spec = dict(r_max=7.0, size_effect=True, extra=("y, x, z",))
    spec.update(kw)
    return PairModel(Structure.from_crystal(crystal), ModelSpec(**spec))


@pytest.mark.parametrize("channels", [dict(), dict(displacement=True)])
def test_factored_units_match_atom_pairs_on_constrained_coefficients(carbonate_crystal, channels):
    model = carbonate_model(carbonate_crystal, **channels)
    info = model.info
    assert info["unit_pairs"] > 0 and info["factored_atom_pairs"] > 8 * info["unit_pairs"]  # 4 x 4 atoms per pair
    rng = np.random.default_rng(0)
    h = rng.uniform(-3, 3, (300, 3))
    par = stack_parameterizations(*[b.parameterization for b in model.blocks])
    T = parameter_transform(par)
    raw = model.design(h) @ T
    fast = model.design(h, factored=True) @ T
    assert np.allclose(fast, raw, rtol=1e-10, atol=1e-10 * np.abs(raw).max())
    # the bin factor at the centre vector: a small, bounded difference
    widths, projection = np.full(3, 0.1), np.eye(3)
    raw = model.design(h, widths, projection) @ T
    fast = model.design(h, widths, projection, factored=True) @ T
    assert 0 < np.abs(fast - raw).max() < 1e-3 * np.abs(raw).max()
    ok, bin_error, used = model._check_factored(h, T, widths, projection)
    assert ok and bin_error < 2e-3 and used.sum() < len(used)


def test_factored_units_are_not_valid_off_the_constraints(carbonate_crystal):
    # the factored columns carry each unit pair once: individual orbit columns differ
    model = carbonate_model(carbonate_crystal, size_effect=False)
    h = np.random.default_rng(1).uniform(-3, 3, (50, 3))
    assert not np.allclose(model.design(h, factored=True), model.design(h))


def test_fit_with_factored_units(carbonate_crystal):
    model = carbonate_model(carbonate_crystal)
    obs, c = synthetic(model, np.random.default_rng(2), m=1200)
    obs.widths = None  # exact factorization: the same refinement as the atom pairs
    n_train = int((~obs.held).sum())
    full = model.fit(obs, background="polynomial", degree=1, pilot=None)
    fast = model.fit(obs, background="polynomial", degree=1, pilot=n_train - 1)
    assert model.info["factored_units"]
    assert np.isclose(fast.chi2_test, full.chi2_test, rtol=1e-7)
    assert np.allclose(fast.refinement.c, full.refinement.c, rtol=1e-6, atol=1e-9)
    assert np.allclose(fast.refinement.esd, full.refinement.esd, rtol=1e-5, atol=1e-12)


def test_projected_tie_search_matches_sequential(carbonate_crystal):
    from rmc_discord.pairs.normal import NormalEquations
    from rmc_discord.pairs.workflow import _add_row

    model = carbonate_model(carbonate_crystal, r_max=9.0)
    rng = np.random.default_rng(4)
    n = model.n_coefficients
    X = rng.normal(size=(3 * n, n))
    start = 0
    for block in model.blocks:  # planted indistinguishable columns: chains, conflicting scales, redundancies
        cols = start + rng.permutation(block.n)[: 2 * (block.n // 3)]
        for a, b in zip(cols[::2], cols[1::2]):
            X[:, b] = rng.choice([1.0, -2.0, 0.5]) * X[:, a]
        for a, b in zip(cols[1:-1:4], cols[2::4]):
            X[:, b] = X[:, a]
        start += block.n
    neq = NormalEquations(n).add(X, np.zeros(len(X)), np.ones(len(X)))
    fast, n_ties = model.identifiability_ties(neq)
    assert n_ties > 5

    # reference: one candidate at a time, re-collapsing each
    def sequential(block, raw, par, rows):
        free = np.linalg.norm(par.N, axis=1) > 1e-8
        for row in rows:
            trial_raw = _add_row(raw, row)
            if trial_raw is None:
                continue
            trial = block.finish(trial_raw)
            if trial.n_free != par.n_free - 1 or np.any(np.linalg.norm(trial.N[free], axis=1) <= 1e-8):
                continue
            raw, par = trial_raw, trial
        return raw, par

    original = PairModel.__dict__["_accept_ties"]
    try:
        PairModel._accept_ties = staticmethod(sequential)
        reference, n_ref = model.identifiability_ties(neq)
    finally:
        PairModel._accept_ties = original
    assert n_ties == n_ref
    for a, b in zip(fast, reference):
        assert a.n_free == b.n_free
        # same subspace of coefficients
        assert np.allclose(a.N @ (a.N.T @ b.N), b.N, atol=1e-8)


@pytest.mark.parametrize("factored", [False, True])
def test_joint_structural_design_matches_separate_channels(carbonate_crystal, factored):
    model = carbonate_model(carbonate_crystal, displacement=True)
    assert model._joint is not None and len(model._joint[0]) == 3
    h = np.random.default_rng(5).uniform(-3, 3, (200, 3))
    widths, projection = np.full(3, 0.1), np.eye(3)
    joint = model.design(h, widths, projection, factored=factored)
    separate = np.hstack([(b.fast_design if factored and b.fast_design is not None else b.design)(
        h, widths, projection, model.operators) for b in model.blocks])
    assert np.allclose(joint, separate, rtol=1e-12, atol=1e-12 * np.abs(separate).max())
