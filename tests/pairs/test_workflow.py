import numpy as np
import pytest

from rmc_discord.pairs.constraints import stack_parameterizations
from rmc_discord.pairs.sampling import Observations
from rmc_discord.pairs.workflow import ModelSpec, PairModel


def observations(h, y, sigma, held):
    m = len(h)
    return Observations(h, y, sigma, np.zeros((m, 3), int), np.ones(m, int), np.full(3, 0.05), np.eye(3), held)


def synthetic(model, rng, m=1500, scale=1.3, noise=1e-3):
    """Data from coefficients satisfying the model's constraints."""
    par = stack_parameterizations(*[b.parameterization for b in model.blocks])
    theta = 0.05 * rng.normal(size=par.n_free)
    c = par.c0 + par.N @ theta
    h = rng.uniform(-4, 4, (m, 3))
    obs = observations(h, np.zeros(m), np.ones(m), rng.random(m) < 0.2)
    A = model.design(h, obs.widths, obs.projection)
    B = model.background(obs, "polynomial", degree=1)(h)
    y0 = scale * A @ c + B @ np.array([0.3, 0.05]) * np.abs(A @ c).mean()
    sigma = noise * (np.abs(y0) + np.abs(y0).mean())
    obs.y, obs.sigma = y0 + sigma * rng.normal(size=m), sigma
    return obs, c


def test_occupancy_fit_recovers_coefficients_and_scale(tetragonal):
    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, collapse=False))
    assert [b.name for b in model.blocks] == ["occupancy"]
    obs, c = synthetic(model, np.random.default_rng(0))
    fit = model.fit(obs, background="polynomial", degree=1)
    assert np.isclose(fit.refinement.scale, 1.3, rtol=1e-3)
    # orbits with identical columns (same distance, indistinguishable) are determined only as
    # c_a + rho c_b: compare that combination for them and the coefficients for the others
    A = model.design(obs.h, obs.widths, obs.projection)
    norms = np.linalg.norm(A, axis=0)
    corr = (A.T @ A) / np.outer(norms, np.where(norms > 0, norms, 1))
    a, b = np.nonzero(np.triu(np.abs(corr) > 1 - 1e-6, 1))
    tol = 5 * fit.refinement.esd.max() + 1e-6
    assert len(a) >= fit.ties > 0  # some collinear pairs are tied by the constraints already
    rho = (A[:, b] * A[:, a]).sum(0) / (A[:, a] ** 2).sum(0)
    assert np.allclose(fit.refinement.c[a] + rho * fit.refinement.c[b], c[a] + rho * c[b], atol=2 * tol)
    other = np.setdiff1d(np.arange(len(c)), np.concatenate([a, b]))
    assert np.allclose(fit.refinement.c[other], c[other], atol=tol)
    assert 0.5 < fit.chi2_test < 2.0 and fit.n_test == obs.held.sum()
    table = model.tables(fit)["occupancy"]
    o = model.blocks[0].orbits
    assert np.allclose(table.value, fit.refinement.c[o.orbit])
    assert np.allclose(model.predict(fit, obs.h[:5], obs.widths, obs.projection),
                       fit.refinement.predict(model.design(obs.h[:5], obs.widths, obs.projection),
                                              fit.background(obs.h[:5])))


@pytest.mark.parametrize("size_effect", [False, True])
def test_projected_normal_equations_match_full(tetragonal, size_effect):
    # free-parameter Gram matrices (pilot ties) give the refinement of the full orbit equations
    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, size_effect=size_effect))
    obs, _ = synthetic(model, np.random.default_rng(3))
    full = model.fit(obs, background="polynomial", degree=1, pilot=None)
    n_train = int((~obs.held).sum())
    fast = model.fit(obs, background="polynomial", degree=1, pilot=n_train - 1)
    assert fast.refinement.params is not None and full.refinement.params is None
    assert fast.ties == full.ties
    assert np.isclose(fast.chi2_train, full.chi2_train, rtol=1e-8)
    assert np.isclose(fast.chi2_test, full.chi2_test, rtol=1e-8)
    assert np.isclose(fast.refinement.scale, full.refinement.scale, rtol=1e-8)
    assert np.allclose(fast.refinement.c, full.refinement.c, rtol=1e-7, atol=1e-9)  # zero coefficients: roundoff
    assert np.allclose(fast.refinement.esd, full.refinement.esd, rtol=1e-6, atol=1e-11)
    assert np.allclose(fast.refinement.background, full.refinement.background, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("difference", [False, True])
def test_isotropic_magnetic_fit(tetragonal, difference):
    spec = ModelSpec(active=[], r_max=7.0, magnetic="isotropic", magnetic_sites=["M1"], ions={"M1": "Ni2+"},
                     moments={"Ni2+": 2.0}, difference=difference)
    model = PairModel(tetragonal, spec)
    block = model.blocks[0]
    assert block.name == "spin"
    assert (len(block.columns) < block.orbits.n_orbits) == difference
    obs, c = synthetic(model, np.random.default_rng(1), scale=1.0 if difference else 1.3)
    fit = model.fit(obs, background="polynomial", degree=1)
    assert np.allclose(fit.refinement.c, c, atol=5 * fit.refinement.esd.max() + 1e-6)
    table = model.tables(fit)["spin"]
    self_pairs = table.distance < 1e-8
    assert np.all(self_pairs == False) if difference else np.allclose(table.value[self_pairs], 1.0)


def test_structural_channels_build(tetragonal):
    spec = ModelSpec(r_max=5.0, cluster_distance=1.0, size_effect=True, displacement=True)
    model = PairModel(tetragonal, spec)
    assert [b.name for b in model.blocks] == ["occupancy", "size effect", "displacement", "thermal diffuse"]
    assert not model.blocks[-1].report and model.blocks[-1].parameterization.n_free == 0
    h = np.random.default_rng(2).uniform(-3, 3, (20, 3))
    assert model.design(h).shape == (20, model.n_coefficients)
    no_self = PairModel(tetragonal, ModelSpec(r_max=5.0, cluster_distance=1.0, size_effect=True, displacement=True,
                                              self_term=False))
    assert [b.name for b in no_self.blocks] == ["occupancy", "size effect", "displacement"]


def fcc_mixed(U=0.004):
    """fcc with Ni and Cr sharing every position (occupancy 1/2 each)."""
    import tempfile
    from pathlib import Path

    from rmc_discord.crystal.structure import Crystal
    from rmc_discord.pairs import Structure

    cif = f"""data_x
_cell_length_a 3.6
_cell_length_b 3.6
_cell_length_c 3.6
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
Ni1 Ni 0 0 0 0.5 {U}
Cr1 Cr 0 0 0 0.5 {U}
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fcc.cif"
        path.write_text(cif)
        return Structure.from_crystal(Crystal.from_cif(str(path)))


def test_self_term_is_single_site_thermal_diffuse():
    structure = fcc_mixed(U=0.004)
    model = PairModel(structure, ModelSpec(active=["Ni1", "Cr1"], r_max=4.0, cluster_distance=0.5,
                                           occupancy=True, displacement=True))
    block = model.blocks[-1]
    assert block.name == "thermal diffuse"
    h = np.random.default_rng(0).uniform(-5, 5, (50, 3))
    y = block.design(h, None, None, None) @ block.parameterization.c0
    sites = block.sites
    Q2 = np.sum(structure.Q(h) ** 2, axis=1)
    expected = np.sum(sites.b**2 * sites.occupancy) * (1 - np.exp(-Q2 * 0.004))
    assert np.allclose(y, expected)


def test_mixed_site_displacive_channels_have_no_null_directions():
    structure = fcc_mixed(U=0.003)
    spec = ModelSpec(active=["Ni1", "Cr1"], r_max=6.0, cluster_distance=0.5, size_effect=True, displacement=True)
    model = PairModel(structure, spec)
    h = np.random.default_rng(1).uniform(-4, 4, (3000, 3))
    A = model.design(h)
    par = stack_parameterizations(*[b.parameterization for b in model.blocks])
    X = A @ par.N
    X = X / np.linalg.norm(X, axis=0)
    assert np.linalg.svd(X, compute_uv=False).min() > 1e-6
    # without the collapse the species pairs of each pair vector are inseparable
    raw = PairModel(structure, ModelSpec(**{**spec.__dict__, "collapse": False}))
    Xr = raw.design(h) @ stack_parameterizations(*[b.parameterization for b in raw.blocks]).N
    Xr = Xr / np.linalg.norm(Xr, axis=0)
    assert np.linalg.svd(Xr, compute_uv=False).min() < 1e-6


def test_identifiability_ties_join_indistinguishable_orbits(tetragonal):
    from rmc_discord.pairs.normal import NormalEquations

    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, collapse=False))
    block = model.blocks[0]
    free = [k for k in range(block.n) if k not in set(block.fixed[0])]
    free = [k for k in free if np.any(np.abs(block.parameterization.N[k]) > 1e-10)]
    a, b = free[-2], free[-1]
    X = np.random.default_rng(3).normal(size=(200, block.n))
    X[:, b] = -2 * X[:, a]  # same column up to scale (and sign): not separable
    neq = NormalEquations(block.n).add(X, np.zeros(200), np.ones(200))
    parts, n_ties = model.identifiability_ties(neq)
    assert n_ties == 1
    N = parts[0].N
    assert np.allclose(N[b], -2 * N[a]) and parts[0].n_free == block.parameterization.n_free - 1
    _, none = model.identifiability_ties(neq, tol=0)
    assert none == 0


def test_identifiability_ties_respect_existing_ties(tetragonal):
    # a data tie c_b = 2 c_a on orbits already tied c_a = c_b would force both to zero
    from rmc_discord.pairs.constraints import parameterize
    from rmc_discord.pairs.normal import NormalEquations

    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0))
    block = model.blocks[0]
    free = [k for k in range(block.n) if k not in set(block.fixed[0])]
    free = [k for k in free if np.any(np.abs(block.parameterization.N[k]) > 1e-10)]
    a, b = free[-2], free[-1]
    row = np.zeros(block.n)
    row[a], row[b] = 1, -1
    block.rows = row[None] if block.rows is None else np.vstack([block.rows, row])
    block.parameterization = parameterize(block.n, block.fixed, block.rows)
    X = np.random.default_rng(3).normal(size=(200, block.n))
    X[:, b] = 2 * X[:, a]
    neq = NormalEquations(block.n).add(X, np.zeros(200), np.ones(200))
    parts, n_ties = model.identifiability_ties(neq)
    assert n_ties == 0
    N = parts[0].N
    assert np.linalg.norm(N[a]) > 1e-8 and np.allclose(N[a], N[b])


def test_collapsed_groups_recover_weighted_means(tetragonal):
    # without Debye-Waller factors, orbits with the same pair vectors have proportional columns
    # (b_i b_j): the data fix only the weighted group sums, which the collapsed fit recovers
    from rmc_discord.pairs.workflow import group_means

    full = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, thermal=False, collapse=False))
    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, thermal=False))
    block = model.blocks[0]
    assert block.groups is not None and len(np.unique(block.groups)) < block.n
    assert model.n_free < full.n_free
    obs, c = synthetic(full, np.random.default_rng(4))
    fit = model.fit(obs, background="polynomial", degree=1)
    ref = full.fit(obs, background="polynomial", degree=1)
    assert np.isclose(fit.chi2_train, ref.chi2_train, rtol=1e-6)  # nothing the data see is lost
    assert np.isclose(fit.refinement.scale, 1.3, rtol=1e-3)
    truth, _ = group_means(block.groups, block.weights, c, np.zeros_like(c))
    got, err = group_means(block.groups, block.weights, fit.refinement.c, fit.refinement.esd, fit.refinement.cov)
    free = np.flatnonzero(np.linalg.norm(block.parameterization.N, axis=1) > 1e-10)
    assert np.allclose(got[free], truth[free], atol=5 * err[free].max() + 1e-6)
    table = model.tables(fit)["occupancy"]
    o = block.orbits
    assert np.allclose(table.value, got[o.orbit])


def test_collapse_keeps_constraint_separated_members():
    from rmc_discord.pairs.constraints import collapse_parameterization, parameterize

    # c0 + c1 tied in one group, but c1 = 2 c2 links c1 to an independent group: stays resolvable
    par = parameterize(3, None, np.array([[0.0, 1.0, -2.0]]))
    out = collapse_parameterization(par, np.array([0, 0, 2]), np.array([1.0, 1.0, 1.0]))
    assert out.n_free == 2
    # a group with no outside link keeps only its sum
    out = collapse_parameterization(parameterize(3), np.array([0, 0, 2]), np.array([1.0, 2.0, 1.0]))
    assert out.n_free == 2
    N = out.N
    assert np.allclose(N[0] * 2, N[1])  # least-norm split along the weights


def test_displacement_plane_and_axis(tetragonal):
    """In-plane displacements: v . n = 0 and V n = 0 for (001); an axis leaves only u u^T."""
    st = tetragonal
    full = PairModel(st, ModelSpec(r_max=6.0, cluster_distance=1.0, size_effect=True, displacement=True))
    layer = PairModel(st, ModelSpec(r_max=6.0, cluster_distance=1.0, size_effect=True, displacement=True,
                                    plane=(0, 0, 1)))
    chain = PairModel(st, ModelSpec(r_max=6.0, cluster_distance=1.0, size_effect=True, displacement=True,
                                    axis=(0, 0, 1)))
    n = st.B @ [0, 0, 1]
    n = n / np.linalg.norm(n)
    blocks = {b.name: b for b in layer.blocks}
    for v in blocks["size effect"].fields.vectors:
        assert np.allclose(v @ n, 0)
    for t in blocks["displacement"].fields.tensors:
        assert np.allclose(t @ n, 0)
    sizes = [{b.name: b.n for b in m.blocks} for m in (full, layer, chain)]
    for name in ("size effect", "displacement"):
        assert sizes[0][name] > sizes[1][name] > 0 and sizes[0][name] > sizes[2][name] > 0


def test_realizability_report(tetragonal):
    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, collapse=False))
    obs, _ = synthetic(model, np.random.default_rng(0))
    fit = model.fit(obs, background="polynomial", degree=1)
    report = model.realizability(fit)
    assert report["pairs"] > 0 and report["over"] == 0 and report["max"] < 1
    fit.refinement.c = fit.refinement.c * 50  # inflated correlations, as from a wrong scale
    inflated = model.realizability(fit)
    assert inflated["over"] > 0 and inflated["max"] > 1


@pytest.mark.parametrize("after", [0, 3])
def test_fit_can_be_cancelled(tetragonal, after):
    from rmc_discord.pairs.workflow import FitCancelled

    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, size_effect=True))
    obs, _ = synthetic(model, np.random.default_rng(3))
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > after

    with pytest.raises(FitCancelled):
        model.fit(obs, background="polynomial", degree=1, pilot=100, tile=50, cancelled=cancelled)
    assert len(calls) == after + 1
    assert model.fit(obs, background="polynomial", degree=1, pilot=100, tile=50).chi2_test > 0


@pytest.mark.parametrize("pilot", [None, "fast"])
def test_participation_scan(tetragonal, pilot):
    # every unit combination from one set of normal equations: all units on is the plain fit,
    # a unit switched off has zero coefficients on its pairs (fixed ones stay)
    model = PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0))
    obs, _ = synthetic(model, np.random.default_rng(5))
    li, lj = model.column_labels()
    labels = sorted({l for l in np.concatenate([li, lj]) if l is not None})
    assert len(labels) >= 2
    units = {"A": labels[:1], "B": labels[1:]}
    kw = dict(background="polynomial", degree=1, pilot=None if pilot is None else int((~obs.held).sum()) - 1)
    plain = model.fit(obs, **kw)
    fit = model.fit(obs, units=units, **kw)
    assert len(fit.scan) == 4
    assert fit.scan[0]["chi2_test"] == min(m["chi2_test"] for m in fit.scan)
    assert np.isclose(fit.chi2_test, fit.scan[0]["chi2_test"], rtol=1e-10)
    both = next(m for m in fit.scan if set(m["units"]) == {"A", "B"})
    assert np.isclose(both["chi2_test"], plain.chi2_test, rtol=1e-8)
    assert fit.scan[0]["units"] == ("A", "B")  # the data were made with every pair correlated
    fixed = model.blocks[0].fixed[0]
    for m in fit.scan:
        for name, members in units.items():
            if name not in m["units"]:
                touched = np.flatnonzero(np.isin(li, members) | np.isin(lj, members))
                assert np.allclose(m["c"][np.setdiff1d(touched, fixed)], 0, atol=1e-10)
