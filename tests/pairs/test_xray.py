import numpy as np
import pytest

from rmc_discord.crystal.tables import ELECTRON_RADIUS, xray_form_factor, xray_key
from rmc_discord.pairs import Structure
from rmc_discord.pairs.design import design_matrix, displacement_design_matrix, size_effect_design_matrix
from rmc_discord.pairs.symmetry import tensor_orbits, vector_orbits
from rmc_discord.pairs.workflow import ModelSpec, PairModel

from test_workflow import synthetic


def test_ion_labels_and_table_keys():
    assert [xray_key(s) for s in ("Fe3+", "Fe+3", "Cl-", "Cl1-", "O2-", "57Fe", "D", "Cr3+")] == \
        ["Fe3+", "Fe3+", "Cl1-", "Cl1-", "O", "Fe", "H", "Cr3+"]
    assert np.isclose(xray_form_factor("Cr3+", 0.0), 21.0, atol=0.01)  # 24 - 3 electrons


def test_ions_from_the_crystal():
    from rmc_discord.crystal.cif import AsymmetricSite
    from rmc_discord.crystal.structure import Crystal

    sites = [AsymmetricSite("Cr1", "Cr3+", np.zeros(3), 1.0, U=None, U_iso=0.005),
             AsymmetricSite("Cl1", "Cl-", np.array([0.5, 0.2, 0.1]), 1.0, U=None, U_iso=0.01)]
    st = Structure.from_crystal(Crystal((5.9, 5.9, 17.2, 90, 90, 120), "P 1", sites))
    s = st.sites(radiation="xray")
    assert list(s.ion) == ["Cr3+", "Cl-"] and list(s.species) == ["Cr", "Cl"]
    assert list(s.xray_keys()) == ["Cr3+", "Cl1-"]
    assert np.allclose(s.b, ELECTRON_RADIUS * np.array([xray_form_factor("Cr3+", 0), xray_form_factor("Cl1-", 0)]))
    assert np.allclose(s.form([0.0]), 1.0) and np.all(s.form([5.0]) < 1)
    assert st.sites().form([1.0]) is None  # neutrons: no Q dependence
    assert np.allclose(s.select(["Cl1"]).b, s.b[1:]) and s.select(["Cl1"]).radiation == "xray"


def brute_force(h, orbits, sites, structure, kind="occupancy", fields=None):
    """Columns of sum_p r_e^2 f_i(Q) f_j(Q) e^{-W_i - W_j} x (1, -(Q.v) sin, Q^T V Q cos) by direct summation."""
    Q = structure.Q(h)
    q = np.linalg.norm(Q, axis=1)
    f = np.column_stack([ELECTRON_RADIUS * xray_form_factor(k, q) for k in sites.xray_keys()])
    dw = np.exp(-0.5 * np.einsum("ma,nab,mb->mn", Q, sites.U, Q))
    amp = (f * dw)[:, orbits.i] * (f * dw)[:, orbits.j]
    phase = 2 * np.pi * h @ orbits.d.T
    if kind == "occupancy":
        X = amp * np.cos(phase)
        A = np.zeros((len(h), orbits.n_orbits))
        np.add.at(A.T, orbits.orbit, X.T)
        return A
    from rmc_discord.pairs.symmetry import coefficient_slots

    shape = (3,) if kind == "size" else (3, 3)
    index, value = coefficient_slots(fields, len(orbits), shape)
    A = np.zeros((len(h), len(fields)))
    for s in range(index.shape[1]):
        for p in np.flatnonzero(index[:, s] >= 0):
            if kind == "size":
                A[:, index[p, s]] += -amp[:, p] * np.sin(phase[:, p]) * (Q @ value[p, s])
            else:
                A[:, index[p, s]] += amp[:, p] * np.cos(phase[:, p]) * np.einsum("ma,ab,mb->m", Q, value[p, s], Q)
    return A


@pytest.mark.parametrize("backend", ["numba", "numpy"])
def test_xray_columns_match_direct_summation(tetragonal, backend):
    sites = tetragonal.sites(radiation="xray")
    active = sites.select(sites.partial())
    from rmc_discord.pairs.symmetry import pair_orbits

    orbits = pair_orbits(tetragonal, active, 5.0)
    h = np.random.default_rng(0).uniform(-3, 3, (60, 3))
    A = design_matrix(h, orbits, active, tetragonal, backend=backend)
    ref = occupancy = brute_force(h, orbits, active, tetragonal)
    assert np.allclose(A, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())
    vectors = vector_orbits(orbits, tetragonal, active)
    A = size_effect_design_matrix(h, orbits, vectors, active, tetragonal, backend=backend)
    ref = brute_force(h, orbits, active, tetragonal, "size", vectors)
    assert np.allclose(A, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())
    tensors = tensor_orbits(orbits, tetragonal, active)
    A = displacement_design_matrix(h, orbits, tensors, active, tetragonal, backend=backend)
    ref = brute_force(h, orbits, active, tetragonal, "displacement", tensors)
    assert np.allclose(A, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())
    # not the neutron columns
    neutron = design_matrix(h, orbits, tetragonal.sites().select(sites.partial()), tetragonal, backend=backend)
    assert not np.allclose(neutron / np.abs(neutron).max(), occupancy / np.abs(occupancy).max(), atol=1e-3)


def test_xray_model_fit_and_forward(tetragonal):
    pytest.importorskip("finufft")
    from rmc_discord.pairs.fast import forward

    spec = dict(r_max=6.0, cluster_distance=1.0, size_effect=True, displacement=True, radiation="xray")
    model = PairModel(tetragonal, ModelSpec(**spec))
    assert model.info["radiation"] == "xray" and model.info["form_factors"]
    names = [b.name for b in model.blocks]
    assert "thermal diffuse" in names
    obs, _ = synthetic(model, np.random.default_rng(1), m=800)
    fit = model.fit(obs, background="polynomial", degree=1)
    assert np.isclose(fit.refinement.scale, 1.3, rtol=1e-2)
    h = np.random.default_rng(2).uniform(-4, 4, (300, 3))
    ref = model.predict(fit, h, obs.widths, obs.projection)
    fast = forward(model, fit, h=h, widths=obs.widths, projection=obs.projection, eps=1e-10)
    assert np.allclose(fast, ref, rtol=0, atol=1e-8 * np.abs(ref).max())


def test_xray_factored_units(carbonate_crystal):
    from rmc_discord.pairs.constraints import stack_parameterizations
    from rmc_discord.pairs.normal import parameter_transform

    model = PairModel(Structure.from_crystal(carbonate_crystal),
                      ModelSpec(r_max=7.0, size_effect=True, extra=("y, x, z",), radiation="xray"))
    assert model.info["unit_pairs"] > 0
    T = parameter_transform(stack_parameterizations(*[b.parameterization for b in model.blocks]))
    h = np.random.default_rng(3).uniform(-3, 3, (200, 3))
    raw, fast = model.design(h) @ T, model.design(h, factored=True) @ T
    assert np.allclose(fast, raw, rtol=1e-10, atol=1e-10 * np.abs(raw).max())


def test_no_spin_channel_with_xrays(tetragonal):
    with pytest.raises(ValueError, match="X-rays"):
        PairModel(tetragonal, ModelSpec(active=[], magnetic="isotropic", magnetic_sites=["M1"], ions={"M1": "Ni2+"},
                                        moments={"Ni2+": 2.0}, radiation="xray"))
