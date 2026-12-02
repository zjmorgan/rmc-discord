import numpy as np
import pytest

from rmc_discord.pairs import Structure
from rmc_discord.pairs.twins import (DomainOperators, domain_operators, format_operator, hkl_matrix, rotation,
                                     symmetry_operators)


@pytest.fixture
def r3():
    """R-3 in hexagonal axes: obverse reflections -h + k + l = 3n."""
    three = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], float)
    rotations = [np.linalg.matrix_power(three, n) * s for s in (1, -1) for n in range(3)]
    centring = [(0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)]
    return Structure((6.0, 6.0, 17.0, 90, 90, 120), [(W, np.array(t)) for W in rotations for t in centring], [])


def test_direct_and_reciprocal_notation():
    R = rotation("-y, x-y, z")
    assert format_operator(R) == "-y, x-y, z"
    assert format_operator(hkl_matrix(R), "hkl") == "-h-k, h, l"  # as Mantid's transformHKL
    assert np.allclose(hkl_matrix(R) @ [1, 2, 3], [-3, 1, 3])
    assert np.allclose(rotation("-h-k, h, l", "hkl"), R)
    assert format_operator(rotation("1/2x, y, z")) == "1/2x, y, z"
    with pytest.raises(ValueError):
        rotation("-h, -k, l", "xyz")


def test_obverse_reverse_symmetry_depends_on_fractions(r3):
    two = rotation("-x, -y, z")
    rows = symmetry_operators(r3)
    assert len(rows) == 6 and all(r["valid"] and r["source"] == "structure" for r in rows)
    assert rows[0]["xyz"] == "x, y, z"

    rows = symmetry_operators(r3, [(np.eye(3), 0.5), (two, 0.5)])  # -3 -> 6/m
    assert len(rows) == 12 and all(r["valid"] for r in rows)
    assert {r["source"] for r in rows[6:]} == {"twins"}

    rows = symmetry_operators(r3, [(np.eye(3), 0.7), (two, 0.3)])  # unequal domains: only -3 merges
    assert [r["valid"] for r in rows] == [True] * 6 + [False] * 6


def test_domain_fractions_weight_the_design(carbonate_crystal):
    from rmc_discord.pairs.workflow import ModelSpec, PairModel

    model = PairModel(Structure.from_crystal(carbonate_crystal), ModelSpec(r_max=6.0, size_effect=True))
    h = np.random.default_rng(0).uniform(-3, 3, (100, 3))
    R = rotation("y, x, z")
    A0, A1 = model.design(h), model.design(h @ R)
    model.operators = domain_operators([(np.eye(3), 7), (R, 3)])
    assert isinstance(model.operators, DomainOperators) and np.allclose(model.operators.weights, [0.7, 0.3])
    assert np.allclose(model.design(h), 0.7 * A0 + 0.3 * A1, atol=1e-12 * np.abs(A0).max())
    assert domain_operators([(np.eye(3), 1.0), (R, 0.0)]) is None  # one domain: no average


def test_sampling_with_twins_and_a_subgroup(r3):
    from rmc_discord.data.volume import Volume
    from rmc_discord.pairs.sampling import from_volume

    n = 21
    edges = [np.linspace(-2.05, 2.05, n + 1)] * 2 + [np.linspace(-4.05, 4.05, n + 1)]
    signal = np.random.default_rng(1).random((n, n, n)) + 1
    v = Volume(signal=signal, variance=0.01 * signal, edges=edges, W=np.eye(3))
    two = rotation("-x, -y, z")
    full = from_volume(v, r3, bragg_radius=0.1, merge="mean", twins=[(np.eye(3), 0.5), (two, 0.5)],
                       symmetry=[r["R"] for r in symmetry_operators(r3, [(np.eye(3), 0.5), (two, 0.5)])])
    sub = from_volume(v, r3, bragg_radius=0.1, merge="mean", twins=[(np.eye(3), 0.5), (two, 0.5)],
                      symmetry=[np.eye(3), -np.eye(3)])  # Friedel pairs only
    assert full.info["symmetry"] == 12 and sub.info["symmetry"] == 2
    assert len(full) < len(sub)
    assert full.info["bragg"] == sub.info["bragg"]
    untwinned = from_volume(v, r3, bragg_radius=0.1, merge="mean")
    assert untwinned.info["bragg"] < full.info["bragg"]  # the reverse peaks are masked too
    assert len(full.info["twins"]) == 2 and np.isclose(full.info["twins"][1][1], 0.5)
