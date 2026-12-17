"""
Pseudo-merohedral twins: rotations that are not lattice symmetries.

A C-centred orthorhombic cell with b close to sqrt(3) a (e.g. the
honeycomb Tb2Ir3Ga9) twins by +-60 degree rotations about c. In
fractional coordinates those laws are not integer matrices, and the
domains' reciprocal lattices do not coincide exactly. The twinned
model must equal the fraction-weighted intensities of the rotated
domains, I_t(Q) = I_0(R_c^T Q) for a domain rotated by the Cartesian
rotation R_c, computed here independently of the operator convention.
"""

import numpy as np
import pytest

from rmc_discord.pairs import Structure
from rmc_discord.pairs.design import design_matrix, magnetic_amplitude, magnetic_design_matrix
from rmc_discord.pairs.symmetry import tensor_orbits
from rmc_discord.pairs.twins import domain_operators

from test_size_effect import supercell_pairs

DISTORTION = 1.025  # b / (sqrt(3) a)


def pseudo_hexagonal():
    a = 4.3
    sites = [
        {"label": "M1", "species": "Fe", "occupancy": 1.0, "x": np.array([0.0, 1 / 3, 0.25]), "U": 0.004 * np.eye(3)},
        {"label": "M2", "species": "Fe", "occupancy": 1.0, "x": np.array([0.5, 0.17, 0.25]), "U": 0.006 * np.eye(3)},
    ]
    ops = [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([0.5, 0.5, 0.0]))]
    return Structure((a, np.sqrt(3) * a * DISTORTION, 6.0, 90, 90, 90), ops, sites)


def rotation_z(degrees):
    t = np.radians(degrees)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def fractional(structure, Rc):
    """The same rotation on fractional coordinates, x' = R x."""
    return np.linalg.inv(structure.A) @ Rc @ structure.A


def domain_indices(structure, h, Rc):
    """Indices at which a domain rotated by Rc is sampled: Q_t = Rc^T Q."""
    Q = structure.Q(h)
    return (Q @ Rc) @ np.linalg.inv(2 * np.pi * structure.B.T)


@pytest.fixture
def twinned():
    structure = pseudo_hexagonal()
    laws = [(np.eye(3), 0.77), (rotation_z(60), 0.11), (rotation_z(-60), 0.12)]
    return structure, laws


def test_pseudo_merohedral_laws_are_not_integer(twinned):
    structure, laws = twinned
    R = fractional(structure, laws[1][0])
    assert not np.allclose(R, np.rint(2 * R) / 2)  # not even half-integer: the metric is not hexagonal
    undistorted = Structure((4.3, np.sqrt(3) * 4.3, 6.0, 90, 90, 90), structure.operators, [])
    assert np.allclose(2 * fractional(undistorted, laws[1][0]), np.rint(2 * fractional(undistorted, laws[1][0])))


@pytest.mark.parametrize("channel", ["tensor", "isotropic", "occupational"])
def test_twinned_design_equals_rotated_domains(twinned, channel):
    structure, laws = twinned
    sites = structure.sites()
    orbits = supercell_pairs(structure, sites, 1)
    amplitude = magnetic_amplitude(sites, {"M1": "Fe3+", "M2": "Fe3+"}, {"Fe3+": 5.0})
    tensors = tensor_orbits(orbits, structure, sites)

    def design(h, operators=None):
        if channel == "occupational":
            return design_matrix(h, orbits, sites, structure, operators=operators)
        return magnetic_design_matrix(h, orbits, sites, structure, amplitude, operators=operators,
                                      tensors=tensors if channel == "tensor" else None)

    h = np.random.default_rng(4).uniform(-4, 4, (60, 3))
    operators = domain_operators([(fractional(structure, Rc), f) for Rc, f in laws])
    twinned_A = design(h, operators)
    expected = sum(f * design(domain_indices(structure, h, Rc)) for Rc, f in laws)
    assert np.allclose(twinned_A, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max())

    # the sense of rotation matters (unequal +-60 fractions), so a sign error would fail
    swapped = sum(f * design(domain_indices(structure, h, Rc.T)) for Rc, f in laws)
    assert not np.allclose(twinned_A, swapped, rtol=1e-6)


def test_axis_angle_twin_laws(twinned):
    from rmc_discord.pairs.twins import axis_rotation, is_axis_angle, parse_operator, symmetry_operators

    structure, laws = twinned
    R = parse_operator("60 [0,0,1]", structure)
    assert np.allclose(R, fractional(structure, rotation_z(60)))
    assert np.allclose(parse_operator("rot -60 @ [0 0 1]", structure), fractional(structure, rotation_z(-60)))
    assert is_axis_angle("60 about [0, 0, 1]") and not is_axis_angle("-y, x-y, z")
    assert np.allclose(parse_operator("-x, -y, z", structure), np.diag([-1, -1, 1]))
    with pytest.raises(ValueError):
        parse_operator("60 [0,0,1]")  # needs the metric
    # an exact lattice symmetry comes out as an integer matrix (hexagonal 6-fold)
    hexagonal = Structure((5.0, 5.0, 8.0, 90, 90, 120), [(np.eye(3), np.zeros(3))], [])
    six = axis_rotation(60, [0, 0, 1], hexagonal)
    assert np.array_equal(six, np.rint(six)) and np.allclose(six @ six @ six, np.diag([-1, -1, 1]))
    # unequal +-60 fractions: the mirror exchanging them cannot merge the data, the 2-fold about c can
    signs = [np.diag(d) for d in ([1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1])]
    ops = [(s * W, np.array(t)) for W in signs for s in (1, -1) for t in ([0, 0, 0], [0.5, 0.5, 0])]
    structure = Structure(structure.cell, ops, [])
    rows = symmetry_operators(structure, [(fractional(structure, Rc), f) for Rc, f in laws])
    valid = {r["xyz"]: r["valid"] for r in rows}
    assert valid["-x, -y, z"] and not valid["-x, y, z"]
    equal = [(fractional(structure, Rc), f) for Rc, f in [(np.eye(3), 0.8), (rotation_z(60), 0.1), (rotation_z(-60), 0.1)]]
    assert {r["xyz"]: r["valid"] for r in symmetry_operators(structure, equal)}["-x, y, z"]
