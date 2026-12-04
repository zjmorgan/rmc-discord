import unittest

import numpy as np
from scipy.special import spherical_jn

from disorder.diffuse import magnetic, powder


class TestMagneticPowderLimits(unittest.TestCase):

    def intensity(self, spins, x, q, occupancy, nu=1):
        ions = np.repeat('Fe3+', len(occupancy))
        displacement = np.zeros(len(occupancy))
        transverse = np.zeros(len(x))
        return powder.magnetic(
            *np.ascontiguousarray(spins.T), occupancy,
            *([displacement]*6), x, transverse, transverse, ions,
            q, np.eye(3), np.eye(3), nu, 1, 1, np.full(len(occupancy), 2.),
        )

    def test_self_term_for_small_supercells(self):
        q = np.array([0., 1.])
        occupancy = np.array([0.5])
        form = magnetic.form(q, ['Fe3+'])

        for nu in (1, 2):
            with self.subTest(nu=nu):
                spins = np.array([[2., 0., 0.], [0., 3., 0.]])[:nu]
                expected = 2*form**2*occupancy[0]**2*np.mean(
                    np.sum(spins**2, axis=1)
                )/3
                result = self.intensity(spins, np.arange(nu, dtype=float),
                                        q, occupancy, nu)
                np.testing.assert_allclose(result, expected, atol=1e-14)

    def test_zero_and_nonunit_spin_self_terms_with_lattice_pairs(self):
        q = np.array([0.5, 1.])
        occupancy = np.array([0.5])
        spins = np.array([[0., 0., 3.], [0., 0., 0.], [0., 0., 0.]])
        form = magnetic.form(q, ['Fe3+'])
        expected = 2*form**2*occupancy[0]**2*3**2/(3*len(spins))

        result = self.intensity(spins, np.arange(3, dtype=float),
                                q, occupancy, nu=3)

        np.testing.assert_allclose(result, expected, atol=1e-14)

    def test_coincident_distinct_sites(self):
        q = np.array([0., 1.])
        occupancy = np.array([0.25, 0.75])
        spins = np.array([[2., 1., 3.], [-1., 2., 1.],
                          [0., 0., 0.], [0., 0., 0.],
                          [0., 0., 0.], [0., 0., 0.]])
        positions = np.repeat(np.arange(3, dtype=float), 2)
        form = magnetic.form(q, ['Fe3+'])
        coherent_spin = occupancy @ spins[:2]
        expected = 2*form**2*(coherent_spin @ coherent_spin)/(3*len(spins))

        result = self.intensity(spins, positions, q, occupancy, nu=3)

        np.testing.assert_allclose(result, expected, atol=1e-14)

    def test_intercell_pairs_at_and_near_zero_q(self):
        q = np.array([0., 1e-7, 1.])
        occupancy = np.array([1.])
        spins = np.tile([0., 1., 0.], (3, 1))
        form = magnetic.form(q, ['Fe3+'])
        # The periodic three-cell line gives three equivalent pairs at r = 1.
        # Each translated two-cell window has one perpendicular spin pair.
        angular = np.array([1/3, *spherical_jn(1, q[1:])/q[1:]])
        expected = form**2*(2/3+spherical_jn(0, q)-angular)

        result = self.intensity(spins, np.arange(3, dtype=float),
                                q, occupancy, nu=3)

        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
