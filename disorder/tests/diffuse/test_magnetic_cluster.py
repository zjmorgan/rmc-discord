import unittest

import numpy as np

from disorder.diffuse import simulation


class TestMagneticCluster(unittest.TestCase):

    def run_chain(self, sites, temperature, sweeps, dipoles):
        # Unit moments on the z axis, with sites one length unit apart.
        shape = (1, 1, 1, sites, 1)
        sx, sy, sz = np.zeros(shape), np.zeros(shape), np.ones(shape)
        first, second = np.triu_indices(sites)
        pairs = second > first
        kernel = np.zeros((first.size, 6))
        if dipoles:
            # Each off-diagonal block occurs twice in the packed quadratic form.
            kernel[pairs, :3] = (np.array([0.5, 0.5, -1.0]) /
                                 (second[pairs] - first[pairs])[:, None]**3)

        neighbors = np.empty((sites, 0), dtype='l')
        transpose = np.empty((sites, 0), dtype=np.intc)
        energy, _ = simulation.heisenberg_cluster(
            sx, sy, sz, np.zeros((0, 3, 3)), np.zeros((sites, 3, 3)),
            np.tile(np.eye(3), (sites, 1, 1)), np.zeros(3), kernel,
            neighbors, neighbors, neighbors, neighbors, neighbors, neighbors,
            transpose, np.array([temperature]), 1.0, sweeps)
        return np.column_stack((sx.ravel(), sy.ravel(), sz.ravel())), energy[0]

    def test_free_spin_leaves_initial_axis(self):
        moments, energy = self.run_chain(1, 1.0, 1, dipoles=False)
        self.assertGreater(np.linalg.norm(moments[0, :2]), 1e-8)
        np.testing.assert_allclose(np.linalg.norm(moments[0]), 1.0, atol=1e-12)
        self.assertEqual(energy, 0)

    def test_dipole_energy_tracks_spins_after_multiple_moves(self):
        moments, energy = self.run_chain(4, 3.0, 8, dipoles=True)
        np.testing.assert_allclose(np.linalg.norm(moments, axis=1), 1.0,
                                   rtol=0, atol=1e-12)
        first, second = np.triu_indices(4, k=1)
        dot = np.sum(moments[first] * moments[second], axis=1)
        longitudinal = moments[first, 2] * moments[second, 2]
        expected = np.sum((dot - 3*longitudinal) / (second-first)**3)
        self.assertAlmostEqual(energy, expected, places=11)

    def test_dipole_ground_state_rejects_uphill_reflections(self):
        moments, energy = self.run_chain(3, 1e-15, 3, dipoles=True)
        np.testing.assert_array_equal(moments, np.tile([0., 0., 1.], (3, 1)))
        self.assertAlmostEqual(energy, -4.25, places=12)
