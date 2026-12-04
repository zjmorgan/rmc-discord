import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from disorder.diffuse import refinement
from disorder.graphical.model import Model
from disorder.graphical.presenter import Presenter


class MagneticProposalsTest(unittest.TestCase):

    def setUp(self):
        # One spin and three collinear Q points. Different form factors make
        # the intensity nonconstant, and independent scaling profiles out its
        # amplitude. This isolates proposal geometry and run accounting.
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        p = self.p = Presenter.__new__(Presenter)
        p.model = Model()
        p.view = SimpleNamespace(get_prefactor=lambda: 100.0)
        p.ref = SimpleNamespace(proceed=lambda: True)
        p.fname = os.path.join(self.directory.name, 'magnetic')
        p.batch, p.runs, p.cycles, p.iteration, p.progress = 0, 3, 4, 0, 0
        p.magnetic, p.occupational, p.displacive = True, False, False
        p.fixed_mag, p.heisenberg, p.fixed_dis = True, True, True
        p.nh, p.nk, p.nl = 3, 1, 1
        p.nu = p.nv = p.nw = p.n_atm = p.n_uvw = p.n = 1
        p.constant = 0.01
        p.mu = p.moment = p.occupancy = np.ones(1)
        p.displacement = np.zeros((6, 1))
        p.Q = np.arange(1., 4.)
        p.Qx_norm, p.Qy_norm, p.Qz_norm = np.ones(3), np.zeros(3), np.zeros(3)
        p.H = np.arange(1, 4, dtype='l')
        p.K = p.L = np.zeros(3, dtype='l')
        p.indices = p.inverses = p.i_unmask = np.arange(3, dtype='l')
        p.i_mask = np.zeros(0, dtype='l')
        p.mask = np.zeros((3, 1, 1), dtype=bool)
        p.space_factor = np.ones(1, dtype=complex)
        p.magnetic_factors = np.array([.9, .7, .5], dtype=complex)
        p.I_expt = np.array([.81, .49, .25])
        p.inv_sigma_sq = np.ones(3)
        p.initialize_disorder()
        p.initialize_intensity()
        p.refinement_statistics()
        p.v_inv, p.boxes = p.model.gaussian(p.mask, [0, 0, 0])

    def test_batch_restarts_disorder_and_cooling_after_resume(self):
        p = self.p
        recorded = []
        callback = SimpleNamespace(emit=recorded.append)
        # Stop the second batch halfway through, then resume the same worker
        # with the partial state and finish the third independent batch.
        p.ref.proceed = lambda: len(recorded) < 6
        p.run_refinement_thread(callback)
        self.assertEqual([v[1] for v in recorded], [0]*4 + [1]*2)
        saved_partial = p.model.load_refinement(p.fname, 1)[5]
        self.assertEqual(len(saved_partial), 2)
        p.batch, p.progress = 1, recorded[-1][0]
        p.ref.proceed = lambda: True
        p.run_refinement_thread(callback)
        self.assertEqual([v[1] for v in recorded], [0]*4 + [1]*4 + [2]*4)
        for b in range(3):
            stats = p.model.load_refinement(p.fname, b)
            self.assertEqual(len(stats[5]), 4)
            np.testing.assert_allclose(stats[3], 100*np.exp(-0.01*np.arange(5)))
        np.testing.assert_array_equal(p.model.load_refinement(p.fname, 1)[5][:2],
                                      saved_partial)

    def test_ising_and_variable_moment_constraints(self):
        p = self.p
        p.heisenberg = False
        axis = np.array([0., 0.6, 0.8])
        p.moment = axis[:, None]
        for fixed in (True, False):
            p.fixed_mag = fixed
            p.initialize_disorder()
            p.initialize_intensity()
            p.refinement_statistics()
            p.initialize_magnetic()
            norms = []
            for _ in range(24):
                p.refinement_cycle()
                spin = np.array([p.Sx[0], p.Sy[0], p.Sz[0]])
                np.testing.assert_allclose(np.cross(spin, axis), 0, atol=1.e-13)
                norms.append(np.linalg.norm(spin))
            if fixed:
                np.testing.assert_allclose(norms, 1, atol=1.e-13)
            else:
                self.assertTrue(np.all(np.array(norms) <= 1+1.e-13))
                self.assertGreater(np.ptp(norms), 0.0)

    def test_continue_completed_fit_uses_saved_move_count(self):
        p = self.p
        # A reloaded presenter has the saved histories and no prior worker.
        del p.cycles
        p.scale = [1.0] * 6
        p.n_uvw = 2
        p.view = Mock()
        p.view.get_progress.return_value = 100
        p.view.get_run.return_value = 2
        p.view.get_cycles.return_value = 4
        p.run_refinement = Mock()
        p.continue_refinement()
        self.assertEqual(p.iteration, 3)
        p.view.set_run.assert_called_once_with(1)
        p.view.set_cycles.assert_called_once_with(7)
        p.run_refinement.assert_called_once_with()

    def test_large_site_selector(self):
        sites = np.zeros(65536)
        indices = [refinement.original_vector(sites, sites, sites)[3]
                   for _ in range(256)]
        self.assertTrue(all(0 <= i < sites.size for i in indices))
        self.assertGreaterEqual(max(indices), 32768)
        self.assertLess(min(indices), 32768)
        with self.assertRaises(ValueError):
            refinement.original_vector(sites[:0], sites[:0], sites[:0])
