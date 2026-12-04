import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pyvista as pv
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from disorder.graphical.model import Model
from disorder.graphical.presenter import Presenter
from disorder.material.structure import SuperCell


class TestMagneticCorrelationErrors(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / 'correlations.csv'
        self.model = Model()
        view = MagicMock()
        view.get_correlations_1d.return_value = 'Moment'
        view.get_plot_1d.return_value = 'Correlation'
        view.get_norm_1d.return_value = 'Linear'
        view.get_fract_1d.return_value = 1.
        view.get_tol_1d.return_value = 1e-4
        view.get_runs_1d.return_value = 2
        view.average_1d_checked.return_value = False
        view.get_pairs_1d_table_row_count.return_value = 1
        view.get_pairs_1d_table_row.return_value = ('Fe', 'Fe', True)
        view.get_plot_1d_canvas.return_value = FigureCanvasAgg(Figure())
        view.save_correlations_CSV.return_value = str(self.csv)
        self.p = Presenter(self.model, view)
        self.p.fname = str(Path(folder.name) / 'sample')
        self.p.nu, self.p.nv, self.p.nw = 1, 1, 1
        self.p.A = np.eye(3)
        self.p.rx = np.array([0., .25])
        self.p.ry, self.p.rz = np.zeros(2), np.zeros(2)
        self.p.atms = np.array(['Fe', 'Fe'])

    def test_load_historical_and_current_magnetic_uncertainties(self):
        fname = self.p.fname
        corr, coll = np.array([.4, 1.]), np.array([.2, 1.])
        d, pairs = np.array([.25, 0.]), np.array(['Fe_Fe', '0'])
        legacy_variances = (np.array([.02, 0.]), np.array([.0128, 0.]))
        # These files contain no run count or covariance information.
        self.model.save_vector_1d(fname, corr, coll, *legacy_variances, d, pairs)
        recovered = self.model.load_vector_1d(fname, magnetic=True)
        for actual, expected in zip(recovered[:2] + recovered[4:], (corr, coll, d, pairs)):
            np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.isnan(recovered[2:4]).all())

        mean_variances = (np.array([.04, 0.]), np.array([.0256, 0.]))
        self.model.save_vector_1d(fname, corr, coll, *mean_variances,
                                  d, pairs, magnetic=True)
        recovered = self.model.load_vector_1d(fname, magnetic=True)
        np.testing.assert_array_equal(recovered[2:4], mean_variances)
        legacy = self.model.load_vector_1d(fname, magnetic=False)
        np.testing.assert_array_equal(legacy[2:4], legacy_variances)

    def test_vtk_exports_unsquared_standard_errors_by_pair(self):
        p = self.p
        p.dx, p.dy, p.dz = np.array([.25, 0.]), np.zeros(2), np.zeros(2)
        p.atm_pair3d = np.array(['Fe_Fe', '0'])
        p.corr3d, p.coll3d = np.array([.4, 1.]), np.array([.2, 1.])
        p.sigma_sq_corr3d = np.array([.04, 0.])
        p.sigma_sq_coll3d = np.array([.0256, 0.])
        path = self.csv.with_suffix('.vtm')
        p.view.get_pairs_3d_table_row_count.return_value = 1
        p.view.get_correlations_3d.return_value = 'Moment'
        p.view.average_3d_checked.return_value = False
        p.view.save_correlations_VTK.return_value = str(path)
        p.save_correlations_VTK()
        blocks = pv.read(str(path))
        self.assertAlmostEqual(blocks['Correlation-Fe_Fe']['Correlation_SEM'].item(), .2)
        self.assertAlmostEqual(blocks['Collinearity-Fe_Fe']['Collinearity_SEM'].item(), .16)

    def test_plotted_and_exported_error_is_standard_error(self):
        p = self.p
        for run, cosine in enumerate((.2, .6)):
            self.model.save_magnetic(p.fname, run, np.array([1., cosine]),
                                     np.array([0., np.sqrt(1-cosine**2)]), np.zeros(2))
        p.calculate_1d_thread(None)
        p.plot_1d()
        bar = p.correlations_1d.pl[0].lines[2][0].get_segments()[0]
        np.testing.assert_allclose(bar[:, 1], [.2, .6], rtol=0, atol=1e-12)

        p.save_correlations_CSV()
        data = np.genfromtxt(self.csv, names=True, delimiter=',', dtype=None,
                             encoding='utf-8')
        pair = data[data['d'] == .25]
        np.testing.assert_allclose(pair['corr_sem'], .2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(pair['coll_sem'], .16, rtol=0, atol=1e-12)
        p.view.get_runs_1d.return_value = 1
        p.calculate_1d_thread(None)
        p.save_correlations_CSV()
        data = np.genfromtxt(self.csv, names=True, delimiter=',', dtype=None,
                             encoding='utf-8')
        self.assertTrue(np.isnan(data['corr_sem']).all())

    def test_average_preserves_between_pair_covariance(self):
        # One Fe-Fe and one Mn-Mn pair at the same distance. Each run has
        # oppositely signed pair correlations and an exactly zero shell mean.
        p = self.p
        p.rx, p.ry = np.array([0., .25, 0., .25]), np.array([0., 0., .5, .5])
        p.rz = np.zeros(4)
        p.atms = np.array(['Fe', 'Fe', 'Mn', 'Mn'])
        spin_runs = np.array([[1., 1., 1., -1.], [1., -1., 1., 1.]])
        for run, spins in enumerate(spin_runs):
            self.model.save_magnetic(p.fname, run, np.zeros(4), np.zeros(4), spins)
        p.view.average_1d_checked.return_value = True
        p.calculate_1d_thread(None)
        self.assertEqual(p.corr1d[p.d == .25].item(), 0.)
        self.assertEqual(p.sigma_sq_corr1d[p.d == .25].item(), 0.)

        cell = SuperCell.__new__(SuperCell)
        cell.get_super_cell_extents = lambda: (1, 1, 1)
        cell.get_number_atoms_per_unit_cell = lambda: 4
        cell.get_magnetic_moment_magnitude = lambda: np.ones(4)
        cell.get_fractional_cartesian_transform = lambda: p.A
        cell.get_super_cell_cartesian_atomic_coordinates = lambda: (
            p.rx, p.ry, p.rz, p.atms)
        cell._Sx, cell._Sy = np.zeros_like(spin_runs), np.zeros_like(spin_runs)
        cell._Sz = spin_runs
        corr, variance, _, _, d, _ = cell.spin_correlations_1d(1., 1e-4, average=True)
        self.assertEqual(corr[d == .25].item(), 0.)
        self.assertEqual(variance[d == .25].item(), 0.)

    def test_laue_symmetrization_preserves_between_direction_covariance(self):
        # Rotating the square lattice's stripe direction interchanges Cx and
        # Cy. Under fourfold symmetry the projected C in both runs is zero.
        p = self.p
        p.rx, p.ry = np.array([0., .25, 0., .25]), np.array([0., 0., .25, .25])
        p.rz, p.atms = np.zeros(4), np.full(4, 'Fe')
        for run, spins in enumerate([[1., -1., 1., -1.], [1., 1., -1., -1.]]):
            self.model.save_magnetic(p.fname, run, np.zeros(4), np.zeros(4), np.array(spins))
        p.view.get_correlations_3d.return_value = 'Moment'
        p.view.get_symmetrize.return_value = '4/m'
        p.view.get_fract_3d.return_value = 1.
        p.view.get_tol_3d.return_value = 1e-4
        p.view.get_runs_3d.return_value = 2
        p.view.average_3d_checked.return_value = False
        p.calculate_3d_thread(None)
        pair = (p.dx == .25) & (p.dy == 0) & (p.dz == 0)
        self.assertAlmostEqual(p.corr3d[pair].item(), 0.)
        self.assertAlmostEqual(p.sigma_sq_corr3d[pair].item(), 0.)

    def test_translation_invariance_for_odd_supercell(self):
        dims = (3, 1, 9)
        indices = np.indices(dims).reshape(3, -1)
        lattice = np.diag([1., 1., 10.])
        coordinates = lattice @ indices
        sites = np.full(np.prod(dims), 'Fe')
        ring = np.array([1., 1., -1.])
        for shift in range(3):
            spins = np.roll(ring, shift)[indices[0]]
            args = (np.zeros_like(spins), np.zeros_like(spins), spins,
                    *coordinates, sites, *dims, lattice, .25, 1e-4)
            corr, _, d, _ = self.model.vector_correlations_1d(*args)
            self.assertAlmostEqual(corr[d == 1.].item(), -1/3)
            corr, _, dx, dy, dz, _ = self.model.vector_correlations_3d(*args)
            self.assertAlmostEqual(corr[(dx == 1) & (dy == 0) & (dz == 0)].item(), -1/3)

    def test_zero_and_nonunit_magnetic_moments(self):
        p = self.p
        zero = np.zeros(2)
        args = (zero, zero, p.rx, p.ry, p.rz, p.atms, 1, 1, 1, p.A, 1., 1e-4)
        corr, coll, _, _ = self.model.vector_correlations_1d(zero, *args)
        self.assertTrue(np.isnan(corr).all())
        self.assertTrue(np.isnan(coll).all())
        corr, coll, _, _ = self.model.vector_correlations_1d(np.array([2., -3.]), *args)
        np.testing.assert_array_equal(corr, [-1., 1.])
        np.testing.assert_array_equal(coll, [1., 1.])

    def test_supercell_correlates_physical_moment_directions(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        fixture = Path(__file__).resolve().parents[1]/'data'/'copper.cif'
        cell = SuperCell(str(fixture), 1, 1, 1)
        n = cell.get_number_atoms_per_unit_cell()
        cell._Sx, cell._Sy, cell._Sz = [np.zeros(n)], [np.zeros(n)], [np.ones(n)]
        mu = cell.get_crystal_axis_magnetic_moments()[0]
        for magnitude in (2., 0.):
            cell.set_crystal_axis_magnetic_moments(np.zeros_like(mu),
                                                   np.zeros_like(mu),
                                                   np.full_like(mu, magnitude))
            for correlations in (cell.spin_correlations_1d, cell.spin_correlations_3d):
                with self.subTest(magnitude=magnitude, method=correlations.__name__):
                    corr, variance, coll, coll_variance, *_ = correlations(1., 1e-4)
                    if magnitude == 0:
                        self.assertTrue(np.isnan([corr, variance, coll, coll_variance]).all())
                    else:
                        np.testing.assert_array_equal(corr, np.ones_like(corr))
                        np.testing.assert_array_equal(coll, np.ones_like(coll))
