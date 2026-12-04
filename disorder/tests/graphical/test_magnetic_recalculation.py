import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyvista as pv

from disorder.graphical.model import Model
from disorder.graphical.presenter import Presenter
from disorder.material.structure import SuperCell


class TestMagneticRecalculation(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.presenter = object.__new__(Presenter)
        self.presenter.folder = folder.name
        self.presenter.fname = str(Path(folder.name)/'run')
        self.presenter.fname_cif = 'test.cif'
        self.presenter.model = Model()
        self.presenter.view = self.view = Mock()
        self.presenter.allocated = True
        self.presenter.site = np.array(['Fe1'])
        self.presenter.nuc = np.array(['Fe'])
        self.presenter.ion = np.array(['Fe3+'])
        self.presenter.occupancy = np.ones(1)
        self.presenter.g = np.array([2.])
        for name in ('U11', 'U22', 'U33', 'U23', 'U13', 'U12', 'Uiso',
                     'ux', 'uy', 'uz'):
            setattr(self.presenter, name, np.zeros(1))
        for name in ('A', 'B', 'D', 'R', 'T'):
            setattr(self.presenter, name, np.eye(3))
        self.view.get_type_recalc.return_value = 'Neutron'
        self.view.get_axes.return_value = '(h00), (0k0), (00l)'

    def test_moment_scale_attenuation_and_symmetry(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(34)
        filename = Path(__file__).resolve().parents[1]/'data'/'CuMnO2.mcif'
        cell = SuperCell(str(filename), 2, 2, 2)
        cell.randomize_magnetic_moments()
        n = np.count_nonzero(cell.get_active_sites())
        cell.set_isotropic_displacement_parameter(np.zeros(n))
        args = [[.5, .5]]*3, [1, 1, 1], np.eye(3)
        mean, variance = cell.magnetic_single_crystal_intensity(*args)
        self.assertGreater(mean.item(), 0)
        self.assertGreater(variance.item(), 0)
        inverted = cell.magnetic_single_crystal_intensity(*args, laue='-1')
        np.testing.assert_allclose(inverted, [mean, variance], rtol=1e-12)

        Q = 2*np.pi*np.linalg.solve(cell.get_fractional_cartesian_transform().T,
                                    [.5, .5, .5])
        attenuation = np.exp(-.05*np.dot(Q, Q))
        cell.set_isotropic_displacement_parameter(np.full(n, .05))
        attenuated = cell.magnetic_single_crystal_intensity(*args)
        np.testing.assert_allclose(attenuated,
                                   [attenuation*mean, attenuation**2*variance],
                                   rtol=1e-12)
        moments = cell.get_crystal_axis_magnetic_moments()
        cell.set_crystal_axis_magnetic_moments(*(np.zeros_like(mu) for mu in moments))
        np.testing.assert_array_equal(cell.magnetic_single_crystal_intensity(*args),
                                      np.zeros_like(attenuated))

    def test_powder_coherent_and_fluctuating_components(self):
        p = self.presenter
        p.nu = p.nv = p.nw = 3
        p.rx, p.ry, p.rz = np.indices((3, 3, 3)).reshape(3, -1).astype(float)
        self.view.get_recalculation_1d_table_row_count.return_value = 1
        self.view.get_runs_calc_1d.return_value = 1
        self.view.get_recalculation_1d_binning.return_value = (.05, 3, .1, .2)
        self.view.get_active_atom_site_1d.return_value = np.array([True])
        self.view.get_adp_type_recalc_1d.return_value = 'Anisotropic'
        self.view.get_disorder_dis_recalc_1d.return_value = False
        self.view.get_disorder_mag_recalc_1d.return_value = True
        self.view.get_disorder_occ_recalc_1d.return_value = False
        zero = np.zeros(27)
        for ordered in (True, False):
            # The period-three pattern has exactly zero mean at the single
            # basis site, so its intensity belongs to the diffuse profile.
            x = np.ones(27) if ordered else np.array([1., -1., 0.])[p.rx.astype(int)]
            p.model.save_magnetic(p.fname, 0, x, zero, zero)
            p.recalculate_intensity_1d_thread(None)
            self.assertTrue(np.all(p.ds_total_intensity > 0))
            self.assertTrue(np.isfinite(p.ds_diffuse_intensity).all())
            np.testing.assert_allclose(p.ds_total_intensity,
                                       p.ds_bragg_intensity + p.ds_diffuse_intensity,
                                       rtol=1e-12, atol=1e-12)
            empty = p.ds_diffuse_intensity if ordered else p.ds_bragg_intensity
            np.testing.assert_allclose(empty, 0, atol=1e-12)

    def test_powder_api_uses_physical_moments_and_crystal_axis_adps(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(17)
        filename = Path(__file__).resolve().parents[1]/'data'/'CuMnO2.mcif'
        cell = SuperCell(str(filename), 3, 3, 3)
        cell.set_active_sites(np.array([True, False, False, False]))
        cell.reset_disorder()
        moments = cell.get_crystal_axis_magnetic_moments()
        cell.set_crystal_axis_magnetic_moments(np.ones_like(moments[0]),
                                               np.zeros_like(moments[1]),
                                               np.zeros_like(moments[2]))
        cell.set_isotropic_displacement_parameter(np.zeros(1))
        bare, _ = cell.magnetic_powder_intensity([.8, 1.2], 3)
        self.assertTrue(np.all(bare > 0))
        moments = cell.get_crystal_axis_magnetic_moments()
        cell.set_crystal_axis_magnetic_moments(*(2*mu for mu in moments))
        cell.set_isotropic_displacement_parameter(np.array([.05]))
        changed, _ = cell.magnetic_powder_intensity([.8, 1.2], 3)
        q = np.array([.8, 1., 1.2])
        np.testing.assert_allclose(changed, 4*bare*np.exp(-.05*q*q), rtol=1e-12)

    def test_intensity_mean_preserves_run_order_and_blurs_once(self):
        p = self.presenter
        p.nu = p.nv = p.nw = 1
        self.view.get_recalculation_3d_table_row_count.return_value = 1
        self.view.get_active_atom_site_3d.return_value = np.array([True])
        self.view.get_adp_type_recalc_3d.return_value = 'Anisotropic'
        self.view.get_laue.return_value = '-1'
        for axis in 'hkl':
            getattr(self.view, 'get_recalculation_3d_binning_'+axis).return_value = (1., 2, 1., 2.)
        self.view.get_disorder_dis_recalc_3d.return_value = False
        self.view.get_disorder_struct_recalc_3d.return_value = False
        self.view.get_disorder_mag_recalc_3d.return_value = True
        self.view.get_recalculation_3d_filter.return_value = [0., 0., 0.]
        p.model.magnetic_intensity_3d = Mock()
        for signals in ([2., 6.], [6., 2.]):
            self.view.get_runs_calc_3d.return_value = len(signals)
            # The magnetic kernel sums both inversion operations.
            p.model.magnetic_intensity_3d.side_effect = [
                np.full(8, 2*signal) for signal in signals]
            self.view.get_recalculation_3d_filter.reset_mock()
            p.recalculate_intensity_3d_thread(None)
            np.testing.assert_allclose(p.intensity, 4.)
            self.view.get_recalculation_3d_filter.assert_called_once()

    def test_log_display_and_vtk_retain_reciprocal_peak(self):
        p = self.presenter
        p.intensity = np.zeros((2, 3, 2))
        p.intensity[1, 0, 0] = 13.
        original = p.intensity.copy()
        bins = [(1., 2, 1., 2.), (1., 3, 7., 9.), (1., 2, 3., 4.)]
        for axis, limits in zip('hkl', bins):
            getattr(self.view, 'get_recalculation_3d_binning_'+axis).return_value = limits
        self.view.get_slice_hkl_calc_3d.return_value = 'l ='
        self.view.get_slice_calc_3d.return_value = None
        self.view.get_norm_calc_3d.return_value = 'Logarithmic'
        self.view.get_min_calc_3d.return_value = 0.
        self.view.get_max_calc_3d.return_value = 13.
        with patch('disorder.graphical.presenter.plots.HeatMap'):
            p.draw_plot_calc_3d()
        np.testing.assert_array_equal(p.intensity, original)

        filename = str(Path(p.folder)/'grid.vts')
        self.view.get_atom_site_recalculation_3d_row_count.return_value = 1
        self.view.save_intens_VTK.return_value = filename
        p.B = np.diag([2., 3., 4.])
        p.save_intens_VTK()
        grid = pv.read(filename)
        self.assertTupleEqual(tuple(grid.dimensions), original.shape)
        peak = np.argmax(grid.point_data['intensity'])
        np.testing.assert_allclose(grid.points[peak], p.B @ [2., 7., 3.])
        self.assertEqual(grid.point_data['intensity'][peak], 13.)
