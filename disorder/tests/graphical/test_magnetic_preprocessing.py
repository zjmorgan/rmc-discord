import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from disorder.diffuse import experimental, refinement, space
from disorder.graphical.model import Model
from disorder.graphical.presenter import Presenter


class MagneticPreprocessingTest(unittest.TestCase):

    def setUp(self):
        self.model = Model()

    def test_mask_reaches_native_fit_and_preserves_signed_observations(self):
        calc = np.arange(6., dtype=float)
        signal = np.ma.array([-2., -1., 1000., 1., 2000., 3.],
                             mask=[False, False, False, False, True, False])
        variance = np.array([1., 1., 0., 1., 1., 1.])
        signal, variance = self.model.mask_measurements(signal, variance)
        mask = self.model.get_mask(signal, variance)
        self.assertIs(type(mask), np.ndarray)
        _, keep = space.indices(mask)
        np.testing.assert_array_equal(keep, [0, 1, 3, 5])
        data, weights = self.model.get_refinement_data(signal, variance, mask)
        result = refinement.reduced_chi_square(calc[keep], data, weights)
        np.testing.assert_allclose(result, [0., 1., -2.], atol=1e-12, rtol=0.)
        self.assertEqual(self.model.plot_range(signal, 'Logarithmic'), (1., 3.))

    def test_gui_rebin_and_reset_punch_reproduce_centroids_and_variances(self):
        axes = np.linspace(-1., 1., 5)[:,None,None]
        values, var = self.model.mask_measurements(2.+axes, np.ones_like(axes))
        p = SimpleNamespace(model=self.model, signal_m=values, error_sq_m=var,
                            signal_raw_m=values, error_sq_raw_m=var,
                            experiment_operations=[], h_range_raw_m=[-1.,1.],
                            k_range_raw_m=[0.,0.], l_range_raw_m=[0.,0.])
        size_and_range = Presenter.rebin_thread(p, (3,1,1,-1,0,0,1,0,0), None)
        self.assertEqual(size_and_range, (3,1,1,-.75,0.,0.,.75,0.,0.))
        np.testing.assert_allclose(p.signal_m.ravel(), [1.25,2.,2.75])
        np.testing.assert_allclose(p.error_sq_m.ravel(), [.5,1.,.5])
        p.signal_m, p.error_sq_m = values, var
        # Opening a saved project must retain the input membership needed for
        # reset-punch; the displayed centroid bounds alone are insufficient.
        with TemporaryDirectory() as folder:
            prefix = str(Path(folder) / 'experiment')
            self.model.save_data(prefix, values.data, var.data, [-1,1],[0,0],[0,0],
                                 5,1,1, p.experiment_operations)
            p.experiment_operations = self.model.load_roi_operations(prefix)
        bounds = Presenter.cropbin(p, [-.75,.75], [0,0], [0,0], [3,1,1])
        np.testing.assert_allclose(bounds, [[-.75,.75],[0,0],[0,0]])
        np.testing.assert_allclose(p.signal_m.ravel(), [1.25,2.,2.75])
        np.testing.assert_allclose(p.error_sq_m.ravel(), [.5,1.,.5])

    def test_unsupported_legacy_reset_preserves_current_roi(self):
        raw = np.arange(7., dtype=float)[:,None,None]
        roi = raw[:4].copy()
        p = SimpleNamespace(model=self.model, experiment_operations=None,
                            signal_raw_m=raw, error_sq_raw_m=np.ones_like(raw),
                            signal_m=roi, error_sq_m=np.ones_like(roi),
                            nh_raw_m=7, nk_raw_m=1, nl_raw_m=1,
                            h_range_raw_m=[0.,6.], k_range_raw_m=[0.,0.],
                            l_range_raw_m=[0.,0.])
        with self.assertRaisesRegex(ValueError, 'uniformly spaced centroids'):
            Presenter.cropbin(p, [0.,6.],[0.,0.],[0.,0.], [4,1,1])
        self.assertIs(p.signal_m, roi)
        self.assertIsNone(p.experiment_operations)

    def test_invalid_or_masked_source_invalidates_its_whole_bin(self):
        x = np.array([10.,1000.,10.,10.,10.])[:,None,None]
        v = np.ones_like(x)
        v[1] = 0.
        y, v, _ = experimental.rebin_measurements(x,v,(3,1,1),[[-1,1],[0,0],[0,0]])
        self.assertTrue(np.isnan(y[0,0,0]) and np.isnan(v[0,0,0]))
        np.testing.assert_allclose(y[1:,0,0], [10.,10.])
        np.testing.assert_allclose(v[1:,0,0], [1.,.5])
        with self.assertRaisesRegex(ValueError, 'uniformly spaced centroids'):
            experimental.measurement_bin_edges(7,4)

    def test_three_dimensional_variance_and_coverage(self):
        a = np.arange(24.).reshape(4,3,2)
        v = a+1.
        y, w, ranges = experimental.rebin_measurements(
            a, v, (2,1,1), [[0.,3.],[-1.,1.],[0.,2.]])
        for index in range(2):
            block = slice(index*2,(index+1)*2)
            self.assertAlmostEqual(y[index,0,0], a[block].mean())
            self.assertAlmostEqual(w[index,0,0], v[block].sum()/12**2)
        np.testing.assert_allclose(ranges, [[.5,2.5],[0.,0.],[1.,1.]])

    def test_punch_uses_cropped_coordinates_preserves_flat_background(self):
        values = np.ones((9,9,9))
        values[2,2,2] = 10000.
        valid = np.ones(values.shape, dtype=bool)
        valid[2,2,2] = False
        for shape in ['cuboid', 'ellipsoid']:
            result = experimental.punch(values.copy(),1,1,1,*([[-.5,1.5]]*3),
                                        ptype=shape)
            self.assertTrue(np.isnan(result[2,2,2]))
            np.testing.assert_array_equal(result[valid], 1.)
