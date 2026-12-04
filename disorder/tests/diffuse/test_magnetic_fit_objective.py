import unittest

import numpy as np

from disorder.diffuse import filters, refinement


def one_spin_fit():
    # Unit spin along z and three orthogonal Q directions. The initial
    # intensity is [1, 1, 0], with synthetic data at scale 2 and background 3.
    q = np.eye(3)
    data = dict(I_expt=np.array([5., 5., 3.]), weight=np.ones(3),
                moment=np.ones(1), factors=np.ones(3, complex),
                space_factor=np.ones(1, complex), v_inv=np.ones(3),
                boxes=filters.boxblur([0, 0, 0], 3), i_dft=np.zeros(3, 'l'),
                i_mask=np.empty(0, 'l'), i_unmask=np.arange(3, dtype='l'),
                inverses=np.arange(3, dtype='l'), chi_sq=[np.inf],
                temperature=[1.e-30], constant=0., fixed=True, heisenberg=True,
                nh=3, nk=1, nl=1, nu=1, nv=1, nw=1, n_atm=1, n=1, N=1)
    for axis_index, axis in enumerate('xyz'):
        value = float(axis == 'z')
        data['Q'+axis+'_norm'] = q[axis_index].copy()
        data['S'+axis] = np.array([value])
        for name, length in [('S'+axis+'_k', 1), ('F'+axis, 3), ('prod_'+axis, 3)]:
            data[name] = np.full(length, value, dtype=complex)
            for suffix in ('_orig', '_cand'):
                data[name+suffix] = np.zeros(length, dtype=complex)
    for name in ('I_calc', 'I_raw', 'I_flat', 'I_ref'):
        data[name] = np.zeros(3)
    for letter in 'abcdefghi':
        data[letter+'_filt'] = np.zeros(3)
    for name in ('acc_moves', 'acc_temps', 'rej_moves', 'rej_temps',
                 'energy', 'scale', 'level'):
        data[name] = []
    return data


class TestMagneticFitObjective(unittest.TestCase):

    def test_offset_predictor(self):
        calc = 1.e8 + np.arange(4.)
        expt = np.arange(4.)
        weights = np.array([1., 2., 4., 8.])
        fit = refinement.reduced_chi_square(calc, expt, weights, True)
        np.testing.assert_allclose(fit, [0., 1., -1.e8], rtol=0, atol=1.e-12)

    def test_flat_and_anticorrelated_patterns(self):
        expt = np.array([3., 2., 1.])
        w = np.ones(3)
        for calc in (np.ones(3), np.array([1., 2., 3.])):
            fit = refinement.reduced_chi_square(calc, expt, w, True)
            np.testing.assert_allclose(fit, [2., 0., 2.], rtol=0, atol=1.e-12)
        signed_fit = refinement.reduced_chi_square(np.array([1., 2., 3.]), expt, w)
        np.testing.assert_allclose(signed_fit, [0., -1., 4.], rtol=0, atol=1.e-12)

    def test_one_unmasked_observation(self):
        data = one_spin_fit()
        data.update(I_ref=np.zeros(1), I_expt=np.array([5.]), weight=np.ones(1),
                    i_mask=np.array([1, 2], dtype='l'), i_unmask=np.array([0], dtype='l'))
        refinement.magnetic(**data)
        self.assertEqual(data['chi_sq'], [0., 0.])
        self.assertEqual(data['scale'], [0.])
        self.assertEqual(data['level'], [5.])

    def test_rejection_restores_observables_and_scale(self):
        data = one_spin_fit()
        # At this temperature almost every spherical proposal is rejected.
        # The check also permits measure-zero equally good orientations.
        for attempt in range(32):
            refinement.magnetic(**data)
            if np.isfinite(data['rej_temps'][-1]):
                break
        self.assertTrue(np.isfinite(data['rej_temps'][-1]))
        self.assertAlmostEqual(data['chi_sq'][0], 0.)
        spin = np.array([data['S'+a][0] for a in 'xyz'])
        expected = np.sum(spin**2)-spin**2
        for name in ('I_calc', 'I_raw', 'I_flat', 'I_ref'):
            np.testing.assert_allclose(data[name], expected, rtol=0, atol=1.e-12)
        residuals = data['scale'][-1]*expected + data['level'][-1] - data['I_expt']
        self.assertAlmostEqual(np.dot(residuals, residuals), data['chi_sq'][-1])
        self.assertAlmostEqual(data['chi_sq'][-1], 0.)
