import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from disorder.diffuse import magnetic, scattering
from disorder.material.structure import SuperCell


DATA = Path(__file__).resolve().parents[1] / 'data'


def write_experiment(path, offset, variance):
    signal = np.arange(27, dtype='float32').reshape(3, 3, 3) + offset
    with h5py.File(path, 'w') as f:
        data = f.create_group('MDHistoWorkspace/data')
        data['signal'] = signal.T
        data['errors_squared'] = np.full(signal.shape, variance, dtype='float32')
        for axis in ('Q1', 'Q2', 'Q3'):
            data[axis] = [0.25, 0.75, 1.25, 1.75]
    return signal


class MagneticRefinementAPI(unittest.TestCase):

    def test_independent_runs_and_magnetic_structure_factors(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(123)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'experiment.nxs'
            signal = write_experiment(path, -10, 4)
            with h5py.File(path, 'a') as data:
                data['MDHistoWorkspace/data/errors_squared'][0, 0, 0] = 0
            sc = SuperCell(str(DATA / 'MnO.mcif'), 2, 2, 2)
            n_atm = sc.get_number_atoms_per_unit_cell()
            u_iso = 0.02
            sc.set_isotropic_displacement_parameter(np.full(n_atm, u_iso))
            ref = scattering.Refinement(sc, str(path))
            ref.initialize_refinement(temp=1.25, const=0.0003)
            ref.magnetic_refinement(cycles=1, sigma=[0, 0, 0], batch=2)
            saved = str(Path(folder)/'mno.h5')
            ref.save(saved)
            restored = scattering.Refinement(SuperCell, saved)
            self.assertEqual(restored.sc.get_laue(), sc.get_laue())
            self.assertEqual(len(restored.statistics), 2)
            for b, run in enumerate(restored.statistics):
                np.testing.assert_array_equal(run['chi_sq'], ref.statistics[b]['chi_sq'])
                np.testing.assert_array_equal(restored.sc._Sx[b], sc._Sx[b])

        self.assertEqual(len(ref.statistics), 2)
        self.assertFalse(np.array_equal(sc._Sx[0], sc._Sx[1]))
        n = sc.get_number_atoms_per_super_cell()
        for history in ref.statistics:
            self.assertEqual(len(history['chi_sq']), n+1)
            self.assertEqual(history['temperature'][0], 1.25)
            self.assertEqual(len(history['background']), n)

        # Direct finite-cell Fourier sum on the measured (commensurate) grid.
        axis = [0.5, 1.0, 1.5]
        hkl = np.array(np.meshgrid(axis, axis, axis, indexing='ij')).reshape(3, -1)
        q = (2*np.pi*np.linalg.solve(sc.get_fractional_cartesian_transform().T, hkl)).T
        q_norm = np.linalg.norm(q, axis=1)
        q_hat = q/q_norm[:, None]
        coords = np.array(sc.get_super_cell_cartesian_atomic_coordinates()[:3]).T
        phase = np.exp(1j*q @ coords.T)
        form = magnetic.form(q_norm, sc.get_unit_cell_ions(), sc.get_g_factors())
        occ_form = form.reshape(-1, n_atm)*sc.get_occupancies()
        prefactor = phase*np.tile(occ_form, (1, sc.get_super_cell_size()))
        prefactor *= np.exp(-u_iso*q_norm**2/2)[:, None]

        moments = sc.get_super_cell_cartesian_magnetic_moments()
        for b, history in enumerate(ref.statistics):
            f = prefactor @ np.stack([component[b] for component in moments], axis=1)
            f_perp = f-np.sum(f*q_hat, axis=1)[:, None]*q_hat
            intensity = np.sum(np.abs(f_perp)**2, axis=1)/n
            fit = history['scale'][-1]*intensity + history['background'][-1]
            np.testing.assert_allclose(history['chi_sq'][-1],
                                       np.sum((fit[1:]-signal.ravel()[1:])**2/4),
                                       rtol=1e-10, atol=1e-10)
        # An arbitrary fitted global scale cannot conceal incorrect amplitudes here.
        np.testing.assert_allclose(np.stack([ref._Refinement__Fx, ref._Refinement__Fy,
                                             ref._Refinement__Fz], axis=1), f,
                                   rtol=1e-10, atol=1e-10)

    def test_experiments_keep_separate_original_data_and_variances(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            a, b = folder/'a.nxs', folder/'b.nxs'
            signal_a = write_experiment(a, 3, 4)
            write_experiment(b, 30, 100)
            sc = SuperCell(str(DATA/'Cu3Au.cif'), 2, 2, 2)
            ref = scattering.Refinement(sc, str(a))
            scattering.Refinement(sc, str(b))
            ref.rebin([1, 3, 3])
            saved = str(folder/'a.h5')
            ref.save(saved)
            with h5py.File(saved, 'r') as f:
                current = f['disorder/refinement']
                np.testing.assert_allclose(current['signal'], signal_a.mean(axis=0, keepdims=True))
                np.testing.assert_allclose(current['sigma_sq'], np.full((1, 3, 3), 4/3))
                np.testing.assert_allclose(current['extents'][0], [1, 1])
            ref.reset_intensity()
            ref.save(saved)
            with h5py.File(saved, 'r') as f:
                for key in ('disorder/data', 'disorder/refinement'):
                    np.testing.assert_array_equal(f[key+'/signal'], signal_a)
                    np.testing.assert_array_equal(f[key+'/sigma_sq'], np.full((3, 3, 3), 4))
            # Older files can contain the original data without a refinement group.
            with h5py.File(saved, 'a') as f:
                del f['disorder/refinement']
            old = scattering.Refinement(SuperCell, saved)
            old.crop([[0.5, 1.5]]*3)
            self.assertEqual(repr(old), repr(ref))
