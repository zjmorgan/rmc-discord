import tempfile
import unittest
from pathlib import Path

import numpy as np

from disorder.diffuse import magnetic
from disorder.graphical.model import Model
from disorder.material import crystal, structure


class MagneticGeometryTests(unittest.TestCase):

    def test_fft_indices_and_intensity_at_opposite_wavevectors(self):
        model = Model()
        for nu, nv, h_range, k_range, nh in (
                (5, 2, [-1.2, 1.2], [-0.5, 0.5], 13),
                (3, 2, [-0.5, 0.5], [-0.5, 0.5], 7),
                (4, 4, [-0.05, 0.05], [-0.25, 0.25], 2)):
            with self.subTest(h_range=h_range):
                mask = np.zeros((nh, 2, 1), dtype=bool)
                h, k, l, H, K, L, *_ = model.reciprocal_space_mapping(
                    h_range, k_range, [0, 0], nu, nv, 1, mask, magnetic=True)
                np.testing.assert_array_equal(H, -H[::-1])
                np.testing.assert_array_equal(K, -K[::-1])
                i, j = np.indices((nu, nv))
                spins = (1.0 - 2*(j % 2)).ravel()
                zeros = np.zeros_like(spins)
                _, _, sz, index = magnetic.transform(zeros, zeros, spins,
                                                      H, K, L, nu, nv, 1, 1)
                # Q lies in the xy plane, so every z moment is transverse.
                intensity = np.abs(sz[index])**2/spins.size
                np.testing.assert_allclose(intensity, intensity[::-1], atol=1e-12)
                if nu == 5:
                    for row in (2, 23):
                        phase = np.exp(2j*np.pi*(h[row]*i+k[row]*j))
                        expected = abs(phase.ravel() @ spins)**2/spins.size
                        self.assertAlmostEqual(intensity[row], expected)
                        self.assertAlmostEqual(expected, 10.0)

    def test_magnetic_cif_moments_follow_labels(self):
        contents = """data_order
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe1 Fe3+ 0 0 0
Mn1 Mn2+ 0.25 0 0
loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'order.mcif'
            for rows, expected in (
                    ('Mn1 1 0 0\nFe1 0 0 2\n', [[0,0,2], [1,0,0]]),
                    ('Mn1 1 0 0\n', [[0,0,0], [1,0,0]])):
                path.write_text(contents+rows)
                cell = crystal.unitcell(folder, path.name)
                np.testing.assert_array_equal(cell['atom'], ['Fe', 'Mn'])
                np.testing.assert_array_equal(cell['moment'], expected)

    def test_hexagonal_magnetic_bragg_projection(self):
        z, one = np.zeros(1), np.ones(1)
        lattice = (4., 4., 4., np.pi/2, np.pi/2, 2*np.pi/3)
        atoms = np.array(['Fe3+'])
        params = (z, z, z, atoms, one, z, z, z, z, z, z, *lattice)
        amp = structure.factor_magnetic_hkl([1],[0],[0], one,z,z, *params)
        q = 2*np.pi/np.sqrt(12)
        # The reciprocal vector makes 30 degrees with the direct a axis.
        form = magnetic.form(np.array([q]), atoms)[0]
        expected = 2.695*form*np.array([0.25, -np.sqrt(3)/4, 0])
        np.testing.assert_allclose(np.ravel(amp), expected, atol=1e-12, rtol=0)
        h,k,l,d,*components,mult = structure.factor_magnetic(
            one,z,z, [], *params, ['x,y,z'], dmin=3.0)
        row = (h == 1) & (k == 0) & (l == 0)
        self.assertEqual(row.sum(), 1)
        np.testing.assert_allclose(np.array(components)[:,row].ravel(),
                                   expected, atol=1e-12, rtol=0)

    def test_satellite_metadata_resolution_and_multiplicity(self):
        z, one = np.zeros(1), np.ones(1)
        lattice = (4., 4., 4., np.pi/2, np.pi/2, np.pi/2)
        args = (z,z,z, np.array(['Fe3+']), one, z,z,z,z,z,z, *lattice)
        shifts = np.array([[.2,.2,.2], [-.2,-.2,-.2]])
        result = structure.factor_magnetic(z,z,one, shifts, *args,
                                          ['x,y,z', '-x,-y,-z'], dmin=3.4)
        h,k,l,d,*components,mult = result
        self.assertTrue(all(array.shape == d.shape for array in result))
        grid = np.indices((5,5,5)).reshape(3,-1).T-2
        satellites = np.vstack([grid+shift for shift in shifts])
        ref = {tuple(p.round(10)) for p in satellites
               if 0 < np.linalg.norm(p) <= 4/3.4}
        returned = np.stack((h,k,l), axis=1)
        represented = {tuple(p.round(10)) for p in np.vstack([returned,-returned])}
        self.assertEqual(represented, ref)
        np.testing.assert_array_equal(mult, np.full(len(d), 2))
        self.assertEqual(mult.sum(), len(ref))
        np.testing.assert_allclose(d, 4/np.linalg.norm(returned, axis=1),
                                   atol=1e-12, rtol=0)
        self.assertTrue(np.all(d >= 3.4))
