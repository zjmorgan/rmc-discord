Magnetic Correlations of Bixbyite
=================================

This tutorial refines the short-range spin correlations of bixbyite,
:math:`\mathrm{(Fe,Mn)_2O_3}`, measured on CORELLI. The magnetic diffuse
scattering is isolated by subtracting a 300 K volume from a 6 K volume,
and the isotropic correlations :math:`\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle`
of the Fe/Mn sites are refined directly, one value per symmetry orbit of
pairs, out to 22 Å. The same refinement without the interface is
``examples/bixbyite_figure.py``.

Files (under ``bixbyite``):

- ``bixbyite.cif``: average structure, space group :math:`Ia\bar{3}`
- ``bixbyite_006K_...nxs``: 6 K volume, symmetrized in :math:`m\bar{3}`
- ``bixbyite_300K_...nxs``: 300 K volume, the paramagnetic reference

Step 1: Load the average structure
----------------------------------

In the **Structure** application, on the **Average Structure** tab, click
**Load CIF** and choose ``bixbyite.cif``. The lattice and space group fill
in, and the table lists the asymmetric unit: Fe1/Mn1 share the
:math:`8b` site and Fe2/Mn2 the :math:`24d` site.

.. figure:: Bixbyite_structure_cif.png
   :align: center

   Bixbyite unit cell loaded from the CIF.

Step 2: Build the pair model
----------------------------

Only the spins are refined, so no site is checked for occupational
disorder. On the **Pair Model** tab:

- Uncheck **Occupancy** (and the other structural channels).
- Under **Magnetic correlations**, choose the **Isotropic** model and
  check **Difference data**: the single-ion (self) term is the same at
  both temperatures and cancels in the difference.
- Check the four Fe/Mn sites with their ions, Fe\ :sup:`3+` and
  Mn\ :sup:`3+`, in their **high spin** states (5.92 and 4.90
  :math:`\mu_\mathrm{B}`). Sites on the same position are one magnetic
  site with a mixed form factor and moment.
- Set the **Pair range** to 22 Å and click **Build Model**. The table
  lists the spin channel: 624 pair orbits, 434 of them free after the
  symmetry constraints.

.. figure:: Bixbyite_structure_model.png
   :align: center

   The isotropic spin model to 22 Å.

.. note::

   The pair range is chosen by the held-out :math:`\chi^2` (Step 5): it
   falls from 5.77 at 6 Å to 2.04 at 22 Å and no further beyond.

Step 3: Load the data
---------------------

In the **Data** application, on the **Load & Sample** tab, set **Data**
to the 6 K volume and **Background** to the 300 K volume (both are
already normalized), and click **Load NXS**. The displayed volume is the
difference.

Then set the observations:

- **|Q|** from 0.3 to 7 Å\ :sup:`-1` and a **Bragg radius** of
  0.2 Å\ :sup:`-1`.
- **Tukey fences** :math:`k = 1.5` on the **Background**: inside each
  Bragg sphere only the bins above :math:`Q_3 + 1.5\,\mathrm{IQR}` of the
  300 K volume are masked (the peak and its tails), not the whole
  sphere, so the magnetic diffuse scattering close to the peaks is kept.
- **Merge**: one per orbit, as the data are symmetrized.
- **Relative error floor** 0 and **Held out** 0.5.

.. figure:: Bixbyite_data_load.png
   :align: center

   The 6 K - 300 K difference loaded, with the sampling settings.

Step 4: Sample
--------------

Click **Sample**. On the **Slice** tab, **Show Masked Points** marks the
masked bins (red), and the 3-D view shows the observations in the
fundamental domain with the masks.

.. figure:: Bixbyite_data_sample.png
   :align: center

   The :math:`l = 0` plane of the difference with the masked Bragg bins.

Step 5: Refine
--------------

In the **Refinement** application, keep the **Radial** background with
knots every 0.9 Å\ :sup:`-1`, set the **Relative ridge** to
:math:`10^{-6}` (nearly collinear long-range orbits), and click **Refine
Correlations**. The fit reports the training and held-out
:math:`\chi^2/N` (1.95 and 2.04) and the rank, and the plane on the
left compares the observed and calculated intensities and the
normalized residual.

.. figure:: Bixbyite_refinement_fit.png
   :align: center

   Observed, calculated and residual intensity on :math:`l = 0`.

Step 6: Correlations
--------------------

In the **Correlations** application the spin correlations of every pair
are shown in 3-D. The **Slice** tab shows a plane of pair vectors, here
:math:`(0,0,1)\cdot[x,y,z] = 0`; the **Shells** tab plots the values
against distance with their esds. With difference data the
correlations are known up to the scale of the data (arbitrary units);
the nearest neighbours are antiferromagnetic.

.. figure:: Bixbyite_correlations_slice.png
   :align: center

   Refined :math:`\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle` in the
   :math:`z = 0` plane.

.. figure:: Bixbyite_correlations_shells.png
   :align: center

   The same correlations against distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, choose **Axis 1/2** at 0 and click
**Recalculate**: the model is evaluated on every measured bin of the
plane and compared with the data.

.. figure:: Bixbyite_recalculation.png
   :align: center

   Data and model on :math:`l = 0`.
