Two-Dimensional Spin Correlations of CrCl3
==========================================

This tutorial refines the spin correlations of :math:`\mathrm{CrCl_3}`
at 18 K, above the A-type order at :math:`T_N = 14` K, measured on
CORELLI. The magnetic scattering is the 18 K - 100 K difference; it
forms rods along :math:`l`, so the correlations reach far within a layer
and little across. The model has isotropic correlations of Cr out to
45 Å in the layer and 18 Å along :math:`c`, plus the pairs within 6 Å of
the :math:`c` axis up to 36 Å. The same refinement without the interface
is ``examples/crcl3_figure.py``.

Files (under ``CrCl3``):

- ``CrCl3.cif``: average structure, :math:`R\bar{3}` (hexagonal axes)
- ``CrCl3_18K_..._data.nxs`` and ``..._norm.nxs``: 18 K counts and normalization
- ``CrCl3_100K_..._data.nxs`` and ``..._norm.nxs``: 100 K counts and normalization

Step 1: Load the average structure
----------------------------------

In the **Structure** application, click **Load CIF** and choose
``CrCl3.cif``.

.. figure:: CrCl3_structure_cif.png
   :align: center

   CrCl\ :sub:`3` loaded from the CIF.

Step 2: Build the pair model
----------------------------

On the **Pair Model** tab:

- Uncheck **Occupancy**; choose the **Isotropic** magnetic model with
  **Difference data**.
- Check **Cr0** with Cr\ :sup:`3+` and enter its moment, 3.0
  :math:`\mu_\mathrm{B}` (the state becomes *custom*).
- Check **Per axis** and set the pair range to 45, 45 and 18 Å along
  :math:`a`, :math:`b` and :math:`c`: an ellipsoid, long in the layer.
- Check **Also pairs along [x y z]** ``0 0 1`` with radius 6 Å up to
  36 Å: the pairs above and below the reference Cr over more layers,
  without the many long in-plane pairs a larger ellipsoid would add.
- Click **Build Model** (448 coefficients).

.. figure:: CrCl3_structure_model.png
   :align: center

   The spin model: an ellipsoid and a column along :math:`c`.

Step 3: Load the data and set the twins
---------------------------------------

In the **Data** application, set **Data** and **Normalization** to the
18 K files and **Background** and **Background norm.** to the 100 K
files, and click **Load NXS**: the displayed volume is
:math:`I_{18\,\mathrm{K}} - I_{100\,\mathrm{K}}`.

The crystal holds obverse and reverse :math:`R` stacking domains, related
by a 2-fold rotation about :math:`c`, in the ratio 61:39 (from the Bragg
peaks at 100 K). On the **Symmetry & Twins** tab, set the first domain's
fraction to 0.61 and add the domain ``-x, -y, z`` with 0.39. The model is
averaged over the domains, the Bragg peaks of both are masked, and only
the operators that remain symmetries of the twinned data merge bins.

.. figure:: CrCl3_data_twins.png
   :align: center

   Obverse and reverse twin domains.

On the **Load & Sample** tab:

- **|Q|** from 0.35 Å\ :sup:`-1` (below it the direct beam leaks into the
  difference) to 5 Å\ :sup:`-1`, **Bragg radius** 0.3 Å\ :sup:`-1`.
- **Tukey fences** 1.5 on the **Background**: the :math:`(h,h,3n)` peaks
  have long tails, which the 100 K fences find while keeping the
  magnetic rods (fences on the difference would mask the rods).
- **Merge**: mean of equivalents; **Held out** 0.5.

.. figure:: CrCl3_data_load.png
   :align: center

   The difference loaded.

Step 4: Sample
--------------

Click **Sample**. The :math:`(h,h,l)` plane shows the rods at
:math:`h = 0, \pm1` and the masked Bragg bins.

.. figure:: CrCl3_data_sample.png
   :align: center

   Observations and masks on the :math:`(h,h,l)` plane.

Step 5: Refine
--------------

In the **Refinement** application, use the **Radial** background with
knots every 0.5 Å\ :sup:`-1` and a **Relative ridge** of :math:`10^{-6}`.
Set the **Smoothness** :math:`\lambda` to 0.01 **along z only**: under
the masked Bragg bins the model is kept smooth along :math:`c^*`, where
the rods are smooth, but not across them, where they are sharp. Click
**Refine Correlations**: the held-out :math:`\chi^2/N` is 1.17.

.. figure:: CrCl3_refinement_fit.png
   :align: center

   Observed, calculated and residual intensity on the :math:`(h,h,l)` plane.

Step 6: Correlations
--------------------

The **Slice** tab at :math:`(0,0,1)\cdot[x,y,z] = 0` shows the in-plane
correlations: all ferromagnetic, decaying over about 10 Å. The
**Shells** tab shows them against distance; the pairs in the adjacent
layers are weak and negative, as in the A-type order below :math:`T_N`.

.. figure:: CrCl3_correlations_slice.png
   :align: center

   In-plane spin correlations.

.. figure:: CrCl3_correlations_shells.png
   :align: center

   Spin correlations against distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, recalculate **Axis 1/2** at 0, the
:math:`(h,h,l)` plane.

.. figure:: CrCl3_recalculation.png
   :align: center

   Data and model on the :math:`(h,h,l)` plane.
