Occupational Disorder in Tb5Ru6Sn18
===================================

This tutorial refines the occupancy correlations of
:math:`\mathrm{Tb_5Ru_6Sn_{18}}`, measured on TOPAZ at 293 K. Three
sites of the :math:`Fm\bar{3}m` average structure are partially
occupied:

- Tb2 and Sn1 (half each), on short lines through the cubes of the
  structure.
- Sn2 (one sixth), in the cages.

The model refines the correlations of all three to 26 Å. A
**participation scan** then asks which of them take part. Every
combination of two candidate units is refined from the same normal
equations, and the held-out data decide. The units are the Tb2/Sn1 lines
and the Sn2 cages. The same refinement without the interface is
``examples/tb5ru6sn18_figure.py``.

Files (under ``Tb5Ru6Sn18_293K``):

- ``Tb5Ru6Sn18.cif``: average structure
- ``..._m-3m_data.nxs``, ``..._m-3m_norm.nxs``: the sample, symmetrized
  in :math:`m\bar{3}m`
- ``..._m-3m_bkg_data.nxs``, ``..._m-3m_bkg_norm.nxs``: the measured
  background

Step 1: Load the average structure
----------------------------------

In the **Structure** application, click **Load CIF** and choose
``Tb5Ru6Sn18.cif``.

.. figure:: Tb5Ru6Sn18_structure_cif.png
   :align: center

   Tb\ :sub:`5`\ Ru\ :sub:`6`\ Sn\ :sub:`18` loaded from the CIF.

Step 2: Build the pair model
----------------------------

On the **Pair Model** tab:

- Check Tb2, Sn1 and Sn2 (the partially occupied sites, checked by
  default) and the **Occupancy** channel.
- Set the **Pair range** to 26 Å.
- Set the **Cluster distance** to 1.2 Å. It groups the split positions
  that exclude one another, and their covariances are fixed by the
  average structure. These fixed terms set the absolute scale.
- Click **Build Model** (1,173 coefficients, 444 free after the
  symmetry, sum-rule and homometric constraints).

.. figure:: Tb5Ru6Sn18_structure_model.png
   :align: center

   The occupancy channel of Tb2, Sn1 and Sn2.

Step 3: Load the data
---------------------

In the **Data** application:

- Set **Data** and **Normalization** to the sample volumes.
- Set the background and its normalization to the ``bkg`` volumes.
- Click **Load NXS**. The background, normalized by its own
  normalization, is subtracted.

.. figure:: Tb5Ru6Sn18_data_load.png
   :align: center

   The background-subtracted volume.

Step 4: Sample
--------------

On the **Load & Sample** tab:

- **|h|, |k|, |l| ≤** 15: the cube the paper fits. A sphere in
  :math:`|Q|` would leave out the corners of the cube, about half of the
  observations. Without them the background absorbs the fixed cluster
  terms and the scale refines negative.
- **Bragg radius** 0.14 Å\ :sup:`-1` with **Tukey fences** 1.5 on the
  **Data**.
- **Merge**: one per orbit (symmetrized data); **Held out** 0.5.

Click **Sample**: about 39,700 independent observations.

.. figure:: Tb5Ru6Sn18_data_sample.png
   :align: center

   Observations and masks on the :math:`(h,k,1)` plane.

Step 5: Refine with a participation scan
----------------------------------------

In the **Refinement** application:

- Choose the **Polynomial in |Q|²** background of degree 2.
- Set a **Smoothness** :math:`\lambda` of 1 under the masked Bragg bins.
- Enter the **Participation units**
  ``Tb2/Sn1 lines: Tb2 Sn1; Sn2 cages: Sn2``. Each unit is a name
  followed by its sites, and the units are separated by semicolons.

Click **Refine Correlations**. The four combinations are refined from one
pass over the data. In each one, the pairs with an end on a unit that is
switched off have zero correlation. The scan is listed best first:

=============================  ====  ===========  ==============
Participating                  Rank  Train χ²/N   Held-out χ²/N
=============================  ====  ===========  ==============
Tb2/Sn1 lines + Sn2 cages      448   3.00         3.19
Tb2/Sn1 lines                  128   3.39         3.48
Sn2 cages                      113   4.86         4.81
none (independent clusters)    4     5.42         5.23
=============================  ====  ===========  ==============

Both units take part: their correlations lower the held-out
:math:`\chi^2` beyond what the extra parameters gain on the training
half. The best model is kept, with a scale of :math:`1.42\times10^{-6}`,
the paper script's value.

.. figure:: Tb5Ru6Sn18_refinement_fit.png
   :align: center

   The participation scan and the observed, calculated and residual
   intensity on :math:`(h,k,1)`.

Step 6: Correlations
--------------------

The occupancy correlations are shown as correlation coefficients. The
**Slice** tab at :math:`(0,0,1)\cdot[x,y,z] = 0` shows them in the cube
plane. The **Shells** tab lists them by site pair. The strongest are the
contacts within and between the Tb2/Sn1 lines (Sn1–Sn1 at 2.44 Å is
negative: two Sn1 do not sit that close).

.. figure:: Tb5Ru6Sn18_correlations_slice.png
   :align: center

   Occupancy correlation coefficients in the :math:`(001)` plane.

.. figure:: Tb5Ru6Sn18_correlations_shells.png
   :align: center

   Occupancy correlations against distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, recalculate **Axis 1/2** at 1, the
:math:`(h,k,1)` plane, within the fitted cube.

.. figure:: Tb5Ru6Sn18_recalculation.png
   :align: center

   Data and model on :math:`(h,k,1)`.
