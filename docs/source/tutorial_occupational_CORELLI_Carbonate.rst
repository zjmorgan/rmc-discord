Carbonate Disorder in Ba3Co2O6(CO3)0.7
======================================

This tutorial refines the correlations of the carbonate groups in
:math:`\mathrm{Ba_3Co_2O_6(CO_3)_{0.7}}`, measured on CORELLI at 50 K.
The channels between the CoO\ :sub:`6` chains hold partially occupied
carbonate groups (C1 with three O7, and two mirror-related C2 with three
O8). Their diffuse scattering lies on sharp sheets at :math:`l \approx
n \pm 0.2`. The model refines the occupancy correlations of the groups,
each a rigid unit, to 30 Å in the plane and 10 cells along
:math:`c`. It also refines their size effect along :math:`c` to 30 Å.
The same refinement without the interface is ``examples/co3_figure.py``.

Files (under ``Ba3Co2O6_CO3_0p7_50K``):

- ``Ba3Co2O6(CO3)0.7.cif``: average structure, :math:`P\bar{6}`
- ``..._6_mmm_data.nxs``: counts, symmetrized in :math:`6/mmm`
- ``..._6_mmm_norm.nxs``: the matching normalization

Step 1: Load the average structure
----------------------------------

In the **Structure** application, click **Load CIF** and choose
``Ba3Co2O6(CO3)0.7.cif``. On the **Lattice Parameters** tab, enter the
cell of the data, :math:`a = 9.67894` Å and :math:`c = 9.59882` Å.
In the **Average Structure** table, set the occupancy of C1, C2, O7 and
O8 to 0.817, the carbonate occupancy of the paper's fit.

.. figure:: Carbonate_structure_cif.png
   :align: center

   The average structure with the carbonate occupancies.

Step 2: Build the pair model
----------------------------

On the **Pair Model** tab:

- Check C1, C2, O7 and O8, and the **Occupancy** and **Size Effect**
  channels.
- Set **Displacements** to **Along axis [x, y, z]** ``0 0 1``: the size
  effect is a shift of the groups along the channel.
- Set the **Size-effect range** to 30 Å.
- Check **Per axis** and set the **Pair range** to 30, 30 and 95.18 Å
  (10 cells along :math:`c`). The sheets are sharp along :math:`l`, so
  the correlations reach far along the channels.
- Keep the **Cluster distance** at 1.5 Å. It groups each C with its
  three O into a rigid unit. The covariances within a unit are fixed by
  the average structure and set the absolute scale.
- Click **Build Model** (7,485 coefficients, 521 free after the symmetry
  and rigid-unit constraints).

.. figure:: Carbonate_structure_model.png
   :align: center

   Carbonate occupancy and size-effect channels.

Step 3: Load the data and the twin domains
------------------------------------------

In the **Data** application, set **Data** and **Normalization** to the
two volumes and click **Load NXS**.

The data were symmetrized to :math:`6/mmm`, but the structure is
:math:`P\bar{6}`. On the **Symmetry & Twins** tab, add the mirror the
structure lacks as a second domain, ``y, x, z``, with fraction 0.5 each.
The model is then averaged over both domains. With equal fractions every
operator of :math:`6/mmm` stays valid, so the 24 operators merge the
equivalent bins.

.. figure:: Carbonate_data_twins.png
   :align: center

   Two equal domains related by the mirror the structure lacks.

.. figure:: Carbonate_data_load.png
   :align: center

   The volume loaded.

Step 4: Sample
--------------

On the **Load & Sample** tab:

- **Bragg radius** 0.2 Å\ :sup:`-1` with **Tukey fences** 1.5 on the
  **Data**. Only the outliers within each Bragg sphere are masked, so
  the sharp diffuse spots next to the peaks are kept.
- **Powder rings**: the aluminium rings are found and masked.
- **Merge**: one per orbit (symmetrized data); **Held out** 0.5.

Click **Sample**: 460,868 independent observations. The plane at
:math:`l = 2.8` crosses one of the diffuse sheets.

.. figure:: Carbonate_data_sample.png
   :align: center

   Observations and masks at :math:`l = 2.8`.

Step 5: Refine
--------------

In the **Refinement** application, use the **Radial** background with
knots every 0.25 Å\ :sup:`-1` and click **Refine Correlations**. The
held-out :math:`\chi^2/N` is 8.72, and the training value is 7.72. They
differ slightly from the paper's 8.81 and 7.66 because the masks differ
a little: the paper has 459,648 observations. The calculated sheet
reproduces the clusters of spots of the :math:`\sqrt3\times\sqrt3`
superlattice.

.. figure:: Carbonate_refinement_fit.png
   :align: center

   Observed, calculated and residual intensity at :math:`l = 2.8`.

Step 6: Correlations
--------------------

The **Channel** selector switches between the carbonate occupancy
correlations, shown as correlation coefficients, and the size effect.
The **Slice** tab at :math:`(1,-1,0)\cdot[x,y,z] = 0` cuts along the
channels, where the correlations extend furthest.

.. figure:: Carbonate_correlations_slice.png
   :align: center

   Occupancy correlation coefficients in the :math:`(1\bar{1}0)` plane.

.. figure:: Carbonate_correlations_shells.png
   :align: center

   Occupancy correlations against distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, recalculate **Axis 1/2** at 2.8.

.. figure:: Carbonate_recalculation.png
   :align: center

   Data and model at :math:`l = 2.8`.
