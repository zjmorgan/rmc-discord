Stacking Faults in Rh0.1Ru0.9Cl3
================================

This tutorial refines the stacking correlations of
:math:`\mathrm{Rh_{0.1}Ru_{0.9}Cl_3}`, measured on CORELLI. The honeycomb
layers are rigid, and each sits on the one below at one of nine lateral
offsets :math:`\mathbf{E} = (i\mathbf{a} + j\mathbf{b})/3`. Faults
between the rhombohedral and monoclinic stackings smear the Bragg peaks
into rods along :math:`l`.

The model refines the registry correlations :math:`g_\Delta(\mathbf{E})
= P_\Delta(\mathbf{E}) - P^\infty_\Delta(\mathbf{E})`: the probability
that two layers :math:`\Delta` apart differ in offset by
:math:`\mathbf{E}`, minus its long-range value. There is one coefficient
per symmetry orbit, here four per :math:`\Delta` under :math:`\bar{3}`.
No site correlations are refined. The same refinement without the
interface is ``examples/rucl3_figure.py``.

Files (under ``Rh0p1Ru0p9Cl3``):

- ``RuCl3.cif``: average structure, :math:`R\bar{3}` in hexagonal axes
- ``..._126x361x126_data.nxs``, ``..._126x361x126_norm.nxs``: the
  volume and its normalization

Step 1: Load the average structure
----------------------------------

In the **Structure** application, click **Load CIF** and choose
``RuCl3.cif``.

.. figure:: RuCl3_structure_cif.png
   :align: center

   RuCl\ :sub:`3` loaded from the CIF.

Step 2: Build the stacking model
--------------------------------

On the **Pair Model** tab:

- Uncheck every site and channel: the layers are rigid and their atoms
  have no correlations of their own.
- Check **Rigid-layer stacking** and set:

  - 3 layers per cell, at :math:`z = 1/3` (the Ru layer). The layer
    holds the atoms within half a layer spacing.
  - :math:`\Delta` up to 6.
  - :math:`\xi = 21` Å, the in-plane coherence length of the rods. Each
    rod gets a Gaussian in-plane profile of this width, averaged over
    the bin.

- Click **Build Model**. There are 26 coefficients: four orbits for
  each :math:`\Delta` from 1 to 6, and two at :math:`\Delta = 0`. The
  :math:`\Delta = 0` terms are free, so the coefficients are on the
  scale of the data.

.. figure:: RuCl3_structure_model.png
   :align: center

   The rigid-layer stacking channel.

Step 3: Load the data and the twin domains
------------------------------------------

In the **Data** application, set **Data** and **Normalization** and click
**Load NXS**. On the **Symmetry & Twins** tab, add the reverse
rhombohedral domain ``-x, -y, z`` with fraction 0.5 each: the
obverse/reverse twins of the crystal. The model is averaged over both.

.. figure:: RuCl3_data_twins.png
   :align: center

   Obverse and reverse domains, 50:50.

.. figure:: RuCl3_data_load.png
   :align: center

   The volume loaded.

Step 4: Sample
--------------

On the **Load & Sample** tab:

- **|Q|** from 0.5 to 6 Å\ :sup:`-1`.
- **Bragg radius** 0.12 Å\ :sup:`-1`, with no Tukey fences, so the
  whole sphere is masked. Fences inside larger spheres would also mask
  the stacking peaks, which are diffuse scattering.
- **Mask powder rings**.
- **Strong peaks**: :math:`|F|^2` above 0.05 of the largest, within
  0.5 Å\ :sup:`-1`. The tails of the strongest peaks reach beyond the
  Bragg radius and are not stacking diffuse scattering.
- **Merge**: None. The hexagonal bin grid is not mapped onto itself by
  the threefold axis, and merging would mix the rod-centre bins with
  the bins beside the rods.
- **Held out** 0.5.

Click **Sample**: 4,176,252 observations. On the :math:`(0,k,l)` plane
the rods with :math:`k \ne 3n` carry the stacking diffuse scattering.

.. figure:: RuCl3_data_sample.png
   :align: center

   Observations and masks on :math:`(0,k,l)`: Bragg (red), strong peaks
   (dark red) and powder rings (orange).

Step 5: Refine
--------------

In the **Refinement** application, use the **Radial** background with
knots every 0.5 Å\ :sup:`-1`, a **Relative ridge** of
:math:`10^{-8}`, and click **Refine Correlations**. Train
:math:`\chi^2/N` is 1.40 and held-out :math:`\chi^2/N` is 1.41.

.. figure:: RuCl3_refinement_fit.png
   :align: center

   Observed, calculated and residual intensity on :math:`(0,k,l)`.

Step 6: Correlations
--------------------

The **Channel** is **Stacking** :math:`g_\Delta(\mathbf{E})`. Each
layer-pair vector :math:`(\mathbf{E}, \Delta/3)` carries its orbit's
coefficient, so the table supports the same slices, shells and exports
as pair correlations. The **Slice** tab at
:math:`(1,-1,0)\cdot[x,y,z] = 0` shows the offsets along
:math:`[1,1,0]` for every :math:`\Delta`.

.. figure:: RuCl3_correlations_slice.png
   :align: center

   Registry correlations in the :math:`(1\bar{1}0)` plane.

.. figure:: RuCl3_correlations_shells.png
   :align: center

   Registry correlations against the layer-pair distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, recalculate **Axis 1/2** at 0, the
:math:`(0,k,l)` plane.

.. figure:: RuCl3_recalculation.png
   :align: center

   Data and model on :math:`(0,k,l)`. The powder rings are not masked
   here, so they dominate the statistics of the plane; the rods between
   them are reproduced.
