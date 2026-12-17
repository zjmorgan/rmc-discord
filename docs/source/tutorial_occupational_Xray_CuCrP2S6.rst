Cu Ordering and S Displacements in CuCrP2S6
===========================================

This tutorial refines the correlations of the Cu ions of
:math:`\mathrm{CuCrP_2S_6}` at 230 K from X-ray diffuse scattering. Each
Cu occupies one of two sites, up or down in its octahedron (2.74 Å
apart); the model refines their occupancy correlations to 24 Å, and the
displacements of the S atoms in response to the Cu occupancy (a
size effect on the neighbours) to 12 Å. The same refinement without the
interface is ``examples/cucrp2s6_figure.py``.

Files (under ``CuCrP2S6_230K``):

- ``CuCrP2S6.cif``: average structure, :math:`C2/c`, with the split Cu site
- ``CuCrP2S6_230K_norm.nxs``: the normalized 230 K volume

Step 1: Load the average structure
----------------------------------

In the **Structure** application, click **Load CIF** and choose
``CuCrP2S6.cif``.

.. figure:: CuCrP2S6_structure_cif.png
   :align: center

   CuCrP\ :sub:`2`\ S\ :sub:`6` loaded from the CIF.

Step 2: Build the pair model
----------------------------

On the **Pair Model** tab:

- Set the **Radiation** to **X-ray**: the form factors
  :math:`r_e f(Q)` of the CIF ions replace the scattering lengths.
- Check only **Cu1** in the site table, and the **Occupancy** channel.
- Enter the **Neighbour sites** ``S1 S2 S3`` to 12 Å: one
  symmetry-allowed displacement vector of each S neighbour per pair orbit
  with a Cu site, coupled to the Cu occupancy. No mode of the
  :math:`\mathrm{PS_3}` units is assumed.
- Set the **Pair range** to 24 Å and the **Cluster distance** to 3 Å,
  which groups the up and down Cu sites of an octahedron (one of them is
  occupied), and click **Build Model** (1,039 coefficients, 794 free).

.. figure:: CuCrP2S6_structure_model.png
   :align: center

   Cu occupancy and S size-effect channels.

Step 3: Load the data
---------------------

In the **Data** application, set **Data** to the normalized volume and
click **Load NXS**. Then:

- **|Q|** from 0.6 Å\ :sup:`-1`, **Bragg radius** 0.25 Å\ :sup:`-1`
  (the peaks are elongated with strong tails), and **Tukey fences** 1.5
  on the **Data**.
- **Exclude rods** along **l** at ``h+k=2n, k≠3n`` ± 0.05, 0.1 r.l.u.:
  the stacking-fault rods, which the pair model of one stacking does not
  describe.
- **Merge**: one per orbit (symmetrized data); **Held out** 0.5.

The status bar warns that the CIF cell differs slightly from the lattice
of the data; the refinement uses the CIF cell, as the paper does.

.. figure:: CuCrP2S6_data_load.png
   :align: center

   The 230 K volume loaded.

Step 4: Sample
--------------

Click **Sample**. On the :math:`(h,k,0)` plane the rods appear as masked
spots between the Bragg peaks.

.. figure:: CuCrP2S6_data_sample.png
   :align: center

   Observations and masks on the :math:`(h,k,0)` plane.

Step 5: Refine
--------------

In the **Refinement** application, use the **Radial** background with
knots every 0.5 Å\ :sup:`-1` and a **Smoothness** :math:`\lambda` of 0.3,
which removes the model's peaks under the masked Bragg bins at a cost of
0.002 in the held-out :math:`\chi^2/N`. Click **Refine Correlations**:
the held-out :math:`\chi^2/N` is 3.05.

.. figure:: CuCrP2S6_refinement_fit.png
   :align: center

   Observed, calculated and residual intensity on :math:`(h,k,0)`.

Step 6: Correlations
--------------------

The **Channel** selector switches between the Cu occupancy correlations,
shown as correlation coefficients, and the S size effect. The **Slice**
tab at :math:`(0,0,1)\cdot[x,y,z] = 0` shows the in-plane occupancy
pattern.

.. figure:: CuCrP2S6_correlations_slice.png
   :align: center

   Cu occupancy correlation coefficients in the layer.

.. figure:: CuCrP2S6_correlations_shells.png
   :align: center

   Occupancy correlations against distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, recalculate **Axis 1/2** at 0, the
:math:`(h,k,0)` plane.

.. figure:: CuCrP2S6_recalculation.png
   :align: center

   Data and model on :math:`(h,k,0)`.
