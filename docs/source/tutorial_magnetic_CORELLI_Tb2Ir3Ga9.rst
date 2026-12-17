Anisotropic Spin Correlations of Tb2Ir3Ga9
==========================================

This tutorial refines the spin correlations of the Tb honeycomb layers of
:math:`\mathrm{Tb_2Ir_3Ga_9}` at 18 K, above :math:`T_N = 12.5` K,
measured on CORELLI. The moments are anisotropic, so the model refines
the symmetric spin tensor :math:`\langle S_i^\alpha S_j^\beta\rangle` of
each pair orbit rather than the scalar product. The magnetic scattering
is the 18 K - 75 K difference. The same refinement without the
interface is ``examples/tb2ir3ga9_figure.py``.

Files (under ``Tb2Ir3Ga9``):

- ``Tb2Ir3Ga9.cif``: average structure, :math:`Cmcm`
- ``Tb2Ir3Ga9_18K_..._data.nxs`` and ``..._norm.nxs``: 18 K counts and normalization
- ``Tb2Ir3Ga9_75K_..._data.nxs`` and ``..._norm.nxs``: 75 K counts and normalization

Step 1: Load the average structure
----------------------------------

In the **Structure** application, click **Load CIF** and choose
``Tb2Ir3Ga9.cif``.

.. figure:: Tb2Ir3Ga9_structure_cif.png
   :align: center

   Tb\ :sub:`2`\ Ir\ :sub:`3`\ Ga\ :sub:`9` loaded from the CIF.

Step 2: Build the pair model
----------------------------

On the **Pair Model** tab:

- Uncheck **Occupancy**; choose the **Tensor** magnetic model with
  **Difference data**, and check **Free self term**: the crystal-field
  populations of Tb\ :sup:`3+` change between 18 and 75 K, so the
  single-ion term of the two temperatures need not cancel. Its
  anisotropic form, :math:`\operatorname{tr}V - \hat{\mathbf{Q}}^\mathsf{T}V\hat{\mathbf{Q}}`,
  is refined with the pairs.
- Check **Tb3** with Tb\ :sup:`3+` as a free ion (:math:`J = 6`,
  9.72 :math:`\mu_\mathrm{B}`, :math:`g = 1.5`).
- Set the **Pair range** to 18 Å and click **Build Model** (431
  coefficients).

.. figure:: Tb2Ir3Ga9_structure_model.png
   :align: center

   The spin-tensor model to 18 Å.

Step 3: Load the data and set the twins
---------------------------------------

In the **Data** application, set **Data** and **Normalization** to the
18 K files and **Background** and **Background norm.** to the 75 K files,
and click **Load NXS**. The status bar warns that the CIF cell differs
slightly from the lattice of the data; the refinement uses the CIF cell,
as the paper does.

The orthorhombic crystal has three domains rotated by 120° about
:math:`c`, with fractions 0.14, 0.12 and 0.74 (from the Bragg peaks at
75 K). On the **Symmetry & Twins** tab, set the fractions and add the
domains ``120 [0,0,1]`` and ``240 [0,0,1]`` (axis-angle form, degrees
about a lattice direction). With unequal fractions the 2-folds about
:math:`a` and :math:`b` swap two domains, so they no longer merge bins:
the table keeps the four operators of :math:`2/m` about :math:`c`.

.. figure:: Tb2Ir3Ga9_data_twins.png
   :align: center

   Three twin domains and the operators that merge bins.

On the **Load & Sample** tab:

- Keep the whole :math:`|Q|` range; **Bragg radius** 0.2 Å\ :sup:`-1`.
- **Tukey fences** 1.5 on the **Background and data**, with a data
  radius of 0.25 Å\ :sup:`-1`: the fences of the 75 K peaks, and also
  of the difference itself, which catches peaks that do not subtract
  (lattice contraction, extinction and Debye-Waller changes between the
  temperatures).
- **Merge**: mean of equivalents; **Held out** 0.5.

.. figure:: Tb2Ir3Ga9_data_load.png
   :align: center

   The difference loaded.

Step 4: Sample
--------------

Click **Sample**. The :math:`(h,0,l)` plane shows the magnetic rods along
:math:`l` and the masked bins.

.. figure:: Tb2Ir3Ga9_data_sample.png
   :align: center

   Observations and masks on the :math:`(h,0,l)` plane.

Step 5: Refine
--------------

In the **Refinement** application, use the **Radial** background with
knots every 0.9 Å\ :sup:`-1`, a **Relative ridge** of :math:`10^{-6}` and
a **Smoothness** :math:`\lambda` of 0.1 along x, y, z, and click **Refine
Correlations**: the held-out :math:`\chi^2/N` is 2.00.

.. figure:: Tb2Ir3Ga9_refinement_fit.png
   :align: center

   Observed, calculated and residual intensity on the :math:`(h,0,l)` plane.

Step 6: Correlations
--------------------

The **Spin** channel shows :math:`\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle`,
the trace of each refined tensor. The **Slice** tab at
:math:`(0,0,1)\cdot[x,y,z] = 0` shows the correlations in the honeycomb
layer: antiparallel nearest neighbours (Néel), as in the order below
:math:`T_N`. The **Shells** tab shows them against distance.

.. figure:: Tb2Ir3Ga9_correlations_slice.png
   :align: center

   Spin correlations in the honeycomb layer.

.. figure:: Tb2Ir3Ga9_correlations_shells.png
   :align: center

   Spin correlations against distance.

Step 7: Recalculate
-------------------

In the **Recalculation** application, recalculate **Axis 1/2** at 0, the
:math:`(h,0,l)` plane.

.. figure:: Tb2Ir3Ga9_recalculation.png
   :align: center

   Data and model on the :math:`(h,0,l)` plane.
