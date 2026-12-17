rmc-discord tutorials
=====================

Each tutorial goes through the five applications of the interface in
order, listed in the sidebar of the main window:

1. **Structure**: load the average structure from a CIF, check the
   disordered sites, choose the correlations to refine, and build the
   pair model.
2. **Data**: load the reduced diffuse scattering volume, mask the Bragg
   peaks and other regions, merge equivalent bins, and hold out a
   fraction of the observations for validation.
3. **Refinement**: refine the pair correlations and a smooth background
   against the observations, and compare the model with the data on a
   plane.
4. **Correlations**: inspect the refined correlations on a real-space
   slice, as shells against distance, or along a line.
5. **Recalculation**: calculate a plane of the diffuse scattering from
   the refined correlations and compare it with the data.

An application becomes available once the ones it needs are done; a check
mark shows the finished ones. Each tutorial uses the settings of the
script in ``examples/`` that produced the corresponding figure of the
paper, and its screenshots are made by the matching scenario in
``tests/applications/``. The structural cases come first, then the
magnetic ones; Tb\ :sub:`5`\ Ru\ :sub:`6`\ Sn\ :sub:`18` and bixbyite
are the benchmarks of each group.

.. toctree::
   :maxdepth: 1
   :caption: Structural correlations:

   tutorial_occupational_TOPAZ_Tb5Ru6Sn18
   tutorial_occupational_CORELLI_Carbonate
   tutorial_occupational_Xray_CuCrP2S6
   tutorial_stacking_CORELLI_RuCl3

.. toctree::
   :maxdepth: 1
   :caption: Magnetic correlations:

   tutorial_magnetic_CORELLI_Bixbyite
   tutorial_magnetic_CORELLI_CrCl3
   tutorial_magnetic_CORELLI_Tb2Ir3Ga9
