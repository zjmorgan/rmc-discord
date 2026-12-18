rmc-discord documentation
=========================

*discord* (noun): a lack of harmony or agreement.

rmc-discord refines pair correlations in single crystals directly against
their diffuse scattering. The diffuse intensity is linear in the
symmetry-reduced pair correlations, so they are fit by constrained least
squares against the measured bins, with no supercell and no Monte Carlo.
It provides:

- A graphical user interface (GUI) for the whole workflow: average
  structure, pair model, data, refinement, correlations, and recalculation
- Occupancy covariances, size effect, displacement, magnetic (isotropic or
  tensor), and rigid-layer stacking correlations, alone or combined
- Refinement against neutron or X-ray volumes with exact bin averaging, a
  smooth background, twin domains, and held-out validation
- Participation scans that select which sites or units are correlated
- Refined correlations with uncertainties, and recalculated diffuse
  scattering
- Step-by-step tutorials on real data

The earlier reverse Monte Carlo engine is kept in the package
(``rmc_discord.engine``) but is no longer used by the GUI.

Core libraries and technologies:

- Python 3
- NumPy, SciPy, and Numba for scientific computation
- Mantid for reading reduced neutron data
- FINUFFT (optional) for fast recalculation
- qtpy for the cross-platform GUI, styled as in NeuXtalViz
- PyVista for 3D visualization
- Matplotlib for plotting
- Sphinx for documentation

Citation
--------

If you use rmc-discord in your work, please cite:

Z. J. Morgan, H. D. Zhou, B. C. Chakoumakos, and F. Ye, "*rmc-discord*:
reverse Monte Carlo refinement of diffuse scattering and correlated
disorder from single crystals," *J. Appl. Cryst.* **54**\ (6), 1867-1885
(2021). https://doi.org/10.1107/S1600576721010141

.. code-block:: bibtex

   @article{morgan2021rmcdiscord,
     author  = {Morgan, Zachary J. and Zhou, Haidong D. and Chakoumakos, Bryan C. and Ye, Feng},
     title   = {{rmc-discord}: reverse {Monte Carlo} refinement of diffuse scattering and correlated disorder from single crystals},
     journal = {Journal of Applied Crystallography},
     volume  = {54},
     number  = {6},
     pages   = {1867--1885},
     year    = {2021},
     doi     = {10.1107/S1600576721010141}
   }

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   source/installation
   source/rmc_discord.tutorials
   source/background
   source/modules
