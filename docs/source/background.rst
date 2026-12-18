Background
==========

Diffuse scattering and pair correlations
----------------------------------------

Diffuse scattering comes from the deviations of a crystal from its average
structure: magnetic moments without long-range order, sites occupied by
different species or left vacant, and atoms displaced from their average
positions. Its intensity is the Fourier transform of the *pair
correlations* of these deviations, averaged over the sample.

.. figure:: diffuse-scattering-and-disorder.svg
   :align: center
   :width: 512px

   Magnetic, occupational, and displacive disorder and their diffuse
   scattering.

rmc-discord refines these correlations directly. No configuration of atoms
or spins is built: the ensemble-averaged diffuse intensity is a linear
function of the pair correlations, so they are fitted to the measured
intensities by constrained linear least squares in a single step, each
with an uncertainty.

Pair correlations
-----------------

Site :math:`i` of the average structure, at fractional coordinates
:math:`\boldsymbol{x}_i`, is occupied with probability
:math:`c_i=\langle n_i\rangle` (:math:`n_i\in\{0,1\}`) by an atom of
scattering length :math:`b_i`, displaced by :math:`\boldsymbol{u}_i`. A
pair :math:`p=(i,j,\boldsymbol{R})` joins site :math:`i` in the origin cell
to site :math:`j` in the cell at lattice translation :math:`\boldsymbol{R}`,
with pair vector

.. math::

   \boldsymbol{d}_p=\boldsymbol{R}+\boldsymbol{x}_j-\boldsymbol{x}_i .

With the occupation fluctuations :math:`\delta n_i=n_i-c_i` and the
displacements of present atoms :math:`\boldsymbol{v}_i=n_i\boldsymbol{u}_i`,
the structural pair correlations are

.. math::

   C_p=\langle\delta n_i\,\delta n_j\rangle,\qquad
   \boldsymbol{\sigma}_p=\langle\delta n_i\,\boldsymbol{v}_j\rangle
   -\langle\boldsymbol{v}_i\,\delta n_j\rangle,\qquad
   V_p=\langle\boldsymbol{v}_i\,\boldsymbol{v}_j^\mathsf{T}\rangle,

the occupancy covariance, the size effect, and the displacement
correlation. For magnetic moments, with unit spins
:math:`\hat{\boldsymbol{S}}`, the correlation is the tensor
:math:`V^S_p=\langle\hat{\boldsymbol{S}}_i\hat{\boldsymbol{S}}_j^\mathsf{T}\rangle`,
or, if isotropic, :math:`C^S_p=\langle\hat{\boldsymbol{S}}_i\cdot\hat{\boldsymbol{S}}_j\rangle`.

Signs are read as follows. Each sketch shows one pair of a configuration,
from site :math:`i` at :math:`\boldsymbol{x}_i` to site :math:`j` (ringed)
at :math:`\boldsymbol{R}+\boldsymbol{x}_j`; the correlation is the average
of such contributions over all pairs of the orbit.

- :math:`C_p>0`: the two sites tend to be occupied, or vacant, together;
  :math:`C_p<0`: one tends to be occupied when the other is vacant.

.. figure:: pair-correlations-occupational.svg
   :align: center
   :width: 512px

   Occupancy correlations: one site vacant (dotted), left, or both
   occupied, right.

- :math:`C^S_p>0`: ferromagnetic alignment; :math:`C^S_p<0`:
  antiferromagnetic.

.. figure:: pair-correlations-magnetic.svg
   :align: center
   :width: 512px

   Spin correlations: antiparallel, left, and parallel, right.

- :math:`V_p`: positive along a direction means cooperative displacements
  along it, negative anti-cooperative; its trace is
  :math:`\langle\boldsymbol{v}_i\cdot\boldsymbol{v}_j\rangle`.

.. figure:: pair-correlations-displacive.svg
   :align: center
   :width: 512px

   Displacement correlations: atoms displaced (solid) from their average
   positions (dotted) in opposite directions, left, or the same direction,
   right.

- :math:`\boldsymbol{\sigma}_p`: with
  :math:`\hat{\boldsymbol{d}}_p\cdot\boldsymbol{\sigma}_p>0`, atoms move
  towards a vacant neighbour and away from an occupied one; with
  :math:`\hat{\boldsymbol{d}}_p\cdot\boldsymbol{\sigma}_p<0`, the
  reverse.

.. figure:: pair-correlations-structural.svg
   :align: center
   :width: 512px

   Size effect: site :math:`i` vacant (:math:`\delta n_i<0`), and the atom
   on site :math:`j` displaced away from it, left, or towards it, right.

Occupancy covariances are bounded by

.. math::

   \max(0,\,c_i+c_j-1)-c_ic_j\;\le\;C_{ij}\;\le\;\min(c_i,c_j)-c_ic_j .

These bounds are checked, not imposed: a refined value outside them cannot
come from any arrangement of atoms with the given occupancies, and usually
points to a missing contribution (background, occupancies, or a channel).
By default the correlations tab shows occupancy correlations as
correlation coefficients,
:math:`\alpha_p=C_p/[c_i(1-c_i)c_j(1-c_j)]^{1/2}`.

The linear model
----------------

With uncorrelated harmonic thermal motion, giving Debye-Waller factors
:math:`e^{-W_i}=\exp(-\tfrac12\boldsymbol{Q}^\mathsf{T}U_i\boldsymbol{Q})`,
and to first order in the correlated displacements, the diffuse intensity
at Miller indices :math:`\boldsymbol{h}` is

.. math::

   I(\boldsymbol{h})=s\sum_k A_k(\boldsymbol{h})\,c_k
   +\sum_m B_m(\boldsymbol{h})\,\beta_m ,

a sum over pair orbits :math:`k` (below) with coefficients :math:`c_k`, a
scale :math:`s`, and a smooth background with coefficients
:math:`\beta_m`. The occupancy columns are

.. math::

   A_k(\boldsymbol{h})=\sum_{p\in k}b_ib_j\,e^{-W_i-W_j}
   \cos(2\pi\,\boldsymbol{h}\cdot\boldsymbol{d}_p)\,\beta(\boldsymbol{d}_p).

The size effect adds terms in
:math:`-(\boldsymbol{Q}\cdot\boldsymbol{\sigma}_p)\sin(2\pi\,\boldsymbol{h}\cdot\boldsymbol{d}_p)`,
antisymmetric about each Bragg position. Correlated displacements add terms
in
:math:`(\boldsymbol{Q}^\mathsf{T}V_p\boldsymbol{Q})\cos(2\pi\,\boldsymbol{h}\cdot\boldsymbol{d}_p)`,
growing as :math:`|\boldsymbol{Q}|^2`. For X-rays,
:math:`b_i\to r_ef_i(|\boldsymbol{Q}|)`.

For unpolarized neutrons, only the moment components perpendicular to
:math:`\boldsymbol{Q}` scatter:

.. math::

   I_{\text{mag}}(\boldsymbol{h})=\sum_p a_ia_j\,e^{-W_i-W_j}
   \operatorname{tr}\!\left[(\mathbf{1}-\hat{\boldsymbol{Q}}\hat{\boldsymbol{Q}}^\mathsf{T})V^S_p\right]
   \cos(2\pi\,\boldsymbol{h}\cdot\boldsymbol{d}_p)\,\beta(\boldsymbol{d}_p),

with magnetic amplitudes :math:`a_i=p_m\mu_if^m_i(Q)`,
:math:`p_m=2.695` fm. For isotropic correlations the angular factor is
:math:`\tfrac23C^S_p`.

Bin averaging
^^^^^^^^^^^^^

A measured volume is a histogram. Averaging each pair term over a bin of
widths :math:`\Delta w_a` along the grid axes multiplies it by

.. math::

   \beta(\boldsymbol{d})=\prod_a\operatorname{sinc}\!\left(\Delta w_a\,(P^\mathsf{T}\boldsymbol{d})_a\right),

where :math:`P` maps grid coordinates to Miller indices. The model is
therefore compared with the measured bins exactly, at their centres, with
no interpolation to a commensurate grid.

Absolute scale
^^^^^^^^^^^^^^

Some coefficients are fixed by the average structure:

- self pairs, :math:`C_{ii}=c_i(1-c_i)`;
- pairs within a split site, :math:`C_{ab}=c_a\delta_{ab}-c_ac_b`;
- pairs within a co-occupied rigid unit, :math:`C_{ab}=c(1-c)`;
- unit spins, :math:`C^S_{ii}=1`.

These fixed terms, together with the single-site thermal diffuse
scattering, put the refined correlations on an absolute scale without a
separate normalization of the data. For difference data, such as low
minus high temperature, the self terms cancel; the scale is then 1 and the
coefficients are on the scale of the data.

Relation to the 3D-ΔPDF
^^^^^^^^^^^^^^^^^^^^^^^

The Fourier transform of the model is a sum of Gaussians on the pair
vectors:

- occupancy correlations appear as positive or negative peaks at
  :math:`\boldsymbol{d}_p`;
- the size effect appears as a dipole;
- correlated displacements appear as a quadrupole.

The refined coefficients therefore give a model 3D-ΔPDF that can be
compared with the experimental one. The refinement itself needs neither
complete data nor the removal and filling of the Bragg positions.

Symmetry and constraints
------------------------

Correlations with the symmetry of the average structure take one value on
each orbit of pairs related by its space-group operators and by pair
reversal, :math:`(i,j,\boldsymbol{R})\to(j,i,-\boldsymbol{R})`. Pairs are
chosen by a symmetry-invariant cutoff, which can be:

- a sphere :math:`|\boldsymbol{d}|\le r_{\max}`;
- an ellipsoid with separate reaches along the cell axes;
- a cylinder along a symmetry axis, for correlations that reach far along
  chains or columns.

The size-effect vectors and displacement tensors are expanded in
symmetry-adapted bases on each orbit. They can also be restricted to a
direction or a plane.

Exact linear relations, independent of the local order, are imposed as
constraints:

- **Sum rules:** the members of a split site without vacancies hold one
  atom, so their covariances with any other site sum to zero.
- **Rigid units:** the members of a co-occupied unit (e.g. a carbonate
  group) share one occupation variable and, with displacements, one
  translation.
- **Homometric ties:** orbits whose columns are identical are tied equal.

Orbits on the same pair vectors that differ only in their prefactors (for
example the species pairs of a mixed site) are determined only as weighted
sums. Directions that leave these sums unchanged are removed, and the
tables report the weighted means.

Data symmetrized to a higher Laue group than that of the structure, and
twinned crystals, are compared with the model averaged over the twin
operators, weighted by the domain fractions.

Stacking
^^^^^^^^

Faults in the stacking of identical rigid layers give diffuse rods along
the stacking direction. They are described by registry correlations
:math:`g_\Delta(\boldsymbol{E})`: the excess probability, over the
long-range average, that two layers :math:`\Delta` apart are offset
laterally by :math:`\boldsymbol{E}`. Each offset contributes
:math:`|F_L|^2\cos2\pi(\boldsymbol{h}\cdot\boldsymbol{E}+L\Delta/n_\ell)`,
where :math:`F_L` is the structure factor of one layer and
:math:`n_\ell` is the number of layers per cell. The model is again linear,
with one coefficient per symmetry orbit of offsets and layer separations.
The rods are given a Gaussian in-plane profile with coherence length
:math:`\xi`.

Refinement
----------

Observations
^^^^^^^^^^^^

Bins are used as measured. The following are masked:

- positions near Bragg reflections, and optionally near the strongest
  ones only;
- a :math:`|\boldsymbol{Q}|` range or a box in :math:`h`, :math:`k`,
  :math:`l`;
- powder rings and outliers;
- rods.

Symmetrized data are reduced to the fundamental domain of their Laue
group, so that every independent bin enters once. The background is a
piecewise-linear function of :math:`|\boldsymbol{Q}|` on knots, or a
polynomial in :math:`|\boldsymbol{Q}|^2`, unless a measured background is
subtracted.

Least squares
^^^^^^^^^^^^^

With the constraints solved once,
:math:`\boldsymbol{c}=\boldsymbol{c}_0+N\boldsymbol{\theta}`, where
:math:`\boldsymbol{c}_0` holds the fixed values, the model is linear in the
scale, the free coefficients, and the background. It is refined against
intensities :math:`y_n` with uncertainties :math:`\sigma_n` in one weighted
least-squares step. The normal equations

.. math::

   G=X^\mathsf{T}\Sigma^{-1}X,\qquad
   \boldsymbol{g}=X^\mathsf{T}\Sigma^{-1}\boldsymbol{y}

are accumulated over tiles of observations, so memory grows with the
number of parameters, not the number of bins; millions of bins are
routine. Nearly singular directions are discarded, and an optional ridge
and a smoothness penalty damp nearly collinear orbits. Uncertainties on
the coefficients follow from the covariance of the solution.

Model selection on held-out data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A random fraction of the observations is held out and never fitted. Its
normal equations are accumulated in the same pass, and the reduced
:math:`\chi^2` of a solution on them,
:math:`\chi^2_{\text{held}}`, is the criterion for choosing the pair range,
the channels, and the constraints.

Every smaller model is a subset of the columns of the largest one, so its
equations are sub-blocks of the same matrices. A *participation scan*,
which switches groups of sites (units) on and off in every combination,
therefore costs no further pass over the data. It ranks which sites
take part in the correlations.

Conventions
-----------

In crystal coordinates, a real-space vector is

.. math::

   \boldsymbol{r}=u\boldsymbol{a}+v\boldsymbol{b}+w\boldsymbol{c}

and a reciprocal lattice vector is

.. math::

   \frac{\boldsymbol{Q}}{2\pi}=h\boldsymbol{a}^\ast+k\boldsymbol{b}^\ast+l\boldsymbol{c}^\ast.

The Cartesian axes follow the Busing-Levy convention, as in Mantid:
:math:`x` lies along :math:`\boldsymbol{a}^\ast`, :math:`y` is in the
plane of :math:`\boldsymbol{a}^\ast` and :math:`\boldsymbol{b}^\ast`,
and :math:`z` lies along :math:`\boldsymbol{c}`, so that
:math:`\boldsymbol{Q}=2\pi B\,(h,k,l)^\mathsf{T}`.
