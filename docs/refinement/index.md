# **Reverse Monte Carlo refinement**

To calculate the diffuse scattering intensity from a disordered structure, a supercell is first generated corresponding to the average structure. Next, initially random disorder is introduced with magnetic moments or site occupancies and/or atomic displacements. The diffuse scattering intensity is then calculated from the <em>deviations</em> from the <em>average</em> structure.

<p align="center">
<img src="reverse-monte-carlo.svg" alt="reverse Monte Carlo" width="512">
<br />
Illustration of generating a supercell with disorder
</p>

The reverse Monte Carlo refinement methodology is bases on the Metropolis algorithm. The chi-square goodness of fit is used as the system energy which is a measure of the closeness of the calculated to the experimentally obtained diffuse scattering intensity

\\[\chi^2=\sum_{\pmb{Q}}\bigg[\frac{I_{\text{calc}}(\pmb{Q})-I_{\text{expt}}(\pmb{Q})}{\sigma_{\text{expt}}(\pmb{Q})}\bigg]^2.\\]

The acceptance ratio $$\alpha$$ follows a Boltzmann distribution

\\[\alpha=e^{-\beta\Delta{\chi^2}}\\]

which gives the likelihood of a bad move being accepted with energy change $$\Delta{\chi^2}$$ with inverse system temperature $$\beta$$. The temperature of the system is cooled according to a function analogous to Newton's law of cooling

\\[T=T_0e^{-\lambda t}\\]

where $$T_0$$ is the temperature prefactor and $$\lambda$$ is the decay constant.

### Interpreting a magnetic refinement

Magnetic neutron intensity depends on the component of the magnetic structure
factor perpendicular to the measured scattering vector. A restricted set of
scattering directions can therefore admit different spin correlations with the
same intensities. For example, on a line parallel to the z axis the longitudinal
spin components are invisible. Reversing every spin also preserves the
unpolarized magnetic intensity.

The magnetic fit profiles a nonnegative intensity scale and a constant
background against the measured voxels. Multiplying every moment by the same
factor multiplies the calculated intensity by the square of that factor. A free
intensity scale can absorb this change exactly. Absolute moment magnitudes
therefore require an external scale or independently supplied moments.

The displayed chi-square is a sum over measured voxels. Its numerical size
depends on the experimental variances, the mask and the number of points.
Annealing temperature controls move acceptance during optimization.

Finite negative and zero background-subtracted measurements contribute when
their variance is positive and the voxel is unmasked. Rebinning groups input
voxels into disjoint bins with uniformly spaced centroids. For an average of
$$n$$ independent measurements, the variance of the bin mean is the sum of the
input variances divided by $$n^2$$. A bin containing an invalid voxel is masked.
Correlations already present in the original experimental data require
additional information beyond the per-voxel variances supplied in the input.

The moment correlation measures the cosine of the angle between nonzero spins.
For independent refinements of the same data, the standard error of the mean
correlation describes variation across those refinements. Estimating that
variation requires at least two independent runs. An experimental confidence
interval additionally requires a model of measurement uncertainty and evidence
that the measured reciprocal-space coverage constrains the reported quantity.
