r"""
Pair-correlation model of a structure: channels, constraints, fit, output.

A :class:`PairModel` turns a :class:`ModelSpec` into column blocks, one
per correlation channel:

* ``occupancy``: covariances :math:`\langle\delta n_i \delta n_j\rangle`
  per pair orbit; within-cluster values are fixed by the average
  structure (they set the absolute scale), sum rules of exclusive
  clusters, rigid units and homometric ties are imposed;
* ``size effect``: occupation-displacement vectors (first order);
* ``displacement``: symmetric displacement tensors (second order);
* ``spin``: isotropic :math:`\langle\hat{\mathbf{S}}_i\cdot
  \hat{\mathbf{S}}_j\rangle` per orbit or symmetric spin tensors, with
  unit self correlation fixing the scale (or left out for difference
  data, where the paramagnetic self term cancels).

Design columns are generated tile by tile and reduced to normal
equations (:mod:`rmc_discord.pairs.normal`), so large volumes fit in
memory; held-out observations give the validation :math:`\chi^2`.
"""

from dataclasses import dataclass, field

import numpy as np

from rmc_discord.pairs.constraints import (
    Parameterization,
    affine_parameterization,
    collapse_parameterization,
    collapse_rows,
    field_groups,
    homometric_groups,
    parameterize,
    self_trace_rows,
    stack_parameterizations,
    sum_rule_rows,
    tie_rows,
    unit_rows,
    vector_groups,
)
from rmc_discord.pairs.correlations import fixed_cluster_orbits
from rmc_discord.pairs.design import (
    design_matrix,
    displacement_design_matrix,
    magnetic_amplitude,
    magnetic_design_matrix,
    size_effect_design_matrix,
    structural_channels,
    structural_design,
)
from rmc_discord.pairs.normal import (NormalEquations, accumulate, accumulate_poisson, column_coefficients,
                                     held_out_chi2, parameter_transform, refine_normal)
from rmc_discord.pairs.output import to_correlations
from rmc_discord.pairs.refine import background_basis, radial_background_basis
from rmc_discord.pairs.rules import find_clusters
from rmc_discord.pairs.units import unit_pairs
from rmc_discord.pairs.selection import coset_operators
from rmc_discord.pairs.twins import domain_operators
from rmc_discord.pairs.symmetry import (
    PairOrbits,
    coefficient_slots,
    pair_orbits,
    rigid_unit_tensor_rows,
    rigid_unit_vector_rows,
    tensor_orbits,
    vector_orbits,
)

CHANNELS = ("occupancy", "size effect", "displacement", "spin")


def range_label(r_max):
    """``"12 Å"`` for a spherical pair range, ``"12 × 12 × 30 Å"`` for one per axis."""
    r = np.atleast_1d(np.asarray(r_max, dtype=float))
    if np.all(r == r[0]):
        return f"{r[0]:g} Å"
    return " × ".join(f"{v:g}" for v in r) + " Å"


def _add_row(par, row, tol=1e-10):
    r"""
    Parameterization with one more homogeneous constraint ``row @ c = 0``.

    With :math:`\mathbf{c} = \mathbf{c}_0 + N\boldsymbol{\theta}` the
    constraint restricts :math:`\boldsymbol{\theta}` to the null space of
    :math:`\mathbf{r}N` (shifted to satisfy it), giving the same subspace
    as re-solving all rows. ``None`` if the row removes no free direction.
    """

    rN = row @ par.N
    norm2 = rN @ rN
    if norm2 <= (tol * np.linalg.norm(row)) ** 2:
        return None
    shift = -(row @ par.c0) / norm2 * rN
    return Parameterization(par.c0 + par.N @ shift, _complement(par.N, rN), par.residual)


class FitCancelled(Exception):
    """Raised by :meth:`PairModel.fit` when its ``cancelled`` callback returns true."""


def _collinear(G, tol, chunk=2048):
    """Column pairs ``i < j`` of a Gram matrix with correlation beyond ``1 - tol`` in magnitude, and the correlations."""
    d = np.sqrt(np.maximum(np.diag(G), 1e-300))
    I, J, C = [], [], []
    for start in range(0, len(G), chunk):
        rows = slice(start, start + chunk)
        corr = G[rows] / np.outer(d[rows], d)
        i, j = np.nonzero(np.abs(corr) > 1 - tol)
        i = i + start
        keep = j > i
        I.append(i[keep]), J.append(j[keep]), C.append(corr[i[keep] - start, j[keep]])
    cat = lambda x, t: np.concatenate(x) if x else np.zeros(0, t)
    return cat(I, int), cat(J, int), cat(C, float)


def _complement(N, v):
    r"""
    ``N Z`` with ``Z`` an orthonormal basis of the complement of ``v``.

    A Householder reflection :math:`H = I - 2\mathbf{u}\mathbf{u}^\mathsf{T}`
    taking :math:`\hat{\mathbf{v}}` to :math:`\mathbf{e}_1` has its other
    columns orthonormal and orthogonal to :math:`\mathbf{v}`, so
    :math:`NH` without its first column costs :math:`O(nk)` instead of the
    :math:`O(nk^2)` of a null-space basis from an SVD.
    """

    v = np.asarray(v, float) / np.linalg.norm(v)
    u = v.copy()
    u[0] -= 1.0 if v[0] <= 0 else -1.0  # reflect onto -e1 or e1, avoiding cancellation
    nu = np.linalg.norm(u)
    if nu < 1e-15:  # v is already +-e1
        return N[:, 1:].copy()
    u /= nu
    return (N - 2.0 * np.outer(N @ u, u))[:, 1:]


@dataclass
class ModelSpec:
    """
    What is refined.

    Attributes
    ----------
    active : list of str
        Labels of the sites with occupational/displacive disorder
        (default: the partially occupied ones).
    r_max : float or tuple
        Pair range in Angstrom, or ``(r_a, r_b, r_c)`` for an ellipsoidal
        range with those reaches along a, b and c (see ``pair_orbits``).
    cylinder : tuple or None
        ``(axis, radius, half_length)`` for long pairs along a chain.
    cluster_distance : float
        Distance (A) grouping split sites and rigid units.
    occupancy, size_effect, displacement : bool
        Channels on the active sites.
    axis : tuple or None
        Restrict displacements to a fractional direction [uvw].
    plane : tuple or None
        Restrict displacements to the lattice plane (hkl).
    magnetic : {None, "isotropic", "tensor"}
        Spin channel.
    magnetic_sites : list of str
        One label per magnetic position (e.g. ``"Fe1"`` of Fe1/Mn1).
    ions : dict
        ``{label: ion}`` or ``{label: [(fraction, ion), ...]}``.
    moments, g : dict
        ``{ion: moment}`` (Bohr magnetons) and ``{ion: g}``.
    difference : bool
        Difference data: the magnetic self term cancels and is left out.
    free_self : bool
        With ``difference``, keep the magnetic self orbits as free
        coefficients instead: the self term of two temperatures need not
        cancel when the single-ion anisotropy (crystal-field populations)
        changes between them. With the tensor model this is the
        anisotropic form factor :math:`\\operatorname{tr}V -
        \\hat{\\mathbf{Q}}^{\\mathsf{T}}V\\hat{\\mathbf{Q}}` of the self
        tensor, which a radial background cannot absorb.
    thermal : bool
        Debye-Waller factors from the CIF ADPs.
    radiation : {"neutron", "xray"}
        Neutron scattering lengths, or X-ray form factors :math:`r_e
        f(Q)` of the CIF type symbols (with their charges, e.g.
        ``"Cr3+"``; International Tables C 6.1.1, the neutral atom when an
        ion is not tabulated). No spin channel with X-rays.
    extra : tuple
        Extra Laue operators of the data (e.g. ``("y, x, z",)``).
    collapse : bool
        Refine one value per set of pair vectors: orbits with the same
        vectors (e.g. C2-C2 and O8-O8 between two carbonate units, or
        Fe1-Fe1 and Fe2-Fe2 at the same separation) differ only by their
        amplitude prefactor, so only their weighted sum is determined.
        Tables report the weighted mean of each group. The size-effect and
        displacement coefficients of site pairs on one set of pair vectors
        (e.g. the species pairs of a mixed site) are collapsed likewise.
    self_term : bool
        With the displacement channel, add the single-site thermal
        diffuse scattering as a fixed term from the average structure,
        :math:`b_i b_j c\\,(1 - e^{-W_i - W_j})\\cos(2\\pi\\mathbf{h}\\cdot
        \\mathbf{d})` for each atom with itself and for the pairs of a
        rigid (co-occupied) unit, which are present together and move
        together. It is exact for Gaussian motion, sets the absolute scale
        of displacement-only models, and leaves the displacement
        coefficients to pairs of different atoms.
    neighbours : list of str or None
        Fully occupied sites whose displacements respond to the occupancy
        of the active sites: the size-effect vectors
        :math:`\\langle \\delta n_i(\\mathbf{0})\\,\\mathbf{u}_j(\\mathbf{R})
        \rangle` of every active-neighbour pair, one symmetry-allowed
        vector basis per orbit (channel ``"neighbour size effect"``). No
        mode of the neighbours is assumed: the breathing, translation or
        rotation of a unit such as \\ce{PS3} are special cases.
    neighbour_r_max : float or None
        Pair range (A) of that channel (default ``r_max``).
    size_r_max : float or None
        Pair range (A) of the size-effect and displacement channels of the
        active sites (default ``r_max``): occupancy correlations can reach
        further than the displacements they drive.
    size_cylinder : tuple or None
        ``(axis, radius, half_length)``: keep the size-effect and
        displacement channels to pairs inside this cylinder (e.g. one
        chain), while occupancy keeps the full range.
    factor_units : bool
        Sum the pairs between co-occupied units through unit structure
        factors (:mod:`rmc_discord.pairs.units`) in the refinement pass,
        one term per pair of unit centres instead of one per atom pair;
        checked against the atom-pair sums before use.
    stacking : dict or None
        Rigid-layer stacking channel
        (:func:`~rmc_discord.pairs.stacking.rigid_layer_block`): keys
        ``n_layers`` (per cell along c), ``z0`` (fractional height of a
        layer), ``delta_max`` (largest layer separation), ``xi``
        (in-plane coherence length of the rods, A) and optionally
        ``offsets`` (generators of the lateral offsets, default thirds of
        a and b) and ``sub`` (in-plane sub-samples per bin axis, 4).

    """

    active: list = None
    r_max: object = 10.0
    cylinder: tuple = None
    cluster_distance: float = 1.5
    occupancy: bool = True
    size_effect: bool = False
    displacement: bool = False
    axis: tuple = None
    plane: tuple = None
    magnetic: str = None
    magnetic_sites: list = field(default_factory=list)
    ions: dict = field(default_factory=dict)
    moments: dict = field(default_factory=dict)
    g: dict = field(default_factory=dict)
    difference: bool = False
    free_self: bool = False
    thermal: bool = True
    radiation: str = "neutron"
    extra: tuple = ()
    collapse: bool = True
    self_term: bool = True
    neighbours: list = None
    neighbour_r_max: float = None
    size_r_max: float = None
    size_cylinder: tuple = None
    factor_units: bool = True
    stacking: dict = None


@dataclass
class Block:
    """Coefficients of one channel: columns, constraints and the pairs they live on."""

    name: str
    n: int
    parameterization: Parameterization
    design: object  # design(h, widths, projection, operators) -> (m, n)
    orbits: object
    sites: object
    kind: str  # "orbit", "vector", "tensor"
    fields: object = None
    columns: np.ndarray = None  # orbit index of each column for kind "orbit"
    fixed: tuple = None  # (index, value) of fixed columns, kind "orbit"
    rows: np.ndarray = None  # homogeneous constraint rows
    amplitude: object = None  # magnetic amplitude(Q) -> (a, a2); None for nuclear channels
    groups: np.ndarray = None  # vector group of each column (collapsed channels)
    weights: np.ndarray = None  # amplitude weight of each column in its group sum
    collapse: np.ndarray = None  # rows of the determined weighted total fields (vector and tensor channels)
    report: bool = True  # False for fixed terms of the average structure (no correlation table)
    raw: tuple = None  # (rows, fixed, parameterization) before the collapse, reused while rows and fixed are these
    fast_design: object = None  # as design, with rigid units factored: valid on the constrained coefficients only

    def uncollapsed(self):
        """The parameterization of the fixed values and constraint rows before any collapse."""
        if self.raw is not None and self.raw[0] is self.rows and self.raw[1] is self.fixed:
            return self.raw[2]
        rows = self.rows
        if rows is not None and not hasattr(rows, "tocsr"):
            rows = np.asarray(rows)
        if rows is not None and not rows.shape[0]:
            rows = None
        par = parameterize(self.n, self.fixed, rows)
        self.raw = (self.rows, self.fixed, par)
        return par

    def finish(self, par):
        """The parameterization with unresolvable vector groups collapsed."""
        if self.groups is None:
            return par
        if self.collapse is not None:
            return collapse_rows(par, self.collapse)
        return collapse_parameterization(par, self.groups, self.weights)


@dataclass
class FitResult:
    """A refinement of a :class:`PairModel`."""

    refinement: object
    chi2_train: float
    chi2_test: float
    n_train: int
    n_test: int
    blocks: list
    offsets: list
    background: object
    ties: int = 0
    notes: tuple = ()  # warnings about the refinement (e.g. an undetermined scale)
    likelihood: str = "gaussian"
    stats: dict = None  # Poisson fits: deviance, Pearson chi^2, passes, floored rows
    scan: list = None  # participation scan: one dict per combination of units, best first

    def coefficients(self, name):
        """``(c, esd)`` of one channel."""
        for block, start in zip(self.blocks, self.offsets):
            if block.name == name:
                sl = slice(start, start + block.n)
                return self.refinement.c[sl], self.refinement.esd[sl]
        raise KeyError(name)


def scale_notes(refinement, parameterization, fixed=None):
    """
    Warnings about the refined scale factor.

    The scale is refined only when some coefficients are fixed (the self
    term, the exclusive pairs of a cluster); it is then set by those terms
    alone. Negative, it flips the sign of every refined coefficient; below
    three esds, their size is undetermined. Both mean a smooth background
    (or another term) reproduces what the fixed terms predict.
    """
    if fixed is not None or not np.any(parameterization.c0 != 0):
        return ()
    s, esd = refinement.scale, refinement.scale_esd
    hint = ("the background absorbs the fixed terms (self term, exclusive pairs) that set it: use a stiffer "
            "background (fewer knots, a low-degree polynomial) or hold the scale at a known value")
    if s <= 0:
        return (f"The scale refined negative (s = {s:.4g} ± {esd:.2g}), which flips the sign of every refined "
                f"coefficient: {hint}.",)
    if s < 3 * esd:
        return (f"The scale is undetermined (s = {s:.4g} ± {esd:.2g}), and with it the size of the "
                f"coefficients: {hint}.",)
    return ()


def group_means(groups, weights, c, esd, cov=None):
    """
    Weighted mean coefficient of each vector group, on every member.

    ``sum_k w_k c_k / sum_k w_k`` is what the data determine for a group;
    its uncertainty comes from the covariance of the members when given
    (otherwise the weighted mean of their uncertainties, as for fully
    correlated members).
    """

    labels, inverse = np.unique(groups, return_inverse=True)
    inverse = inverse.ravel()
    w = np.asarray(weights, float)
    sw = np.bincount(inverse, w)
    sw = np.where(np.abs(sw) > 0, sw, 1.0)
    M = np.zeros((len(labels), len(c)))
    M[inverse, np.arange(len(c))] = w / sw[inverse]
    mean = M @ c
    if cov is not None:
        err = np.sqrt(np.maximum(np.einsum("gk,kl,gl->g", M, cov, M), 0))
    else:
        err = np.abs(M) @ esd
    return mean[inverse], err[inverse]


class PairModel:
    """
    Pair-correlation channels of an average structure.

    Parameters
    ----------
    structure : rmc_discord.pairs.Structure
    spec : ModelSpec

    """

    def __init__(self, structure, spec, blocks=()):
        """``blocks``: extra :class:`Block` channels built outside the spec (e.g. rigid-layer stacking)."""
        self.structure = structure
        self.spec = spec
        if spec.radiation not in ("neutron", "xray"):
            raise ValueError(f"unknown radiation {spec.radiation!r} (neutron or xray)")
        if spec.radiation == "xray" and spec.magnetic:
            raise ValueError("no magnetic channel with X-rays")
        self.sites = structure.sites(radiation=spec.radiation)
        labels = spec.active if spec.active is not None else self.sites.partial()
        self.blocks = []
        self.info = {"radiation": spec.radiation}
        if spec.radiation == "xray":  # the form factor used for each site
            self.info["form_factors"] = dict(zip(self.sites.label, self.sites.xray_keys()))
        if labels and (spec.occupancy or spec.size_effect or spec.displacement):
            self._structural(list(labels))
        if labels and spec.neighbours:
            self._neighbours(list(labels), list(spec.neighbours))
        if spec.magnetic:
            self._magnetic()
        if spec.stacking:
            from rmc_discord.pairs.stacking import layer, rigid_layer_block

            st = dict(spec.stacking)
            lay = layer(structure, int(st["n_layers"]), float(st.get("z0", 0.0)),
                        offsets=st.get("offsets", ((1 / 3, 0), (0, 1 / 3))), radiation=spec.radiation)
            block = rigid_layer_block(structure, lay, int(st["delta_max"]), float(st["xi"]), sub=int(st.get("sub", 4)))
            self.info.update(layer_atoms=len(lay.sites.label), offsets=len(lay.offsets))
            self.blocks.append(block)
        self.blocks += list(blocks)
        if not self.blocks:
            raise ValueError("no channel to refine (no active or magnetic sites)")
        self.operators = coset_operators(structure, spec.extra) if spec.extra else None

    # ------------------------------------------------------------------

    def _structural(self, labels):
        s, st = self.spec, self.structure
        active = self.sites.select(labels)
        clusters = find_clusters(st, active, s.cluster_distance)
        orbits = pair_orbits(st, active, s.r_max, cylinder=s.cylinder)
        fixed = fixed_cluster_orbits(orbits, active, clusters)
        rows = [unit_rows(orbits, clusters), sum_rule_rows(orbits, clusters),
                tie_rows(homometric_groups(orbits, active), fixed[0])]
        rows = np.vstack([r for r in rows if len(r)]) if any(len(r) for r in rows) else None
        self.clusters, self.active = clusters, active
        self.info.update(active=labels, clusters=len(clusters), orbits=orbits.n_orbits, fixed=len(fixed[0]))
        th = s.thermal
        units = unit_pairs(orbits, active, clusters, st) if s.factor_units else None
        if units is not None:
            self.info.update(unit_pairs=len(units.centre), atom_pairs=len(orbits),
                             factored_atom_pairs=units.n_atom_pairs)
        if s.occupancy:
            par = parameterize(orbits.n_orbits, fixed, rows)
            design = lambda h, w, p, o: design_matrix(h, orbits, active, st, widths=w, projection=p, operators=o,
                                                      thermal=th)
            block = Block("occupancy", orbits.n_orbits, par, design, orbits, active, "orbit",
                          columns=np.arange(orbits.n_orbits), fixed=fixed, rows=rows)
            block.raw = (block.rows, block.fixed, par)
            if units is not None:
                block.fast_design = lambda h, w, p, o: design_matrix(h, orbits, active, st, widths=w, projection=p,
                                                                     operators=o, thermal=th, units=units)
            if s.collapse:
                reps = orbits.representatives()
                block.groups, mult = vector_groups(orbits, active, exclude=fixed[0])
                block.weights = mult * active.b[orbits.i[reps]] * active.b[orbits.j[reps]]
                block.parameterization = block.finish(par)
            self.blocks.append(block)
        exclude = np.asarray(fixed[0], int)
        if s.size_r_max is not None:  # displacive channels only out to size_r_max
            far = np.flatnonzero(np.asarray(orbits.distance) > s.size_r_max + 1e-6)
            exclude = np.union1d(exclude, far)
        if s.size_cylinder is not None:  # displacive channels only inside a cylinder (e.g. along one chain)
            axis, radius, half = s.size_cylinder
            u = st.A @ np.asarray(axis, float)
            u = u / np.linalg.norm(u)
            rep = orbits.representatives()
            r = (active.x[orbits.j[rep]] - active.x[orbits.i[rep]] + orbits.R[rep]) @ st.A.T
            along = r @ u
            across = np.linalg.norm(r - along[:, None] * u, axis=1)
            out = (across > radius + 1e-6) | (np.abs(along) > half + 1e-6)
            exclude = np.union1d(exclude, orbits.orbit[rep][out])
        if s.size_effect:
            vectors = vector_orbits(orbits, st, active, exclude=exclude, axis=s.axis, plane=s.plane)
            rows_v = rigid_unit_vector_rows(orbits, vectors, clusters)
            par = parameterize(len(vectors), None, rows_v)
            design = lambda h, w, p, o: size_effect_design_matrix(h, orbits, vectors, active, st, widths=w,
                                                                  projection=p, operators=o, thermal=th)
            block = Block("size effect", len(vectors), par, design, orbits, active, "vector", vectors, rows=rows_v)
            block.raw = (block.rows, block.fixed, par)
            if units is not None:
                block.fast_design = lambda h, w, p, o: size_effect_design_matrix(
                    h, orbits, vectors, active, st, widths=w, projection=p, operators=o, thermal=th, units=units)
            self.blocks.append(self._collapsed(block))
        if s.displacement:
            tensors = tensor_orbits(orbits, st, active, exclude=exclude, axis=s.axis, plane=s.plane)
            rows_t = rigid_unit_tensor_rows(orbits, tensors, clusters)
            par = parameterize(len(tensors), None, rows_t)
            design = lambda h, w, p, o: displacement_design_matrix(h, orbits, tensors, active, st, widths=w,
                                                                   projection=p, operators=o, thermal=th)
            block = Block("displacement", len(tensors), par, design, orbits, active, "tensor", tensors, rows=rows_t)
            block.raw = (block.rows, block.fixed, par)
            if units is not None:
                block.fast_design = lambda h, w, p, o: displacement_design_matrix(
                    h, orbits, tensors, active, st, widths=w, projection=p, operators=o, thermal=th, units=units)
            self.blocks.append(self._collapsed(block))
        joint = [b for b in self.blocks if b.orbits is orbits and b.name in ("occupancy", "size effect", "displacement")]
        if len(joint) > 1:  # one pass for all of them: shared phases, Debye-Waller and unit structure factors
            specs = structural_channels(orbits, st, occupancy=s.occupancy, vectors=vectors if s.size_effect else None,
                                        tensors=tensors if s.displacement else None)
            self._joint = (joint, lambda h, w, p, o, u: structural_design(h, orbits, active, st, specs, widths=w,
                                                                        projection=p, operators=o, thermal=th,
                                                                        units=u), units)
        if s.displacement and th and s.self_term:
            self.blocks.append(self._self_term(orbits, active, clusters))

    def _neighbours(self, labels, neighbours):
        """
        Size-effect vectors of fully occupied neighbours on the active occupancies.

        The pairs between an active site ``i`` and a neighbour ``j`` (both
        directions, so the set is closed under the operators and reversal)
        carry :math:`\\boldsymbol{\\sigma}_p = \\langle\\delta n_i\\,
        \\mathbf{v}_j\\rangle - \\langle\\mathbf{v}_i\\,\\delta n_j\\rangle =
        \\langle\\delta n_i\\,\\mathbf{u}_j\\rangle`, since
        :math:`\\delta n_j = 0` and :math:`\\mathbf{v}_j = \\mathbf{u}_j`;
        the columns are those of :func:`size_effect_design_matrix`.
        """
        s, st = self.spec, self.structure
        if set(labels) & set(neighbours):
            raise ValueError("neighbour sites must not be active")
        sites = self.sites.select(labels + neighbours)
        full = pair_orbits(st, sites, s.neighbour_r_max or s.r_max, cylinder=s.cylinder)
        active = np.isin(sites.label, labels)
        cross = active[full.i] != active[full.j]
        kept, orbit = np.unique(full.orbit[cross], return_inverse=True)
        orbits = PairOrbits(full.i[cross], full.j[cross], full.R[cross], full.d[cross], orbit.ravel(),
                            full.distance[kept])
        vectors = vector_orbits(orbits, st, sites, axis=s.axis, plane=s.plane)
        par = parameterize(len(vectors), None, None)
        th = s.thermal
        design = lambda h, w, p, o: size_effect_design_matrix(h, orbits, vectors, sites, st, widths=w, projection=p,
                                                              operators=o, thermal=th)
        block = Block("neighbour size effect", len(vectors), par, design, orbits, sites, "vector", vectors)
        self.info.update(neighbours=neighbours, neighbour_orbits=orbits.n_orbits, neighbour_vectors=len(vectors))
        self.blocks.append(block)

    def _collapsed(self, block):
        """A vector or tensor block with coefficients on shared pair vectors collapsed (see ``collapse``)."""
        if not self.spec.collapse or not block.n:
            return block
        groups, rows = field_groups(block.fields, block.orbits, block.sites)
        if rows.shape[0] >= block.n and np.all(np.bincount(np.unique(groups, return_inverse=True)[1].ravel()) == 1):
            return block
        block.groups, block.collapse = groups, rows
        block.parameterization = block.finish(block.parameterization)
        return block

    def _self_term(self, orbits, sites, clusters):
        """
        Fixed single-site thermal diffuse scattering of the active sites.

        For an atom with itself and for two atoms of one rigid unit the pair
        term is :math:`b_i b_j\\langle n\\rangle\\langle e^{i\\mathbf{Q}\\cdot
        (\\mathbf{u}_i - \\mathbf{u}_j)}\\rangle` minus the average structure;
        beyond the occupancy part :math:`c(1-c)e^{-W_i-W_j}` (the fixed
        occupancy orbits) this leaves :math:`c(1 - e^{-W_i-W_j})`, the
        difference of the occupancy columns without and with Debye-Waller
        factors.
        """
        owner = np.empty(len(sites), int)
        rel = np.zeros((len(sites), 3), int)
        unit = np.zeros(len(sites), bool)
        for k, cluster in enumerate(clusters):
            owner[cluster.members] = k
            rel[cluster.members] = cluster.offsets
            unit[cluster.members] = cluster.kind == "co-occupied"
        reps = orbits.representatives()
        i, j, R = orbits.i[reps], orbits.j[reps], orbits.R[reps]
        same = (owner[i] == owner[j]) & np.all(R == rel[j] - rel[i], axis=1)
        chosen = np.flatnonzero(same & ((i == j) & np.all(R == 0, axis=1) | unit[i]))
        mask = np.isin(orbits.orbit, chosen)
        index = np.full(orbits.n_orbits, -1)
        index[chosen] = np.arange(len(chosen))
        sub = PairOrbits(orbits.i[mask], orbits.j[mask], orbits.R[mask], orbits.d[mask], index[orbits.orbit[mask]],
                         orbits.distance[chosen])
        value = sites.occupancy[i[chosen]].astype(float)
        st = self.structure

        def design(h, w, p, o):
            bare = design_matrix(h, sub, sites, st, widths=w, projection=p, operators=o, thermal=False)
            return bare - design_matrix(h, sub, sites, st, widths=w, projection=p, operators=o, thermal=True)

        fixed = (np.arange(len(chosen)), value)
        par = parameterize(len(chosen), fixed, None)
        self.info.update(self_term_pairs=len(chosen))
        return Block("thermal diffuse", len(chosen), par, design, sub, sites, "orbit", columns=np.arange(len(chosen)),
                     fixed=fixed, report=False)

    def _magnetic(self):
        s, st = self.spec, self.structure
        msites = self.sites.select(list(s.magnetic_sites))
        amplitude = magnetic_amplitude(msites, s.ions, s.moments, s.g)
        orbits = pair_orbits(st, msites, s.r_max, cylinder=s.cylinder)
        self_orbits = np.flatnonzero(orbits.distance < 1e-8)
        th = s.thermal
        self.info.update(magnetic_orbits=orbits.n_orbits)
        if s.magnetic == "isotropic":
            drop = s.difference and not s.free_self
            cols = np.flatnonzero(orbits.distance > 1e-8) if drop else np.arange(orbits.n_orbits)
            # orbits with the same pair vectors are nearly collinear (mixed-site amplitudes and ADPs
            # differ only slightly): tie them to one correlation
            ties = tie_rows(homometric_groups(orbits, msites, b=np.ones(len(msites)), adp=False), self_orbits)
            ties = ties[:, cols] if len(ties) else None
            fixed = None
            if not s.difference:
                index = np.flatnonzero(np.isin(cols, self_orbits))
                fixed = (index, np.ones(len(index)))
            par = parameterize(len(cols), fixed, ties)

            def design(h, w, p, o):
                A = magnetic_design_matrix(h, orbits, msites, st, amplitude, widths=w, projection=p, operators=o,
                                           thermal=th)
                return A[:, cols]

            block = Block("spin", len(cols), par, design, orbits, msites, "orbit", columns=cols,
                          fixed=fixed, rows=ties, amplitude=amplitude)
            block.raw = (block.rows, block.fixed, par)
            if s.collapse:
                reps = orbits.representatives()[cols]
                a0 = amplitude(np.zeros(1))[0][0]  # moments p mu at Q = 0
                block.groups, mult = vector_groups(orbits, msites, exclude=cols[fixed[0]] if fixed else (),
                                                   columns=cols)
                block.weights = mult * a0[orbits.i[reps]] * a0[orbits.j[reps]]
                block.parameterization = block.finish(par)
            self.blocks.append(block)
        elif s.magnetic == "tensor":
            drop = s.difference and not s.free_self
            tensors = tensor_orbits(orbits, st, msites, exclude=self_orbits if drop else ())
            if s.difference:
                par = parameterize(len(tensors))
            else:
                par = affine_parameterization(len(tensors), *self_trace_rows(orbits, tensors))
            design = lambda h, w, p, o: magnetic_design_matrix(h, orbits, msites, st, amplitude, tensors=tensors,
                                                               widths=w, projection=p, operators=o, thermal=th)
            self.blocks.append(Block("spin", len(tensors), par, design, orbits, msites, "tensor", tensors,
                                     amplitude=amplitude))
        else:
            raise ValueError(f"unknown magnetic model {s.magnetic!r}")

    # ------------------------------------------------------------------

    @property
    def n_coefficients(self):
        return sum(b.n for b in self.blocks)

    @property
    def n_free(self):
        return sum(b.parameterization.n_free for b in self.blocks)

    def design(self, h, widths=None, projection=None, factored=False):
        """
        Concatenated design columns of all channels at ``h``.

        ``factored`` sums rigid units through their structure factors
        (``ModelSpec.factor_units``): faster, but the columns are then
        valid only for coefficients satisfying the constraints.
        """
        return np.hstack(self._block_columns(h, widths, projection, factored))

    def _block_columns(self, h, widths=None, projection=None, factored=False):
        """Design columns of each block at ``h`` (the structural channels in one joint pass, ``_joint``)."""
        out = {}
        joint = getattr(self, "_joint", None)
        if joint is not None:
            blocks, design, units = joint
            A = design(h, widths, projection, self.operators, units if factored else None)
            start = 0
            for b in blocks:
                out[id(b)] = A[:, start : start + b.n]
                start += b.n
        return [out[id(b)] if id(b) in out else
                (b.fast_design if factored and b.fast_design is not None else b.design)(h, widths, projection,
                                                                                        self.operators)
                for b in self.blocks]

    def _projected_design(self, T, widths=None, projection=None, factored=False):
        """
        ``h -> design(h) @ T`` without the concatenated design.

        Each block's columns are multiplied by its own rows of ``T``
        (sparse when the constraints are block-sparse, as rigid-unit and
        symmetry ties make them), so no copy of all columns is formed.
        """
        from scipy.sparse import csr_matrix

        parts, start = [], 0
        for b in self.blocks:
            Tb = np.asarray(T[start : start + b.n], float)
            start += b.n
            if not np.any(Tb != 0):
                parts.append(None)  # columns the parameters do not reach
                continue
            parts.append(csr_matrix(Tb) if np.count_nonzero(Tb) < 0.2 * Tb.size else Tb)

        def projected(h):
            X = np.zeros((len(h), T.shape[1]))
            for A, Tb in zip(self._block_columns(h, widths, projection, factored), parts):
                if Tb is not None:
                    X += A @ Tb
            return X

        return projected

    def _check_factored(self, h, T, widths=None, projection=None, tol=1e-9):
        """
        Agreement of the factored and atom-pair designs on the parameter columns ``A @ T``.

        Returns ``(ok, bin_error, used)``: exact agreement without bin
        factors, the largest relative difference with them (the bin factor
        at the unit-centre vector), and the factored columns some pair
        writes into (the others, orbits summed into the centre orbit of
        their unit pair, are zero on every row).
        """
        exact = self.design(h, None, projection) @ T
        fast = self.design(h, None, projection, factored=True)
        used = np.any(fast != 0, axis=0)
        fast = fast @ T
        scale = max(np.abs(exact).max(), 1e-300)
        ok = bool(np.abs(fast - exact).max() <= tol * scale)
        bin_error = 0.0
        if ok and widths is not None:
            exact = self.design(h, widths, projection) @ T
            fast = self.design(h, widths, projection, factored=True) @ T
            bin_error = float(np.abs(fast - exact).max() / max(np.abs(exact).max(), 1e-300))
        return ok, bin_error, used

    def background(self, obs, kind="radial", spacing=0.5, degree=1):
        """Background basis ``B(h)`` over the observed |Q| range."""
        Q = np.linalg.norm(self.structure.Q(obs.h), axis=1)
        if kind == "radial":
            knots = np.arange(Q.min(), Q.max() + spacing, spacing)
            return lambda h: radial_background_basis(np.linalg.norm(self.structure.Q(h), axis=1), knots)
        if kind == "polynomial":
            # fixed |Q| normalization so tiles share one basis
            Qmax = Q.max()
            return lambda h: background_basis(np.append(np.linalg.norm(self.structure.Q(h), axis=1), Qmax),
                                              degree)[:-1]
        if kind in (None, "none"):
            return None
        raise ValueError(f"unknown background {kind!r}")

    @staticmethod
    def _accept_ties(block, raw, par, rows, tol=1e-6):
        r"""
        Add the tie rows, in order, that each remove one free direction and keep every refinable orbit.

        A tie conflicting with existing ones (e.g. ``c_a = c_c`` by symmetry
        but ``rho != 1``) would force orbits to zero and is rejected; a row
        removing no direction is skipped.

        The tie ratios come from the data (``identifiability_ties``), so a
        cycle of ties among identical columns closes only to roundoff and
        "zero" after many updates is ~1e-8 rather than 1e-16; the decisions
        are therefore made at ``tol``, the scale of the collinearity
        tolerance, relative to the quantities compared.

        The collapsed parameterization is :math:`N = N_\mathrm{raw} V`,
        :math:`V` an orthonormal basis of the row space of
        :math:`M N_\mathrm{raw}` (``Block.finish``). A tie
        :math:`\mathbf{r}\cdot\mathbf{c} = 0`, i.e.
        :math:`\mathbf{v} = \mathbf{r} N_\mathrm{raw}` on the raw
        parameters, lowers the collapsed dimension by one exactly when
        :math:`\mathbf{v}` lies in that row space, and the tied collapse
        is then the current one intersected with the tie. With both bases
        orthonormal, :math:`\mathbf{v}` lies in that row space exactly when
        :math:`N_\mathrm{raw}\mathbf{v}` lies in the span of :math:`N`, so
        each candidate costs one projection instead of a new collapse; the
        result is collapsed once at the end, as tying one row at a time.
        """
        norm0 = np.linalg.norm(par.N, axis=1)
        free = norm0 > 1e-8
        N_raw = raw.N
        span = par.N
        orthonormal = lambda X: np.allclose(X.T @ X, np.eye(X.shape[1]), atol=1e-8)
        if not (orthonormal(span) and orthonormal(N_raw)):
            span = np.linalg.qr(span)[0]  # orthonormal columns in the raw space (the test below needs both)
            N_raw = np.linalg.qr(N_raw)[0]
            raw = Parameterization(raw.c0, N_raw, raw.residual)
        accepted = False
        for row in rows:
            nz = np.flatnonzero(row)
            v = row[nz] @ N_raw[nz]
            nv = np.linalg.norm(v)
            if nv <= tol * np.linalg.norm(row[nz]):
                continue  # the raw parameters already satisfy the tie
            # v (raw-parameter coordinates) lies in the row space of the collapse iff N_raw v lies in span(par.N)
            w = N_raw @ (v / nv)
            if np.linalg.norm(w - span @ (span.T @ w)) > tol:
                continue  # the collapsed dimension would not drop by one
            rN = row[nz] @ span[nz]
            if np.linalg.norm(rN) <= tol * np.linalg.norm(row[nz]):
                continue  # implied by the ties taken (to the tolerance)
            trial = _complement(span, rN)
            if np.any(np.linalg.norm(trial[free], axis=1) <= tol * norm0[free]):
                continue  # the tie would force a refinable orbit to zero
            raw = _add_row(raw, row)
            N_raw, span, accepted = raw.N, trial, True
        return (raw, block.finish(raw)) if accepted else (raw, par)

    def identifiability_ties(self, neq, tol=1e-6, check=None):
        """
        Parameterizations with orbits of indistinguishable columns tied.

        Two columns of one channel whose weighted correlation over the
        observations exceeds ``1 - tol`` in magnitude cannot be separated
        by the data (e.g. orbits at the same distance whose pair vectors
        differ only slightly, or vector and tensor coefficients of
        different site pairs on one lattice translation with equal
        Debye-Waller factors). With :math:`A_j \approx \rho A_i`
        only :math:`c_i + \rho c_j` is determined; the least-norm
        completion :math:`c_j = \rho c_i` is imposed (equal values for
        identical columns).

        ``neq`` is the normal equations of all columns, or a sequence of
        the Gram matrices of each block's columns (only these are compared).

        Returns
        -------
        parameterizations : list of Parameterization
        n_ties : int
        """
        out, n_ties, start = [], 0, 0
        if isinstance(neq, NormalEquations):
            grams = []
            for b in self.blocks:
                grams.append(neq.G[start : start + b.n, start : start + b.n])
                start += b.n
        else:
            grams = list(neq)
        for b, G in zip(self.blocks, grams):
            if check is not None:
                check()
            if tol <= 0:
                out.append(b.parameterization)
                continue
            fixed = set() if b.fixed is None else set(np.asarray(b.fixed[0]).tolist())
            i, j, corr = _collinear(G, tol)
            # strongest first, on correlations quantized far below the tolerance: identical columns (|corr| = 1 up
            # to roundoff) are taken in index order, so the greedy choice does not depend on the roundoff
            q = np.round((1 - np.abs(corr)) / (1e-3 * tol))
            order = np.lexsort((j, i, q))
            par = b.parameterization
            if b.groups is None:
                # ties restrict the block's own parameterization (rigid-unit rows, fixed or affine parts kept)
                raw = par if len(i) else None
            else:  # collapsed orbit channel: tie before the collapse, then collapse again
                raw = b.uncollapsed() if len(i) else None
            rows = []
            for a, c in zip(i[order], j[order]):
                if a in fixed or c in fixed:
                    continue
                row = np.zeros(b.n)
                row[c], row[a] = 1, -G[a, c] / G[a, a]  # c_c = rho c_a with A_c ~ rho A_a
                rows.append(row)
            if rows:
                raw, par = self._accept_ties(b, raw, par, rows)
            n_ties += b.parameterization.n_free - par.n_free
            out.append(par)
        return out, n_ties

    def _block_grams(self, h, sigma, widths, projection, budget=2e7, check=None):
        """Weighted Gram matrices of each block's raw columns (no cross terms), in row tiles of ``budget`` entries."""
        grams = [np.zeros((b.n, b.n)) for b in self.blocks]
        n = sum(b.n for b in self.blocks)
        tile = max(64, int(budget // max(n, 1)))
        for start in range(0, len(h), tile):
            if check is not None:
                check()
            sl = slice(start, start + tile)
            w = 1.0 / np.asarray(sigma[sl], float) ** 2
            for Ab, G in zip(self._block_columns(h[sl], widths, projection), grams):
                G += Ab.T @ (Ab * w[:, None])
        return grams

    def fit(self, obs, background="radial", spacing=0.5, degree=1, ridge=0.0, tile=20000, progress=None,
            collinear=1e-6, pilot=50000, seed=0, stage=None, cancelled=None, scale=None, likelihood="gaussian",
            offset=None, iterations=30, tol=1e-8, floor=0.1, smooth=None, rcond=None, units=None):
        """
        Refine all channels against observations.

        Parameters
        ----------
        obs : rmc_discord.pairs.sampling.Observations
        background : {"radial", "polynomial", None}
        spacing : float
            Knot spacing in inverse Angstrom of the radial background.
        degree : int
            Degree of the polynomial background.
        ridge : float
            Tikhonov damping of the free coefficients, relative to the mean
            diagonal of their normal matrix (e.g. ``1e-6`` for nearly
            collinear orbits); zero by default.
        tile : int
            Observations per design tile.
        progress : callable, optional
            ``progress(fraction)`` while accumulating.
        collinear : float
            Tie orbits whose columns correlate above ``1 - collinear``
            (:meth:`identifiability_ties`); zero to disable.
        pilot : int or None
            Training rows on which the column correlations of all orbit
            coefficients are found for the ties. With more training rows
            than this, the full pass then accumulates the normal equations
            of the free parameters only (:func:`parameter_transform`),
            :math:`O(k_\\mathrm{free}^2)` instead of
            :math:`O(n_\\mathrm{coefficients}^2)` per row: rigid units and
            symmetry ties make the free parameters several times fewer.
            Exactly identical columns stay identical on any subset, so only
            borderline correlations can tie differently. ``None`` finds the
            ties on all training rows. Zero skips the ties.
        seed : int
            Random choice of the pilot rows.
        stage : callable, optional
            ``stage(message)`` as each step starts (pilot pass, ties,
            factored-unit check, main pass); ``progress`` covers the main
            pass only.
        cancelled : callable, optional
            Polled between row tiles and steps; when it returns true the
            fit stops with :class:`FitCancelled` (within one tile).
        scale : float, optional
            Hold the scale factor at this positive value
            (:func:`~rmc_discord.pairs.normal.refine_normal`). Refined by
            default; a scale that is negative or below three esds is
            reported in :attr:`FitResult.notes`, as it leaves the sign and
            size of the coefficients undetermined.
        likelihood : {"gaussian", "poisson"}
            ``"gaussian"``: weighted least squares with the observed
            uncertainties. ``"poisson"``: maximum likelihood for the counts
            :math:`N \\sim \\mathrm{Poisson}(E\\,\\mu)` of observations with
            ``counts`` and ``exposure`` (:func:`~rmc_discord.pairs.sampling.from_volume`),
            by iteratively reweighted least squares
            (:func:`~rmc_discord.pairs.normal.accumulate_poisson`): one
            pass over the rows per iteration, started from the Gaussian
            fit. Weighting by the observed counts biases a Gaussian fit low
            by about one count per bin; the Poisson fit is unbiased at any
            count level and keeps zero-count bins at their proper weight.
            ``chi2_train`` and ``chi2_test`` are then Pearson
            :math:`\\chi^2/N` with the model variance (expectation 1), and
            :attr:`FitResult.stats` holds the deviances. A measured
            background of the observations (``background_counts``) is
            profiled out bin by bin, whether measured longer than the
            sample or about as long
            (:func:`~rmc_discord.pairs.normal.accumulate_poisson`).
        offset : callable or ndarray, optional
            Fixed background added to the model, ``offset(h) -> b`` (e.g.
            :func:`~rmc_discord.pairs.sampling.percentile_background`) or
            its values at ``obs.h``; on the scale of ``obs.y``. It is part
            of every prediction of the result (an extra background column
            with coefficient 1). With Gaussian weights this equals
            subtracting it from the data; with Poisson counts it does not.
        iterations, tol : int, float
            Poisson fits: at most this many reweighting passes, stopped
            when the training deviance changes by less than ``tol``
            relative (a pass that raises it is halved back).
        floor : float
            Poisson fits: expected counts per observation below this are
            raised to it (:func:`~rmc_discord.pairs.normal.accumulate_poisson`).
        rcond : float, optional
            Cut the singular values of the unit-norm weighted columns below
            ``rcond`` times the largest (``refine_normal(normalized=True)``):
            combinations the data barely determine stay at the minimum norm.
            Choose it by held-out chi^2. Default: no normalized cutoff.
        smooth : dict, optional
            Smoothness penalty under masked regions (e.g. Bragg peaks):
            pseudo-observations :math:`\\nabla^2_Q (A\\mathbf{c}) = 0` of the
            pair model (not the background) at positions ``h`` (r.l.u., one
            per independent masked bin), by central differences of step
            ``delta`` (inverse Angstrom) along the Cartesian axes, each with
            uncertainty ``sigma`` (intensity per inverse Angstrom squared).
            Keys ``h``, ``sigma``, ``delta`` and optionally ``axes``, weights
            of the second derivatives along the Cartesian x, y, z (default
            1, 1, 1; e.g. 0, 0, 1 smooths along z only). Always training rows,
            so ``chi2_train`` includes them; the held-out score does not.
            Gaussian likelihood only.
        units : dict, optional
            Participation scan: ``{name: [site labels]}`` candidate units.
            Every combination of units is refined from the same normal
            equations (no further pass over the data); the coefficients of
            pairs with an end on a unit that is switched off are zero
            (fixed coefficients of the average structure stay), and the
            combination with the lowest held-out chi^2 is returned.
            :attr:`FitResult.scan` lists all of them. Gaussian likelihood
            only.

        Returns
        -------
        result : FitResult

        """

        if likelihood not in ("gaussian", "poisson"):
            raise ValueError(f"unknown likelihood {likelihood!r}")
        if smooth is not None and likelihood != "gaussian":
            raise ValueError("the smoothness penalty is implemented for Gaussian fits only")
        if likelihood == "poisson" and not obs.poisson:
            raise ValueError("a Poisson fit needs observations with counts and exposure (from_volume(counts=...))")
        if units and likelihood != "gaussian":
            raise ValueError("the participation scan is implemented for Gaussian fits only")
        B = self.background(obs, background, spacing, degree)
        solver = dict(rcond=rcond, normalized=True) if rcond else {}
        if offset is not None:
            offset_fn = offset if callable(offset) else None
            boff = np.asarray(offset(obs.h) if callable(offset) else offset, float)
            if boff.shape != (len(obs),):
                raise ValueError(f"offset has shape {boff.shape}, expected ({len(obs)},)")
            y_fit = obs.y - boff
        else:
            boff, y_fit = None, obs.y
        twins = obs.info.get("twins")
        if twins is not None:  # the domains of the sampled data (fractions included)
            self.operators = domain_operators(twins)
        else:
            extra = obs.info.get("extra", self.spec.extra)
            self.operators = coset_operators(self.structure, extra) if extra else None

        def check():
            if cancelled is not None and cancelled():
                raise FitCancelled("the fit was stopped")

        def design(h):
            check()
            if progress is not None:
                design.done += len(h)
                progress(design.done / len(obs))
            return self.design(h, obs.widths, obs.projection, factored=design.factored)

        design.done = 0
        design.factored = False
        say = stage if stage is not None else (lambda message: None)
        held = np.zeros(len(obs), bool) if obs.held is None else np.asarray(obs.held, bool)
        rows = np.flatnonzero(~held)
        if pilot is None or len(rows) <= pilot:
            # one pass: equations of all orbit coefficients
            train, test = accumulate(design, obs.h, y_fit, obs.sigma, B, split=obs.held, tile=tile)
            parts, n_ties = self.identifiability_ties(train, collinear, check)
            par = stack_parameterizations(*parts)
            if smooth is not None:
                self._add_smoothness(train, design, smooth, tile)
            refinement = refine_normal(train, parameterization=par, ridge=ridge, relative=True, **solver, scale=scale)
            columns, in_parameters = design, False
        else:
            if collinear > 0 and pilot > 0:
                say(f"Column correlations on {pilot} pilot rows.")
                pick = np.sort(np.random.default_rng(seed).choice(rows, pilot, replace=False))
                grams = self._block_grams(obs.h[pick], obs.sigma[pick], obs.widths, obs.projection, check=check)
                say("Tying indistinguishable orbits.")
                parts, n_ties = self.identifiability_ties(grams, collinear, check)
            else:
                parts, n_ties = [b.parameterization for b in self.blocks], 0
            par = stack_parameterizations(*parts)
            T = parameter_transform(par)
            if any(b.fast_design is not None for b in self.blocks):
                say("Checking the factored rigid units.")
                probe = rows[np.random.default_rng(seed + 1).choice(len(rows), min(256, len(rows)), replace=False)]
                ok, bin_error, used = self._check_factored(obs.h[probe], T, obs.widths, obs.projection)
                self.info.update(factored_units=ok, factored_bin_error=bin_error)
                if not ok:
                    import warnings

                    warnings.warn("factored rigid units disagree with the atom-pair sums; using the atom pairs")
                design.factored = ok
                if ok:  # columns no pair writes into (zero on every row)
                    self.info.update(design_columns=int(used.sum()))
            say("Accumulating normal equations.")
            projected = self._projected_design(T, obs.widths, obs.projection, design.factored)

            def columns(h):
                check()
                if progress is not None:
                    design.done += len(h)
                    progress(design.done / len(obs))
                return projected(h)

            train, test = accumulate(columns, obs.h, y_fit, obs.sigma, B, split=obs.held, tile=tile)
            if smooth is not None:
                say("Adding the smoothness rows.")
                self._add_smoothness(train, projected, smooth, tile)
            refinement = refine_normal(train, parameterization=par, ridge=ridge, relative=True, **solver, projected=True,
                                       scale=scale)
            in_parameters = True

        scan = None
        if units:
            say("Participation scan.")
            refinement, par, scan = self._participation(units, train, test, par, in_parameters, ridge, solver, scale,
                                                        check)
        stats = None
        if likelihood == "poisson":
            # Fisher scoring: reweight by E / mu of the current model, one pass per iteration
            def coefficients(r):
                return r.params if in_parameters else column_coefficients(r)

            q, q_last, dev_last, halvings, passes, converged = coefficients(refinement), None, np.inf, 0, 0, False
            for it in range(iterations):
                say(f"Poisson reweighting, pass {it + 1}.")
                design.done = 0
                train, test, stats = accumulate_poisson(columns, obs.h, obs.counts, obs.exposure, q, B, boff,
                                                        split=obs.held, tile=tile, floor=floor,
                                                        background_counts=obs.background_counts,
                                                        background_exposure=obs.background_exposure,
                                                        background_scale=obs.background_scale)
                passes += 1
                dev = stats["deviance"]
                if dev > dev_last * (1 + 1e-12) and q_last is not None and halvings < 10:
                    q, halvings = 0.5 * (q + q_last), halvings + 1  # overshoot: step halfway back
                    continue
                refinement = refine_normal(train, parameterization=par, ridge=ridge, relative=True, **solver,
                                           projected=in_parameters, scale=scale)
                if abs(dev_last - dev) <= tol * max(dev, 1e-300):
                    converged = True
                    break
                q_last, dev_last, q = q, dev, coefficients(refinement)
            stats.update(passes=passes, halvings=halvings, converged=converged)
        offsets = list(np.cumsum([0] + [b.n for b in self.blocks])[:-1])
        n_test = test.n_obs if test is not None else 0
        notes = scale_notes(refinement, par, scale)
        if stats is not None and not stats["converged"]:
            notes = tuple(notes) + (f"Poisson fit not converged after {stats['passes']} passes",)
        if stats is not None and stats["floored"]:
            notes = tuple(notes) + (f"{stats['floored']} observations with expected counts below {floor} "
                                    "(model at or below zero)",)
        if notes:
            import warnings

            for note in notes:
                warnings.warn(note)
        if stats is not None:
            chi2_train = stats["pearson"] / max(1, train.n_obs)
            chi2_test = stats["pearson_test"] / max(1, n_test) if n_test else np.nan
        else:
            chi2_train = refinement.chi2 / max(1, train.n_obs)
            chi2_test = held_out_chi2(refinement, test) if n_test else np.nan
        if boff is not None:
            # the fixed background becomes a background column with coefficient 1 in every prediction
            if offset_fn is None:
                lookup = {tuple(np.round(k, 9)): v for k, v in zip(obs.h, boff)}

                def offset_fn(h):
                    return np.array([lookup[tuple(np.round(k, 9))] for k in np.asarray(h, float)])

            basis = B

            def B(h, basis=basis, offset_fn=offset_fn):
                b = np.asarray(offset_fn(h), float)[:, None]
                return b if basis is None else np.hstack([basis(h), b])

            refinement.background = np.append(refinement.background, 1.0)
            refinement.background_esd = np.append(refinement.background_esd, 0.0)
        return FitResult(refinement, chi2_train, chi2_test, train.n_obs, n_test, self.blocks, offsets, B, n_ties,
                         notes, likelihood, stats, scan)

    def column_labels(self):
        """Site labels ``(i, j)`` of the pair of every coefficient (all channels, in column order)."""

        li, lj = [], []
        for b in self.blocks:
            o, sites = b.orbits, b.sites
            if b.kind == "stacking":  # layer pairs, not site pairs
                o = None
            elif b.kind == "orbit":
                orbit = np.asarray(b.columns)
            else:
                orbit = np.asarray(b.fields.orbit)
            if o is None:
                li.append(np.full(b.n, None, object))
                lj.append(np.full(b.n, None, object))
                continue
            rep = o.representatives()[orbit]
            li.append(np.asarray(sites.label, object)[o.i[rep]])
            lj.append(np.asarray(sites.label, object)[o.j[rep]])
        return np.concatenate(li), np.concatenate(lj)

    def _participation(self, units, train, test, par, projected, ridge, solver, scale, check):
        """Refine every combination of participating ``units`` (see :meth:`fit`); the best by held-out chi^2."""

        import itertools

        from rmc_discord.pairs.constraints import Parameterization, null_space

        label_unit = {label: name for name, labels in units.items() for label in labels}
        known = {str(l) for b in self.blocks for l in np.asarray(b.sites.label)}
        missing = sorted(set(label_unit) - known)
        if missing:
            raise ValueError(f"unit sites not in the model: {', '.join(missing)}")
        li, lj = self.column_labels()
        ui = np.array([label_unit.get(l) for l in li], object)
        uj = np.array([label_unit.get(l) for l in lj], object)
        N = par.N.toarray() if hasattr(par.N, "toarray") else np.asarray(par.N, float)
        free = np.any(np.abs(N) > 1e-12, axis=1)
        has_scale = bool(np.any(par.c0 != 0))
        offset, k, nb = int(has_scale), N.shape[1], train.n_background
        names, scan, best = list(units), [], None
        for n in range(len(names) + 1):
            for chosen in itertools.combinations(names, n):
                check()
                on = np.array([(a is None or a in chosen) and (b is None or b in chosen) for a, b in zip(ui, uj)], bool)
                off = np.flatnonzero(~on & free)
                if np.any(par.c0[off] != 0):
                    raise ValueError("a unit switched off carries fixed coefficients")
                Z = null_space(N[off]) if len(off) else np.eye(k)
                sub = Parameterization(par.c0, N @ Z, par.residual)
                if projected:  # equations of the parameters: restrict them to the remaining directions
                    M = np.zeros((offset + k + nb, offset + Z.shape[1] + nb))
                    M[:offset, :offset] = np.eye(offset)
                    M[offset:offset + k, offset:offset + Z.shape[1]] = Z
                    M[offset + k:, offset + Z.shape[1]:] = np.eye(nb)

                    def restrict(neq):
                        return NormalEquations(offset + Z.shape[1], nb, M.T @ neq.G @ M, M.T @ neq.g, neq.yy, neq.n_obs)
                else:
                    restrict = lambda neq: neq  # noqa: E731
                tr = restrict(train)
                r = refine_normal(tr, parameterization=sub, ridge=ridge, relative=True, **solver, projected=projected,
                                  scale=scale)
                if projected:  # back to the parameters of the full model
                    r.params = M @ r.params
                chi2_test = held_out_chi2(r, test) if test is not None and test.n_obs else np.nan
                scan.append(dict(units=chosen, n_params=r.n_params, rank=r.rank, chi2_train=r.chi2 / max(1, tr.n_obs),
                                 chi2_test=chi2_test, bic=r.chi2 + r.rank * np.log(max(1, tr.n_obs)),
                                 c=r.c, scale=r.scale))
                if best is None or chi2_test < best[0]:
                    best = (chi2_test, r, sub)
        scan.sort(key=lambda m: (np.isnan(m["chi2_test"]), m["chi2_test"]))
        return best[1], best[2], scan

    def _add_smoothness(self, train, columns, smooth, tile):
        """Add the rows sigma^-1 Laplacian(columns) = 0 at ``smooth['h']`` (pair columns only)."""

        h = np.asarray(smooth["h"], float).reshape(-1, 3)
        delta, sigma = float(smooth["delta"]), float(smooth["sigma"])
        # weights of the second derivatives along the Cartesian axes (1, 1, 1: the Laplacian;
        # 0, 0, 1: along z only, e.g. rods along c*)
        weights = np.broadcast_to(np.asarray(smooth.get("axes", 1.0), float), (3,))
        # hkl steps of length delta (1/A) along the Cartesian axes: Q = 2 pi B h
        steps = np.linalg.inv(2 * np.pi * self.structure.B) * delta  # columns
        nb = train.n_background
        for start in range(0, len(h), tile):
            t = h[start:start + tile]
            center = columns(t)
            lap = 0.0
            for a in np.flatnonzero(weights):
                lap = lap + weights[a] * (columns(t + steps[:, a]) + columns(t - steps[:, a]) - 2 * center)
            lap = lap / delta**2
            train.add(lap, np.zeros(len(t)), np.full(len(t), sigma), np.zeros((len(t), nb)) if nb else None)

    def predict(self, result, h, widths=None, projection=None):
        """Model intensity (with background) at ``h``."""
        A = self.design(h, widths, projection)
        B = result.background(h) if result.background is not None else None
        return result.refinement.predict(A, B)

    def realizability(self, result, tables=None):
        r"""
        Occupancy correlation coefficients outside :math:`[-1, 1]`.

        :math:`\alpha_{ij} = \langle\delta_i\delta_j\rangle /
        \sqrt{c_i(1-c_i)\,c_j(1-c_j)}` must lie in :math:`[-1, 1]` for any
        arrangement of occupancies; values beyond it mean the refined
        correlations are compensating for something the model lacks (or the
        scale is wrong, e.g. set by a fixed term the data disagree with).

        Returns
        -------
        report : dict or None
            ``pairs`` (distinct pairs), ``over`` (with :math:`|\alpha| > 1`),
            ``max`` (largest :math:`|\alpha|`); None without an occupancy
            channel.
        """
        tables = self.tables(result) if tables is None else tables
        table = tables.get("occupancy")
        block = next((b for b in self.blocks if b.name == "occupancy"), None)
        if table is None or block is None:
            return None
        c = np.asarray(block.sites.occupancy, float)
        v = c * (1 - c)
        scale = np.sqrt(v[table.sites[:, 0]] * v[table.sites[:, 1]])
        off = (table.distance > 1e-8) & (scale > 0)
        alpha = np.abs(table.value[off] / scale[off])
        return dict(pairs=int(off.sum()), over=int(np.sum(alpha > 1 + 1e-9)),
                    max=float(alpha.max()) if alpha.size else 0.0)

    def _pair_means(self, block, value, error, decimals=6):
        """
        b-weighted means over the site pairs of an unresolved group on each pair vector.

        Only these means are determined (``field_groups``); they replace the
        members' values, which are an arbitrary least-norm split.
        """
        o, sites = block.orbits, block.sites
        unresolved_coef = self._unresolved_groups(block)
        k_group = {}
        for k, orb in enumerate(block.fields.orbit):
            k_group.setdefault(int(orb), (block.groups[k], unresolved_coef[k]))
        g = np.full(len(o), -1)
        for p, orb in enumerate(o.orbit):
            label, unresolved = k_group.get(int(orb), (-1, False))
            if unresolved:
                g[p] = label
        on = g >= 0
        if not on.any():
            return value, error
        d = np.round(o.d, decimals) + 0.0
        key = np.column_stack([g[on], d[on]])
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        w = sites.b[o.i[on]] * sites.b[o.j[on]]
        sw = np.bincount(inv, w)
        value, error = value.copy(), error.copy()
        value[on] = (np.bincount(inv, w * value[on]) / sw)[inv]
        error[on] = (np.bincount(inv, np.abs(w) * error[on]) / np.bincount(inv, np.abs(w)))[inv]
        return value, error

    @staticmethod
    def _unresolved_groups(block):
        """Columns of vector groups with more than one free direction before the collapse."""
        N = block.uncollapsed().N
        out = np.zeros(block.n, bool)
        for g in np.unique(block.groups):
            members = np.flatnonzero(block.groups == g)
            if len(members) < 2:
                continue
            if block.collapse is None:  # orbit channel: one weighted sum per group
                determined = 1
            else:  # vector/tensor channel: the group's weighted total fields
                M = block.collapse[:, members]
                M = M[np.flatnonzero(M.getnnz(axis=1))].toarray() if hasattr(M, "getnnz") else M[np.any(M != 0, axis=1)]
                determined = np.linalg.matrix_rank(M @ N[members], tol=1e-8)
            if np.linalg.matrix_rank(N[members], tol=1e-8) > determined:
                out[members] = True
        return out

    def tables(self, result, names=None):
        """
        Refined correlations as pair tables, one per channel.

        Orbit channels give the orbit coefficient of every pair (the
        weighted mean of its vector group when the group is collapsed
        and its members are not fixed individually by the constraints); vector
        and tensor channels give, per pair, the projection of the vector
        on the bond (size effect, A) or the tensor trace (A^2, or
        :math:`\\langle\\hat{\\mathbf{S}}_i\\cdot\\hat{\\mathbf{S}}_j\\rangle`).
        """

        out = {}
        for block, start in zip(self.blocks, result.offsets):
            if not block.report:
                continue
            c = result.refinement.c[start : start + block.n]
            e = result.refinement.esd[start : start + block.n]
            o = block.orbits
            if block.kind == "stacking":
                from rmc_discord.pairs.stacking import stacking_table

                out[block.name] = stacking_table(self.structure, block.fields, o, c, e)
                continue
            quantity = {"occupancy": "occupancy", "spin": "spin", "size effect": "bond",
                        "neighbour size effect": "bond",
                        "displacement": "displacement"}[block.name]
            if block.kind == "orbit":
                if block.groups is not None:
                    cov = result.refinement.cov
                    cov = None if cov is None else cov[start : start + block.n, start : start + block.n]
                    gc, ge = group_means(block.groups, block.weights, c, e, cov)
                    # the weighted mean only where the group is unresolved; members the constraints
                    # tie to one free direction (e.g. the species pairs of a mixed site, linked by
                    # its sum rule, with opposite signs) are determined individually
                    unresolved = self._unresolved_groups(block)
                    c, e = np.where(unresolved, gc, c), np.where(unresolved, ge, e)
                cc = np.zeros(o.n_orbits)
                ee = np.zeros(o.n_orbits)
                cc[block.columns], ee[block.columns] = c, e
                table = to_correlations(o, block.sites, self.structure, cc, ee, quantity, names)
                table = table.select(np.isin(o.orbit, block.columns))  # e.g. no self pairs for difference data
            else:
                shape = (3,) if block.kind == "vector" else (3, 3)
                index, value = coefficient_slots(block.fields, len(o), shape)
                used = index >= 0
                coef = np.where(used, c[np.maximum(index, 0)], 0.0)
                var = np.where(used, e[np.maximum(index, 0)] ** 2, 0.0)
                if block.kind == "vector":
                    r = o.d @ self.structure.A.T
                    rhat = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
                    proj = np.einsum("psa,pa->ps", value, rhat)
                else:
                    proj = np.trace(value, axis1=2, axis2=3)
                per_pair = np.sum(coef * proj, axis=1)
                per_err = np.sqrt(np.sum(var * proj**2, axis=1))
                if block.groups is not None:
                    per_pair, per_err = self._pair_means(block, per_pair, per_err)
                table = to_correlations(o, block.sites, self.structure, np.zeros(o.n_orbits), None, quantity, names)
                table.value, table.error = per_pair, per_err
                keep = np.any(used, axis=1)
                table = table.select(keep)
            out[block.name] = table
        return out
