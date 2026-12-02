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
from rmc_discord.pairs.normal import NormalEquations, accumulate, held_out_chi2, parameter_transform, refine_normal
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
    factor_units : bool
        Sum the pairs between co-occupied units through unit structure
        factors (:mod:`rmc_discord.pairs.units`) in the refinement pass,
        one term per pair of unit centres instead of one per atom pair;
        checked against the atom-pair sums before use.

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
    thermal: bool = True
    radiation: str = "neutron"
    extra: tuple = ()
    collapse: bool = True
    self_term: bool = True
    factor_units: bool = True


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

    def __init__(self, structure, spec):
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
        if spec.magnetic:
            self._magnetic()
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
        if s.size_effect:
            vectors = vector_orbits(orbits, st, active, exclude=fixed[0], axis=s.axis, plane=s.plane)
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
            tensors = tensor_orbits(orbits, st, active, exclude=fixed[0], axis=s.axis, plane=s.plane)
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
        orbits = pair_orbits(st, msites, s.r_max)
        self_orbits = np.flatnonzero(orbits.distance < 1e-8)
        th = s.thermal
        self.info.update(magnetic_orbits=orbits.n_orbits)
        if s.magnetic == "isotropic":
            cols = np.flatnonzero(orbits.distance > 1e-8) if s.difference else np.arange(orbits.n_orbits)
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
            tensors = tensor_orbits(orbits, st, msites, exclude=self_orbits if s.difference else ())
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
            collinear=1e-6, pilot=50000, seed=0, stage=None, cancelled=None, scale=None):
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

        Returns
        -------
        result : FitResult

        """

        B = self.background(obs, background, spacing, degree)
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
            train, test = accumulate(design, obs.h, obs.y, obs.sigma, B, split=obs.held, tile=tile)
            parts, n_ties = self.identifiability_ties(train, collinear, check)
            par = stack_parameterizations(*parts)
            refinement = refine_normal(train, parameterization=par, ridge=ridge, relative=True, scale=scale)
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

            train, test = accumulate(columns, obs.h, obs.y, obs.sigma, B, split=obs.held, tile=tile)
            refinement = refine_normal(train, parameterization=par, ridge=ridge, relative=True, projected=True,
                                       scale=scale)
        offsets = list(np.cumsum([0] + [b.n for b in self.blocks])[:-1])
        n_test = test.n_obs if test is not None else 0
        notes = scale_notes(refinement, par, scale)
        if notes:
            import warnings

            for note in notes:
                warnings.warn(note)
        return FitResult(refinement, refinement.chi2 / max(1, train.n_obs),
                         held_out_chi2(refinement, test) if n_test else np.nan,
                         train.n_obs, n_test, self.blocks, offsets, B, n_ties, notes)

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
            quantity = {"occupancy": "occupancy", "spin": "spin", "size effect": "bond",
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
