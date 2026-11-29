r"""Exact linear constraints on orbit coefficients and their solution.

Two kinds of relation are imposed, both independent of any model of the
local order:

* unit rules: members of a co-occupied unit (e.g. a carbonate group)
  share one occupation variable, so their covariances with any position
  are equal;
* sum rules: a split-site cluster without vacancies always holds exactly
  one atom, so the fluctuations of its members sum to zero and their
  covariances with any position sum to zero,
  :math:`\sum_a C(a \,@\, \mathbf{o}_a,\, j \,@\, \mathbf{R}) = 0`;
* homometric ties: orbits whose pair vectors, scattering-length products
  and displacement tensors coincide give identical intensities, so only
  their sum is measurable; they are tied equal (each then carries the
  average of the group).

Together with coefficients fixed by the average structure they define
:math:`\mathbf{c} = \mathbf{c}_0 + N \boldsymbol{\theta}` with free
parameters :math:`\boldsymbol{\theta}`.
"""

from dataclasses import dataclass

import numpy as np


def _pair_lookup(orbits):
    return {
        (i, j, tuple(R)): o
        for i, j, R, o in zip(orbits.i, orbits.j, orbits.R, orbits.orbit)
    }


def sum_rule_rows(orbits, clusters, vacancy_tol=1e-3):
    """
    Sum-rule constraints of clusters without vacancies.

    Parameters
    ----------
    orbits : PairOrbits
        Pairs and their orbits.
    clusters : list of Cluster
        Split-site clusters covering all positions.
    vacancy_tol : float, optional
        Clusters with ``vacancy`` above this get no rule.

    Returns
    -------
    rows : ndarray, (r, n_orbits)
        Each row ``M`` states ``M @ c = 0``. Rows that would involve
        pairs beyond the cutoff are omitted.

    """

    lookup = _pair_lookup(orbits)
    rows = set()
    for cluster in clusters:
        if (
            cluster.kind != "exclusive"
            or cluster.vacancy > vacancy_tol
            or len(cluster) < 2
        ):
            continue
        a0, o0 = cluster.members[0], cluster.offsets[0]
        for j, R0 in zip(orbits.j[orbits.i == a0], orbits.R[orbits.i == a0]):
            R = R0 + o0
            terms = {}
            for a, oa in zip(cluster.members, cluster.offsets):
                o = lookup.get((a, j, tuple(R - oa)))
                if o is None:
                    break
                terms[o] = terms.get(o, 0) + 1
            else:
                rows.add(tuple(sorted(terms.items())))
    M = np.zeros((len(rows), orbits.n_orbits))
    for r, row in enumerate(rows):
        for o, v in row:
            M[r, o] = v
    return M


def unit_rows(orbits, clusters):
    """
    Equality constraints of co-occupied units.

    Members of a co-occupied unit share one occupation variable, so for
    every member ``a`` and position ``j`` in cell ``R``,
    ``C(a @ o_a, j @ R) = C(a0 @ o_a0, j @ R)``.

    Parameters
    ----------
    orbits : PairOrbits
        Pairs and their orbits.
    clusters : list of Cluster
        Clusters covering all positions.

    Returns
    -------
    rows : ndarray, (r, n_orbits)
        Each row ``M`` states ``M @ c = 0``. Rows that would involve
        pairs beyond the cutoff are omitted.

    """

    lookup = _pair_lookup(orbits)
    rows = set()
    for cluster in clusters:
        if cluster.kind != "co-occupied" or len(cluster) < 2:
            continue
        a0, o0 = cluster.members[0], cluster.offsets[0]
        for j, R0 in zip(orbits.j[orbits.i == a0], orbits.R[orbits.i == a0]):
            R = R0 + o0
            ref = lookup[(a0, j, tuple(R0))]
            for a, oa in zip(cluster.members[1:], cluster.offsets[1:]):
                o = lookup.get((a, j, tuple(R - oa)))
                if o is not None and o != ref:
                    rows.add((min(o, ref), max(o, ref)))
    M = np.zeros((len(rows), orbits.n_orbits))
    for r, (o, ref) in enumerate(sorted(rows)):
        M[r, o], M[r, ref] = 1, -1
    return M


def homometric_groups(orbits, sites, decimals=6, b=None, adp=True):
    """
    Groups of orbits that give identical intensities.

    Parameters
    ----------
    orbits : PairOrbits
        Pairs and their orbits.
    sites : Sites
        Participating positions (scattering lengths and ADPs).
    decimals : int, optional
        Rounding used to compare pair vectors and tensors.
    b : array_like, optional
        Amplitudes compared instead of the neutron scattering lengths;
        ones group orbits by pair vectors and ADPs alone (used for
        magnetic pairs, whose mixed-site amplitudes differ only slightly,
        so that such orbits are nearly collinear and not identifiable).
    adp : bool, optional
        Also compare the ADPs; without, orbits differing only by small
        Debye-Waller differences are grouped too.

    Returns
    -------
    group : ndarray of int, (n_orbits,)
        Group label of each orbit; singletons label themselves.

    """

    b = sites.b if b is None else np.asarray(b, float)
    U = sites.U[orbits.i] + sites.U[orbits.j]
    iu = np.triu_indices(3)
    rows = np.hstack(
        [
            orbits.d,
            (b[orbits.i] * b[orbits.j])[:, None],
            U[:, iu[0], iu[1]] if adp else np.zeros((len(U), 0)),
        ]
    )
    rows = np.round(rows, decimals)
    signature = {}
    group = np.arange(orbits.n_orbits)
    for o in range(orbits.n_orbits):
        r = rows[orbits.orbit == o]
        key = r[np.lexsort(r.T[::-1])].tobytes()
        group[o] = signature.setdefault(key, o)
    return group


def tie_rows(group, exclude=()):
    """Rows ``c_o - c_g = 0`` tying each orbit to its group label."""

    exclude = set(np.atleast_1d(exclude).tolist())
    pairs = [
        (o, g)
        for o, g in enumerate(group)
        if o != g and o not in exclude and g not in exclude
    ]
    M = np.zeros((len(pairs), len(group)))
    for r, (o, g) in enumerate(pairs):
        M[r, o], M[r, g] = 1, -1
    return M


@dataclass
class Parameterization:
    r"""
    Coefficients :math:`\mathbf{c} = \mathbf{c}_0 + N \boldsymbol{\theta}`
    satisfying all constraints.

    Attributes
    ----------
    c0 : ndarray, (n_orbits,)
        Fixed values plus the particular solution of the constraints.
    N : ndarray, (n_orbits, k)
        Orthonormal basis of free directions (zero on fixed orbits).
    residual : float
        Largest constraint violation of ``c0`` (from rounding of the
        average-structure occupancies).

    """

    c0: np.ndarray
    N: np.ndarray
    residual: float

    @property
    def n_free(self):
        return self.N.shape[1]

    def coefficients(self, theta):
        return self.c0 + self.N @ theta


def null_space(A):
    """
    Orthonormal basis of the null space of ``A``, as :func:`scipy.linalg.null_space`.

    The same singular-value cutoff (``eps * max(m, n)`` relative to the
    largest), but a tall ``A`` (many constraint rows, e.g. rigid-unit ties)
    is first reduced to the triangular factor of its QR decomposition, which
    has the same singular values and null space: memory and time
    :math:`O(mn)` and :math:`O(mn^2)` instead of the :math:`m \times m`
    left singular vectors of a full SVD.
    """

    import scipy.linalg

    A = np.asarray(A, float)
    m, n = A.shape
    if m <= n:
        return scipy.linalg.null_space(A)
    R = scipy.linalg.qr(A, mode="r", check_finite=False)[0][:n]
    _, S, Vt = np.linalg.svd(R)
    cutoff = np.finfo(float).eps * max(m, n) * (S.max() if len(S) else 0.0)
    rank = int(np.sum(S > cutoff))
    return Vt[rank:].T.conj()


def parameterize(n_orbits, fixed=None, rows=None, tol=1e-3):
    """
    Solve fixed values and linear constraints for free directions.

    Parameters
    ----------
    n_orbits : int
        Number of orbit coefficients.
    fixed : tuple of ndarray, optional
        ``(index, value)`` of fixed coefficients.
    rows : ndarray, (r, n_orbits), optional
        Constraint rows ``M @ c = 0``.
    tol : float, optional
        Largest tolerated violation of the constraints by the fixed
        values.

    Returns
    -------
    parameterization : Parameterization

    """

    free = np.ones(n_orbits, bool)
    c0 = np.zeros(n_orbits)
    if fixed is not None and len(fixed[0]):
        free[fixed[0]] = False
        c0[fixed[0]] = fixed[1]
    N = np.zeros((n_orbits, free.sum()))
    N[free] = np.eye(free.sum())
    residual = 0.0
    if rows is not None and rows.shape[0]:
        Mf, Mx = rows[:, free], rows[:, ~free]
        rhs = -Mx @ c0[~free]
        particular, basis = _solve_constraints(Mf, rhs)
        residual = float(np.max(np.abs(Mf @ particular - rhs), initial=0))
        if residual > tol:
            raise ValueError(f"Fixed values violate constraints ({residual})")
        c0[free] = particular
        N = np.zeros((n_orbits, basis.shape[1]))
        N[free] = basis
    return Parameterization(c0, N, residual)


def _solve_constraints(M, rhs, tol=1e-12):
    r"""
    Minimum-norm solution of ``M x = rhs`` and an orthonormal basis of the null space of ``M``.

    Rows with two nonzeros and no right-hand side, :math:`\alpha x_a +
    \beta x_b = 0` (rigid-unit, homometric and symmetry ties: most rows),
    are eliminated exactly by joining their unknowns into classes
    :math:`x_i = s_i y_{r(i)}`, :math:`x = E\mathbf{y}`. Only the other
    rows (sum rules, ties closing an inconsistent cycle, ties between vector
    or tensor components) need a dense decomposition, of :math:`ME` on the
    classes, and that is done separately for each connected set of classes
    the rows couple (e.g. the coefficients of one rigid-unit pair). The
    basis is that of :math:`EB` orthonormalized and the solution projected
    to the minimum norm, so both agree with a dense SVD of all rows (up to
    the choice of basis). ``M`` may be sparse.
    """

    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    M = sp.csr_matrix(M, dtype=float, copy=True)
    M.sum_duplicates()
    rhs = np.asarray(rhs, float)
    m, n = M.shape
    if n == 0:
        return np.zeros(0), np.zeros((0, 0))
    if M.nnz:
        M.data[np.abs(M.data) <= tol * max(np.abs(M.data).max(), 1e-300)] = 0.0
        M.eliminate_zeros()
    count = np.diff(M.indptr)
    parent = np.arange(n)
    scale = np.ones(n)  # x_i = scale_i * x_parent

    def find(i):
        s = 1.0
        path = []
        while parent[i] != i:
            path.append(i)
            s *= scale[i]
            i = parent[i]
        # compress: x_p = (product of scales from p to root) * x_root
        acc = s
        for p in path:
            parent_p_scale = scale[p]
            scale[p], parent[p] = acc, i
            acc /= parent_p_scale
        return i, s

    general = []
    for r in range(m):
        if count[r] != 2 or abs(rhs[r]) > tol:
            if count[r]:
                general.append(r)
            continue
        (a, b), (va, vb) = M.indices[M.indptr[r] : M.indptr[r + 1]], M.data[M.indptr[r] : M.indptr[r + 1]]
        ra, sa = find(a)
        rb, sb = find(b)
        # alpha sa y_ra + beta sb y_rb = 0
        alpha, beta = va * sa, vb * sb
        if ra == rb:
            if abs(alpha + beta) > 1e-9 * (abs(alpha) + abs(beta)):
                general.append(r)  # inconsistent cycle: forces the class to zero
            continue
        parent[rb], scale[rb] = ra, -alpha / beta  # y_rb = -alpha/beta y_ra
    roots = np.empty(n, int)
    s = np.empty(n)
    for i in range(n):
        roots[i], s[i] = find(i)
    labels, cls = np.unique(roots, return_inverse=True)
    cls = cls.ravel()
    n_cls = len(labels)
    E = sp.csr_matrix((s, (np.arange(n), cls)), shape=(n, n_cls))
    y = np.zeros(n_cls)
    # components of classes coupled by the general rows (singletons: classes no general row touches)
    if general:
        G = (M[general] @ E).tocsr()
        G.eliminate_zeros()
        Gb = G.copy()
        Gb.data[:] = 1.0
        _, comp = connected_components(Gb.T @ Gb, directed=False)
        has = np.diff(G.indptr) > 0
        row_comp = np.full(G.shape[0], -1)
        row_comp[has] = comp[G.indices[G.indptr[:-1][has]]]
        rhs_g = rhs[general]
    else:
        comp = np.arange(n_cls)
        row_comp = np.zeros(0, int)
    order = np.argsort(comp, kind="stable")
    starts = np.searchsorted(comp[order], np.arange(comp.max() + 2 if n_cls else 1))
    rows_of = {}
    for r, c in enumerate(row_comp):
        if c >= 0:
            rows_of.setdefault(int(c), []).append(r)
    by_class = np.argsort(cls, kind="stable")  # coefficients of each class
    cstart = np.searchsorted(cls[by_class], np.arange(n_cls + 1))
    blocks = []  # (coefficient indices, orthonormal columns on them)
    for c in range(len(starts) - 1):
        members = order[starts[c] : starts[c + 1]]
        if not len(members):
            continue
        rws = rows_of.get(c)
        if len(members) == 1 and not rws:  # a free class: its normalized scale pattern
            coef = by_class[cstart[members[0]] : cstart[members[0] + 1]]
            blocks.append((coef, (s[coef] / np.linalg.norm(s[coef]))[:, None]))
            continue
        coef = np.concatenate([by_class[cstart[k] : cstart[k + 1]] for k in members])
        local = np.full(n_cls, -1)
        local[members] = np.arange(len(members))
        Ec = np.zeros((len(coef), len(members)))
        Ec[np.arange(len(coef)), local[cls[coef]]] = s[coef]
        if rws:
            Gc = G[rws][:, members].toarray()
            y[members] = np.linalg.lstsq(Gc, rhs_g[rws], rcond=None)[0]
            B = null_space(Gc)
        else:
            B = np.eye(len(members))
        if B.shape[1]:
            Q, _ = np.linalg.qr(Ec @ B)
            blocks.append((coef, Q))
    k = sum(Q.shape[1] for _, Q in blocks)
    basis = np.zeros((n, k))
    at = 0
    for coef, Q in blocks:
        basis[coef, at : at + Q.shape[1]] = Q
        at += Q.shape[1]
    x = E @ y
    x -= basis @ (basis.T @ x)  # the minimum-norm solution
    return x, basis


def affine_parameterization(n, rows, rhs, tol=1e-9):
    r"""
    Coefficients satisfying inhomogeneous constraints :math:`M\mathbf{c} = \mathbf{r}`.

    Parameters
    ----------
    n : int
        Number of coefficients.
    rows : ndarray, (r, n)
        Constraint rows.
    rhs : ndarray, (r,)
        Right-hand sides.

    Returns
    -------
    parameterization : Parameterization
        Minimum-norm particular solution and the null space of ``rows``.

    """

    rows = np.atleast_2d(np.asarray(rows, float))
    rhs = np.atleast_1d(np.asarray(rhs, float))
    c0 = np.linalg.lstsq(rows, rhs, rcond=None)[0]
    residual = float(np.max(np.abs(rows @ c0 - rhs), initial=0))
    if residual > tol:
        raise ValueError(f"inconsistent constraints ({residual})")
    return Parameterization(c0, null_space(rows), residual)


def self_trace_rows(orbits, tensors, value=1.0):
    r"""
    Unit-spin normalization of symmetric spin tensors.

    Unit spins have :math:`\operatorname{tr}\langle \hat{\mathbf{S}}_i
    \hat{\mathbf{S}}_i^\mathsf{T}\rangle = 1` on every magnetic position;
    fixing the trace of each self tensor (its anisotropic part stays
    free) sets the absolute scale, as the self orbit does for isotropic
    correlations.

    Parameters
    ----------
    orbits : PairOrbits
    tensors : TensorOrbits
        From :func:`~rmc_discord.pairs.symmetry.tensor_orbits`.
    value : float, optional
        Trace of each self tensor.

    Returns
    -------
    rows : ndarray, (n_self, len(tensors))
    rhs : ndarray, (n_self,)

    """

    from rmc_discord.pairs.symmetry import coefficient_slots

    index, basis = coefficient_slots(tensors, len(orbits), (3, 3))
    reps = orbits.representatives()
    self_orbits = [o for o in range(orbits.n_orbits) if orbits.distance[o] < 1e-8]
    rows = np.zeros((len(self_orbits), len(tensors)))
    for r, o in enumerate(self_orbits):
        p = reps[o]
        for slot, k in enumerate(index[p]):
            if k >= 0:
                rows[r, k] = np.trace(basis[p, slot])
    return rows, np.full(len(self_orbits), float(value))


def vector_groups(orbits, sites, exclude=(), columns=None, decimals=6):
    """
    Orbits with the same set of pair vectors.

    Their intensities differ only by the amplitude prefactor (scattering
    lengths, Debye-Waller factors, form factors) and by how often each
    vector occurs, so the data determine only a weighted sum of their
    coefficients. Orbits are compared by their *distinct* vectors (e.g.
    C2-C2 and O7-O7 between carbonate units stacked along c share the
    vectors but not the number of atom pairs).

    Parameters
    ----------
    orbits : PairOrbits
    sites : Sites
    exclude : sequence of int, optional
        Orbits kept as their own group (e.g. fixed ones).
    columns : ndarray of int, optional
        Orbit of each coefficient, if not all orbits are coefficients.

    Returns
    -------
    group : ndarray of int, (n_columns,)
        Group label of each coefficient (the smallest member's position).
    multiplicity : ndarray, (n_columns,)
        Pairs per distinct vector of each orbit, the factor by which its
        column exceeds the column of one pair per vector.
    """

    columns = np.arange(orbits.n_orbits) if columns is None else np.asarray(columns)
    exclude = set(np.asarray(exclude, int).tolist())
    d = np.round(np.asarray(orbits.d, float), decimals)
    order = np.argsort(orbits.orbit, kind="stable")
    bounds = np.searchsorted(orbits.orbit[order], np.arange(orbits.n_orbits + 1))
    group = np.arange(len(columns))
    multiplicity = np.ones(len(columns))
    first = {}
    for k, o in enumerate(columns):
        v = d[order[bounds[o] : bounds[o + 1]]]
        distinct = np.unique(v, axis=0)
        multiplicity[k] = len(v) / len(distinct)
        if int(o) in exclude:
            continue
        group[k] = first.setdefault(distinct.tobytes(), k)
    return group, multiplicity


def field_groups(fields, orbits, sites, decimals=6):
    """
    Groups of vector or tensor coefficients that the data determine only as a weighted total field.

    The analogue of :func:`vector_groups` for the size-effect and
    displacement channels: orbits of different site pairs on one set of
    pair vectors (e.g. the species pairs of a mixed site) have columns that
    differ only by the amplitude prefactor, so for each pair vector
    :math:`\\mathbf{d}` only the weighted total field
    :math:`\\sum_k w_k c_k \\mathbf{F}_k(\\mathbf{d})` of their coefficients
    is determined, with :math:`w_k` the pairs per distinct vector times
    :math:`b_i b_j`. The map from coefficients to these totals is returned
    as rows, so that the collapse does not depend on how each orbit's basis
    is oriented or mixed (bases are fixed only up to sign and rotation within
    the allowed components).

    Parameters
    ----------
    fields : VectorOrbits or TensorOrbits
    orbits : PairOrbits
    sites : Sites
    decimals : int, optional
        Rounding used to compare pair vectors.

    Returns
    -------
    group : ndarray of int, (n_coefficients,)
        Orbit group of each coefficient (the smallest member coefficient).
    rows : scipy.sparse.csr_matrix, (r, n_coefficients)
        An orthonormal basis of the row space of the weighted total fields
        of every multi-orbit group (at each of its distinct pair vectors
        and components), plus an identity row for every coefficient
        outside such groups; ``r <= n_coefficients``.
    """

    values = getattr(fields, "vectors", None)
    if values is None:
        values = fields.tensors
    n = len(fields.orbit)
    orbit_list = np.unique(fields.orbit)
    label, _ = vector_groups(orbits, sites, columns=orbit_list, decimals=decimals)
    orbit_group = dict(zip(orbit_list.tolist(), label.tolist()))
    group = np.array([orbit_group[int(o)] for o in fields.orbit])
    first = {}
    for k, g in enumerate(group):
        first.setdefault(g, k)
    group = np.array([first[g] for g in group])
    from scipy.sparse import csr_matrix

    order = np.argsort(group, kind="stable")
    labels, starts = np.unique(group[order], return_index=True)
    bounds = np.append(starts, n)
    ri, ci, val = [], [], []
    n_rows = 0
    for t in range(len(labels)):
        members = order[bounds[t] : bounds[t + 1]]
        if len(np.unique(fields.orbit[members])) < 2:
            ri.append(n_rows + np.arange(len(members)))
            ci.append(members)
            val.append(np.ones(len(members)))
            n_rows += len(members)
            continue
        keys, block = {}, {}
        for q_member, k in enumerate(members):
            p = np.asarray(fields.pairs[k])
            d = np.round(np.asarray(orbits.d[p], float), decimals) + 0.0
            v = np.asarray(values[k], float).reshape(len(p), -1)
            distinct, inverse, count = np.unique(d, axis=0, return_inverse=True, return_counts=True)
            w = sites.b[orbits.i[p[0]]] * sites.b[orbits.j[p[0]]] * len(p) / len(distinct)
            field = np.zeros((len(distinct), v.shape[1]))
            np.add.at(field, inverse.ravel(), v)
            field /= count[:, None]
            for q, dq in enumerate(distinct):
                at = keys.setdefault(dq.tobytes(), len(keys))
                block.setdefault(at, np.zeros((v.shape[1], len(members))))[:, q_member] += w * field[q]
        # only the row space of the group's totals matters: keep an orthonormal basis of it on the
        # members (at most one row per member instead of one per pair vector and component)
        B = np.vstack([block[at] for at in range(len(keys))])
        _, S, Vt = np.linalg.svd(B, full_matrices=False)
        Vt = Vt[S > 1e-12 * max(S.max(initial=0), 1e-300)]
        ri.append(np.repeat(n_rows + np.arange(len(Vt)), len(members)))
        ci.append(np.tile(members, len(Vt)))
        val.append(Vt.ravel())
        n_rows += len(Vt)
    cat = lambda x, t: np.concatenate(x) if x else np.zeros(0, t)
    rows = csr_matrix((cat(val, float), (cat(ri, int), cat(ci, int))), shape=(n_rows, n))
    return group, rows


def collapse_rows(par, M, tol=1e-9):
    """
    Keep only the free directions that change ``M c`` (see :func:`collapse_parameterization`).

    ``M`` may be sparse. The free directions are split into the sets that
    ``M`` couples (directions on coefficients of different groups never
    mix), and each set is reduced on its own, so that a block-sparse ``N``
    (e.g. one rigid-unit pair per block) stays block-sparse; the cutoff
    is relative to the largest singular value over all sets, as one SVD
    of ``M N`` would be.
    """

    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    if par.n_free == 0:
        return par
    N = np.asarray(par.N, float)
    Ns = sp.csr_matrix(np.where(np.abs(N) > 1e-14 * max(np.abs(N).max(), 1e-300), N, 0.0))
    MN = (sp.csr_matrix(M) @ Ns).tocsc()
    MN.eliminate_zeros()
    pattern = MN.copy()
    pattern.data[:] = 1.0
    _, comp = connected_components((pattern.T @ pattern).tocsr(), directed=False)
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(comp.max() + 2))
    parts = []
    for c in range(len(bounds) - 1):
        cols = order[bounds[c] : bounds[c + 1]]
        sub = MN[:, cols]
        rows = np.unique(sub.indices)
        if not len(rows):
            continue  # directions M does not see
        _, S, Vt = np.linalg.svd(sub[rows].toarray(), full_matrices=False)
        parts.append((cols, S, Vt))
    smax = max((S.max(initial=0) for _, S, _ in parts), default=0.0)
    blocks = [N[:, cols] @ Vt[S > tol * max(smax, 1e-300)].T for cols, S, Vt in parts]
    blocks = [b for b in blocks if b.shape[1]]
    out = np.hstack(blocks) if blocks else np.zeros((len(N), 0))
    return Parameterization(par.c0, out, par.residual)


def collapse_parameterization(par, group, weight, tol=1e-9):
    r"""
    Keep only the free directions that change a group's weighted sum.

    With :math:`\mathbf{c} = \mathbf{c}_0 + N\boldsymbol{\theta}` and
    group sums :math:`\phi_g = \sum_{k \in g} w_k c_k = (M\mathbf{c})_g`,
    directions of :math:`\boldsymbol{\theta}` in the null space of
    :math:`MN` leave every :math:`\phi_g` unchanged and are dropped:
    :math:`N \to N V` with :math:`V` an orthonormal basis of the row space
    of :math:`MN`. Constraints on individual coefficients are kept, and a
    group whose members the constraints already separate stays resolved.

    Parameters
    ----------
    par : Parameterization
    group : ndarray of int, (n,)
        Group label of each coefficient.
    weight : ndarray, (n,)
        Weight of each coefficient in its group sum (e.g. :math:`b_i b_j`).

    Returns
    -------
    Parameterization
    """

    if par.n_free == 0:
        return par
    labels, inverse = np.unique(group, return_inverse=True)
    M = np.zeros((len(labels), len(group)))
    M[inverse.ravel(), np.arange(len(group))] = weight
    _, S, Vt = np.linalg.svd(M @ par.N, full_matrices=False)
    keep = S > tol * max(S.max(), 1e-300)
    return Parameterization(par.c0, par.N @ Vt[keep].T, par.residual)


def stack_parameterizations(*parts):
    """
    Combine independent coefficient blocks into one parameterization.

    Parameters
    ----------
    *parts : Parameterization
        Blocks in column order, e.g. occupational orbit coefficients
        then size-effect vector coefficients.

    Returns
    -------
    parameterization : Parameterization
        ``c = c0 + N theta`` over the concatenated coefficients, with a
        block-diagonal ``N``.

    """

    from scipy.linalg import block_diag

    c0 = np.concatenate([p.c0 for p in parts])
    N = block_diag(*[p.N for p in parts])
    residual = max(p.residual for p in parts)
    return Parameterization(c0, N, residual)
