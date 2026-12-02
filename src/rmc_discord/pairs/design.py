"""CPU reference evaluation of pair-term intensities (float64)."""

import numpy as np

from rmc_discord.pairs.twins import operator_weights


def _quadratic_components(Q):
    """Products ``Q_a Q_b`` for the six independent tensor components."""

    Qx, Qy, Qz = Q.T
    return np.stack([Qx * Qx, Qy * Qy, Qz * Qz, Qx * Qy, Qx * Qz, Qy * Qz], 1)


def _tensor_components(U):
    """Matching tensor components, off-diagonals doubled."""

    return np.stack(
        [
            U[:, 0, 0],
            U[:, 1, 1],
            U[:, 2, 2],
            2 * U[:, 0, 1],
            2 * U[:, 0, 2],
            2 * U[:, 1, 2],
        ],
        1,
    )


BACKEND = "numba"
"""Default evaluation of design matrices: ``"numba"`` (fused, threaded) or ``"numpy"`` (reference)."""


def _lattice_phases(orbits, pairs, tol=1e-12):
    """
    Pair vectors as lattice translations plus few site offsets, for the table kernels.

    Returns ``(cls, R, offsets, rmin, rlen)`` with ``d = R + rmin +
    offsets[cls]`` (``R`` shifted to start at zero), or ``None`` when the
    orbits carry no translations or the offsets are not few.
    """

    R = getattr(orbits, "R", None)
    if R is None or not len(pairs):
        return None
    R = np.asarray(R, float)[pairs]
    if R.ndim != 2 or R.shape[1] != 3 or np.any(R != np.round(R)):
        return None
    delta = np.asarray(orbits.d, float)[pairs] - R
    _, first, cls = np.unique(np.round(delta, 9), axis=0, return_index=True, return_inverse=True)
    cls = cls.ravel()
    offsets = delta[first]
    if np.abs(delta - offsets[cls]).max() > tol or len(offsets) > max(64, len(pairs) // 4):
        return None
    R = R.astype(np.int64)
    rmin = R.min(axis=0)
    return (np.ascontiguousarray(cls, dtype=np.int64), np.ascontiguousarray(R - rmin),
            np.ascontiguousarray(offsets), rmin.astype(float), (R.max(axis=0) - rmin + 1).astype(np.int64))


def _fused(h, orbits, n_col, operators, widths, projection, weight, index, coef, features, factors,
           sine=False, self_pair=None, tile=65536, units=None, b=None):
    """
    Design matrix by :func:`~rmc_discord.pairs.kernels.accumulate_rows`.

    ``features(hw) -> phi (t, m)`` and ``factors(hw) -> (f, fself)``
    give the per-row quantities at the operated indices ``hw = h @ W``;
    pairs carrying no column are skipped. With ``units``
    (:func:`~rmc_discord.pairs.units.unit_pairs`, scattering lengths ``b``
    per site, ``weight = b_i b_j``), the factored unit pairs are summed
    through unit structure factors: the columns are then valid only for
    coefficients satisfying the unit constraints.
    """

    return _fused_channels(h, orbits, operators, widths, projection, weight, [(n_col, index, coef, features, sine)],
                           factors, self_pair=self_pair, tile=tile, units=units, b=b)


def _fused_channels(h, orbits, operators, widths, projection, weight, channels, factors, self_pair=None,
                    tile=65536, units=None, b=None):
    """
    As :func:`_fused` for several channels on the same pairs, weights and site factors.

    ``channels`` are ``(n_col, index, coef, features, sine)`` per channel;
    the result has their columns side by side. With the table kernels the
    phase of each pair and row, the site factors and the unit structure
    factors are computed once for all channels.
    """

    from rmc_discord.pairs.kernels import (
        accumulate_rows,
        accumulate_rows_lattice,
        accumulate_unit_rows,
        accumulate_unit_rows_lattice,
    )

    weight = np.broadcast_to(np.asarray(weight, dtype=float), (len(orbits),))
    explicit = np.arange(len(orbits)) if units is None else units.explicit
    any_slot = np.zeros(len(orbits), bool)
    for _, index, _, _, _ in channels:
        any_slot |= (np.asarray(index) >= 0).any(1)
    keep = explicit[any_slot[explicit]]
    rep = units.centre if units is not None else np.zeros(0, int)
    lattice = _lattice_phases(orbits, np.concatenate([keep, rep]).astype(int))

    # slots of all channels side by side, columns offset per channel
    starts = np.cumsum([0] + [c[0] for c in channels])
    n_total = int(starts[-1])
    S = sum(np.asarray(c[1]).shape[1] for c in channels)
    m_max = max(np.asarray(c[2]).shape[2] for c in channels)
    full_index = np.full((len(orbits), S), -1, np.int64)
    full_coef = np.zeros((len(orbits), S, m_max))
    slot_sine = np.zeros(S, np.bool_)
    slot_phi = np.zeros(S, np.int64)
    slot_m = np.zeros(S, np.int64)
    at, phi_at = 0, 0
    for (n_col, index, coef, _, sine), c0 in zip(channels, starts):
        index, coef = np.asarray(index), np.asarray(coef, float)
        k = index.shape[1]
        full_index[:, at : at + k] = np.where(index >= 0, index + c0, -1)
        full_coef[:, at : at + k, : coef.shape[2]] = coef
        slot_sine[at : at + k] = bool(sine)
        slot_phi[at : at + k] = phi_at
        slot_m[at : at + k] = coef.shape[2]
        at += k
        phi_at += coef.shape[2]

    d = np.ascontiguousarray(orbits.d[keep], dtype=float)
    si = np.ascontiguousarray(orbits.i[keep])
    sj = np.ascontiguousarray(orbits.j[keep])
    selfp = np.zeros(len(keep), bool) if self_pair is None else np.ascontiguousarray(self_pair[keep])
    weight = weight[keep]
    if units is not None:
        ud = np.ascontiguousarray(orbits.d[rep], dtype=float)
        ui, uj = np.ascontiguousarray(units.ui), np.ascontiguousarray(units.uj)
        b = np.asarray(b, dtype=float)
    if lattice is not None:
        cls, R, offsets, rmin, rlen = lattice
        cls_e, R_e = np.ascontiguousarray(cls[: len(keep)]), np.ascontiguousarray(R[: len(keep)])
        cls_u, R_u = np.ascontiguousarray(cls[len(keep) :]), np.ascontiguousarray(R[len(keep) :])
        index_e, coef_e = np.ascontiguousarray(full_index[keep]), np.ascontiguousarray(full_coef[keep])
        index_u, coef_u = np.ascontiguousarray(full_index[rep]), np.ascontiguousarray(full_coef[rep])
    else:  # reference kernels, one channel at a time
        per = []
        for (n_col, index, coef, _, sine), c0 in zip(channels, starts):
            index, coef = np.asarray(index), np.asarray(coef, float)
            per.append((int(c0), int(c0) + n_col, bool(sine), np.ascontiguousarray(index[keep]),
                        np.ascontiguousarray(coef[keep]), np.ascontiguousarray(index[rep]),
                        np.ascontiguousarray(coef[rep])))

    A = np.zeros((len(h), n_total))
    mats, fractions = operator_weights(operators)
    for W, fraction in zip(mats, fractions):
        w = weight * bin_factor(d @ W.T, widths, projection) if widths is not None else weight
        w = np.ascontiguousarray(w * fraction)  # the operator average, folded into the weights
        if units is not None:
            DW = ud @ W.T
            if widths is not None:
                uw = bin_factor(DW, widths, projection)
                eps = 1e-4  # central differences of the bin factor (rotated pair vectors)
                ug = np.stack([(bin_factor(DW + eps * e, widths, projection) - bin_factor(DW - eps * e, widths,
                                                                                            projection)) / (2 * eps)
                               for e in np.eye(3)], axis=1)
            else:
                uw, ug = np.ones(len(rep)), np.zeros((len(rep), 3))
            uw = np.ascontiguousarray(uw * fraction, dtype=float)
            ug = np.ascontiguousarray(ug * fraction, dtype=float)
        for start in range(0, len(h), tile):
            hw = np.ascontiguousarray(h[start : start + tile] @ W)
            f, fself = factors(hw)
            f = np.ascontiguousarray(f, dtype=float)
            fself = f if fself is None else np.ascontiguousarray(fself, dtype=float)
            phis = [np.asarray(c[3](hw), dtype=float).reshape(len(hw), -1) for c in channels]
            out = A[start : start + tile]
            parts = None
            if units is not None:
                F, G = units.structure_factors(hw, b, f, W, moments=widths is not None)
                parts = (np.ascontiguousarray(F.real), np.ascontiguousarray(F.imag), np.ascontiguousarray(G.real),
                         np.ascontiguousarray(G.imag))
            if lattice is not None:
                phi = np.ascontiguousarray(np.hstack(phis))
                if len(keep):
                    accumulate_rows_lattice(hw, cls_e, R_e, offsets, rmin, rlen, w, si, sj, selfp, f, fself, index_e,
                                            coef_e, phi, slot_sine, slot_phi, slot_m, out)
                if parts is not None:
                    accumulate_unit_rows_lattice(hw, cls_u, R_u, offsets, rmin, rlen, uw, ug, ui, uj, *parts,
                                                 index_u, coef_u, phi, slot_sine, slot_phi, slot_m, out)
                continue
            for (c0, c1, sine, idx_e, cf_e, idx_u, cf_u), phi in zip(per, phis):
                sub = np.zeros((len(hw), c1 - c0))
                phi = np.ascontiguousarray(phi)
                if len(keep):
                    accumulate_rows(hw, d, w, si, sj, selfp, f, fself, sine, idx_e, cf_e, phi, sub)
                if parts is not None:
                    accumulate_unit_rows(hw, ud, uw, ug, ui, uj, *parts, sine, idx_u, cf_u, phi, sub)
                out[:, c0:c1] += sub
    return A


def structural_channels(orbits, structure, occupancy=True, vectors=None, tensors=None):
    """
    Slot specifications of the occupancy, size-effect and displacement channels, for :func:`structural_design`.

    The same columns as :func:`design_matrix`, :func:`size_effect_design_matrix`
    and :func:`displacement_design_matrix` (computed once, e.g. when a model
    is built).
    """

    from rmc_discord.pairs.symmetry import coefficient_slots, vector_slots

    channels = []
    if occupancy:
        channels.append((orbits.n_orbits, orbits.orbit[:, None], np.ones((len(orbits), 1, 1)),
                         lambda hw: np.ones((len(hw), 1)), False))
    if vectors is not None:
        index, value = vector_slots(vectors, len(orbits))
        channels.append((len(vectors), index, value, structure.Q, True))
    if tensors is not None:
        index, value = coefficient_slots(tensors, len(orbits), (3, 3))
        V6 = _tensor_components(value.reshape(-1, 3, 3)).reshape(value.shape[:2] + (6,))
        channels.append((len(tensors), index, V6, lambda hw: _quadratic_components(structure.Q(hw)), False))
    return channels


def structural_design(h, orbits, sites, structure, channels, widths=None, projection=None, operators=None,
                      thermal=True, units=None):
    """
    Columns of several structural channels (:func:`structural_channels`) in one pass, side by side.

    Equal to the separate design matrices concatenated; each pair's phase,
    the Debye-Waller factors and the unit structure factors are shared.
    """

    h = np.asarray(h, dtype=float).reshape(-1, 3)
    b = np.asarray(sites.b)
    if operators is None or len(operators) == 0:
        operators = [np.eye(3)]
    U6 = _tensor_components(sites.U)
    return _fused_channels(h, orbits, operators, widths, projection, b[orbits.i] * b[orbits.j], channels,
                           _thermal_factors(structure, U6, thermal, sites), units=units, b=b)


def _thermal_factors(structure, U6, thermal, sites=None):
    """
    Per-row site factors ``exp(-Q^T U Q / 2)`` (or ones), times the X-ray
    form ``f(Q)/f(0)`` of the sites when they carry one (:meth:`Sites.form`).
    """

    xray = sites is not None and getattr(sites, "radiation", "neutron") == "xray"

    def factors(hw):
        f = np.ones((len(hw), len(U6)))
        if thermal or xray:
            Q = structure.Q(hw)
            if thermal:
                f = np.exp(-0.5 * _quadratic_components(Q) @ U6.T)
            if xray:
                f = f * sites.form(np.linalg.norm(Q, axis=1))
        return f, None

    return factors


def evaluate(h, terms, structure, max_elements=2**22, check=False):
    r"""
    Diffuse intensity of pair terms at arbitrary reciprocal positions.

    Computes

    .. math::

        I(\mathbf{Q}) = \sum_p w_p \cos(2\pi\, \mathbf{h} \cdot \mathbf{d}_p)
        \exp\left(-\tfrac{1}{2} \mathbf{Q}^\mathsf{T} U_p \mathbf{Q}\right)

    by direct summation in tiles of at most ``max_elements`` Q-term
    products, never forming the full Q-by-terms matrix.

    Parameters
    ----------
    h : array_like, (..., 3)
        Miller indices in r.l.u.
    terms : PairTerms
        Reversal-closed pair terms.
    structure : Structure
        Supplies the reciprocal metric for the Gaussian factors.
    max_elements : int, optional
        Tile size bound.
    check : bool, optional
        Also accumulate the sine sum and raise if the terms are not
        reversal closed.

    Returns
    -------
    I : ndarray, (...)
        Intensity in :math:`\mathrm{fm}^2` per unit cell.

    """

    h = np.asarray(h, dtype=float)
    shape = h.shape[:-1]
    h = h.reshape(-1, 3)
    d = np.asarray(terms.d, dtype=float)
    w = np.asarray(terms.w, dtype=float)

    U6 = None if terms.U is None else _tensor_components(terms.U)
    tile = max(1, max_elements // max(1, len(w)))

    I = np.empty(len(h))
    imag = 0.0
    for start in range(0, len(h), tile):
        hs = h[start : start + tile]
        phase = 2 * np.pi * hs @ d.T
        weight = np.broadcast_to(w, phase.shape)
        if U6 is not None:
            Q6 = _quadratic_components(structure.Q(hs))
            weight = w * np.exp(-0.5 * Q6 @ U6.T)
        I[start : start + tile] = np.einsum("qp,qp->q", np.cos(phase), weight)
        if check:
            s = np.einsum("qp,qp->q", np.sin(phase), weight)
            imag = max(imag, np.abs(s).max())

    if check:
        scale = max(np.abs(I).max(), np.abs(w).sum() * 1e-12)
        if imag > 1e-8 * scale:
            raise ValueError(f"Terms not reversal closed (|Im| = {imag:g})")
    return I.reshape(shape)


def bin_factor(d, widths, projection=None):
    r"""
    Attenuation of pair terms by averaging over histogram bins.

    A bin spans widths :math:`\Delta u_a` along the axes of the volume,
    whose Miller indices are :math:`\mathbf{h} = W\mathbf{u}`. Since
    :math:`\mathbf{h}\cdot\mathbf{d} = \mathbf{u}\cdot(W^\mathsf{T}
    \mathbf{d})`, averaging :math:`e^{2\pi i \mathbf{h}\cdot\mathbf{d}}`
    over the bin multiplies a term by

    .. math::

        \prod_a \operatorname{sinc}\!\left(\Delta u_a\,
        (W^\mathsf{T}\mathbf{d})_a\right).

    Parameters
    ----------
    d : ndarray, (n, 3)
        Pair vectors in fractional coordinates.
    widths : array_like, (3,)
        Bin widths along the volume axes ``u``.
    projection : ndarray, (3, 3), optional
        The projection matrix :math:`W` of the volume; identity (axes
        along h, k, l) by default.

    Returns
    -------
    factor : ndarray, (n,)

    """

    d = np.asarray(d, dtype=float)
    if projection is not None:
        d = d @ np.asarray(projection, dtype=float)
    return np.prod(np.sinc(np.asarray(widths, dtype=float) * d), axis=1)


def design_matrix(
    h,
    orbits,
    sites,
    structure,
    widths=None,
    thermal=True,
    b=None,
    max_elements=2**22,
    operators=None,
    projection=None,
    backend=None,
    units=None,
):
    r"""
    Intensity per unit covariance of each pair orbit.

    Column :math:`k` is

    .. math::

        A_k(\mathbf{h}) = \frac{1}{n_W} \sum_{W} \sum_{p \in k} b_i b_j\,
        e^{-W_i - W_j}
        \cos(2\pi\, \mathbf{h} \cdot R_W\mathbf{d}_p)\,
        \beta(R_W \mathbf{d}_p),

    averaged over rotations :math:`R_W` (``h @ W``), with the bin factor
    :math:`\beta` of :func:`bin_factor` and Debye-Waller factors at
    :math:`\mathbf{h} R_W`, so that :math:`I = A \mathbf{c}` for orbit
    coefficients :math:`\mathbf{c}`. The bin is the measured one around
    :math:`\mathbf{h}` for every image, which is why the rotation acts
    on the pair vector inside the bin factor.

    Parameters
    ----------
    h : array_like, (m, 3)
        Miller indices in r.l.u.
    orbits : PairOrbits
        Pairs and their orbits.
    sites : Sites
        Participating positions.
    structure : Structure
        Supplies the reciprocal metric.
    widths : array_like, (3,), optional
        Histogram bin widths along the volume axes for exact bin
        averaging.
    thermal : bool, optional
        Include Debye-Waller factors.
    b : array_like, (n,), optional
        Scattering lengths in fm. Defaults to neutron values.
    max_elements : int, optional
        Tile size bound on Q-by-pair products.
    operators : ndarray of int, (n, 3, 3), optional
        Average over ``h @ W`` for these rotations, e.g. the coset
        representatives of a data symmetry higher than that of the
        structure
        (:func:`~rmc_discord.pairs.selection.coset_operators`).
    projection : ndarray, (3, 3), optional
        Projection matrix of the volume (``Volume.W``) when its axes are
        not along h, k, l.
    backend : {"numba", "numpy"}, optional
        Fused threaded kernel or NumPy reference; :data:`BACKEND` by
        default.
    units : UnitPairs, optional
        Rigid units factored out of the pair sums
        (:func:`~rmc_discord.pairs.units.unit_pairs`, numba backend; also
        for the size-effect and displacement matrices): the columns are
        then valid only for coefficients satisfying the unit
        constraints, i.e. for ``A @ c`` and ``A @ N``.

    Returns
    -------
    A : ndarray, (m, n_orbits)

    """

    from scipy.sparse import csr_matrix

    h = np.asarray(h, dtype=float).reshape(-1, 3)
    b = sites.b if b is None else np.asarray(b)
    if operators is None or len(operators) == 0:
        operators = [np.eye(3)]
    U6 = _tensor_components(sites.U)
    factors = _thermal_factors(structure, U6, thermal, sites)
    if (backend or BACKEND) == "numba":
        return _fused(h, orbits, orbits.n_orbits, operators, widths, projection, b[orbits.i] * b[orbits.j],
                      orbits.orbit[:, None], np.ones((len(orbits), 1, 1)), lambda hw: np.ones((len(hw), 1)),
                      factors, units=units, b=b)
    tile = max(1, max_elements // max(1, len(orbits)))

    A = np.zeros((len(h), orbits.n_orbits))
    for W, fraction in zip(*operator_weights(operators)):
        # (h W) . d = h . (W d): rotate the pair vectors
        d = orbits.d @ W.T
        w = fraction * b[orbits.i] * b[orbits.j]
        if widths is not None:
            w = w * bin_factor(d, widths, projection)
        S = csr_matrix(
            (w, (np.arange(len(orbits)), orbits.orbit)),
            shape=(len(orbits), orbits.n_orbits),
        )
        for start in range(0, len(h), tile):
            hs = h[start : start + tile]
            X = np.cos(2 * np.pi * hs @ d.T)
            dw = factors(hs @ W)[0]
            X *= dw[:, orbits.i] * dw[:, orbits.j]
            A[start : start + tile] += (S.T @ X.T).T
    return A


def size_effect_design_matrix(
    h,
    orbits,
    vectors,
    sites,
    structure,
    widths=None,
    thermal=True,
    b=None,
    max_elements=2**22,
    operators=None,
    projection=None,
    backend=None,
    units=None,
):
    r"""
    Intensity per unit size-effect coefficient.

    To first order in the displacement :math:`\mathbf{v} = n\mathbf{u}`
    of present atoms, the occupation-displacement cross term is

    .. math::

        I_\mathrm{size}(\mathbf{Q}) = -\sum_p b_i b_j\,
        (\mathbf{Q} \cdot \boldsymbol{\sigma}_p)
        \sin(2\pi\, \mathbf{h} \cdot \mathbf{d}_p),
        \qquad
        \boldsymbol{\sigma}_p = \langle \delta n_i(\mathbf{0})\,
        \mathbf{v}_j(\mathbf{R}) \rangle
        - \langle \mathbf{v}_i(\mathbf{0})\,
        \delta n_j(\mathbf{R}) \rangle,

    with :math:`\boldsymbol{\sigma}_p = \sum_k \theta_k
    \mathbf{v}_{pk}` from :func:`~rmc_discord.pairs.symmetry.vector_orbits`.
    It is odd in :math:`\mathbf{Q} - \mathbf{G}` about Bragg positions
    (asymmetric diffuse) and grows linearly with :math:`|\mathbf{Q}|`.
    Debye-Waller, bin and symmetry averaging follow
    :func:`design_matrix`.

    Parameters
    ----------
    h : array_like, (m, 3)
        Miller indices in r.l.u.
    orbits : PairOrbits
    vectors : VectorOrbits
    sites : Sites
    structure : Structure
    widths, thermal, b, max_elements, operators, projection, backend
        As for :func:`design_matrix`.

    Returns
    -------
    A : ndarray, (m, len(vectors))
        Columns in units of intensity per Angstrom of coefficient.

    """

    from scipy.sparse import csr_matrix

    from rmc_discord.pairs.symmetry import vector_slots

    h = np.asarray(h, dtype=float).reshape(-1, 3)
    b = sites.b if b is None else np.asarray(b)
    if operators is None or len(operators) == 0:
        operators = [np.eye(3)]
    index, value = vector_slots(vectors, len(orbits))
    U6 = _tensor_components(sites.U)
    factors = _thermal_factors(structure, U6, thermal, sites)
    if (backend or BACKEND) == "numba":
        return _fused(h, orbits, len(vectors), operators, widths, projection, b[orbits.i] * b[orbits.j],
                      index, value, structure.Q, _thermal_factors(structure, U6, thermal, sites), sine=True,
                      units=units, b=b)
    tile = max(1, max_elements // max(1, 3 * len(orbits)))

    A = np.zeros((len(h), len(vectors)))
    for W, fraction in zip(*operator_weights(operators)):
        d_rot = orbits.d @ W.T  # (h W) . d = h . (W d)
        w = fraction * b[orbits.i] * b[orbits.j]
        if widths is not None:
            w = w * bin_factor(d_rot, widths, projection)
        for start in range(0, len(h), tile):
            hs = h[start : start + tile]
            hw = hs @ W
            X = -np.sin(2 * np.pi * hw @ orbits.d.T) * w
            dw = factors(hw)[0]
            X *= dw[:, orbits.i] * dw[:, orbits.j]
            Q = structure.Q(hw)
            for s in range(index.shape[1]):
                k = index[:, s]
                used = k >= 0
                proj = Q @ value[used, s].T  # (t, pairs)
                S = csr_matrix(
                    (np.ones(used.sum()), (np.arange(used.sum()), k[used])),
                    shape=(used.sum(), len(vectors)),
                )
                A[start : start + tile] += (S.T @ (X[:, used] * proj).T).T
    return A


def displacement_design_matrix(
    h,
    orbits,
    tensors,
    sites,
    structure,
    widths=None,
    thermal=True,
    b=None,
    max_elements=2**22,
    operators=None,
    projection=None,
    backend=None,
    units=None,
):
    r"""
    Intensity per unit displacement-displacement coefficient.

    To second order in the displacement :math:`\mathbf{v} = n\mathbf{u}`
    of present atoms, correlated displacements contribute

    .. math::

        I_\mathrm{disp}(\mathbf{Q}) = \sum_p b_i b_j\,
        (\mathbf{Q}^{\mathsf{T}} V_p \mathbf{Q})
        \cos(2\pi\, \mathbf{h} \cdot \mathbf{d}_p)\, e^{-W_i - W_j},
        \qquad
        V_p = \langle \mathbf{v}_i(\mathbf{0})\,
        \mathbf{v}_j(\mathbf{R})^{\mathsf{T}} \rangle,

    with :math:`V_p = \sum_k \theta_k V_{pk}` from
    :func:`~rmc_discord.pairs.symmetry.tensor_orbits`. It grows as
    :math:`|\mathbf{Q}|^2`. Debye-Waller, bin and symmetry averaging
    follow :func:`design_matrix`.

    Parameters
    ----------
    h : array_like, (m, 3)
    orbits : PairOrbits
    tensors : TensorOrbits
    sites : Sites
    structure : Structure
    widths, thermal, b, max_elements, operators, projection, backend
        As for :func:`design_matrix`.

    Returns
    -------
    A : ndarray, (m, len(tensors))
        Columns in units of intensity per Angstrom^2 of coefficient.

    """

    from scipy.sparse import csr_matrix

    from rmc_discord.pairs.symmetry import coefficient_slots

    h = np.asarray(h, dtype=float).reshape(-1, 3)
    b = sites.b if b is None else np.asarray(b)
    if operators is None or len(operators) == 0:
        operators = [np.eye(3)]
    index, value = coefficient_slots(tensors, len(orbits), (3, 3))
    U6 = _tensor_components(sites.U)
    factors = _thermal_factors(structure, U6, thermal, sites)
    if (backend or BACKEND) == "numba":
        V6 = _tensor_components(value.reshape(-1, 3, 3)).reshape(value.shape[:2] + (6,))
        return _fused(h, orbits, len(tensors), operators, widths, projection, b[orbits.i] * b[orbits.j],
                      index, V6, lambda hw: _quadratic_components(structure.Q(hw)),
                      factors, units=units, b=b)
    tile = max(1, max_elements // max(1, 6 * len(orbits)))

    A = np.zeros((len(h), len(tensors)))
    for W, fraction in zip(*operator_weights(operators)):
        d_rot = orbits.d @ W.T
        w = fraction * b[orbits.i] * b[orbits.j]
        if widths is not None:
            w = w * bin_factor(d_rot, widths, projection)
        for start in range(0, len(h), tile):
            hw = h[start : start + tile] @ W
            X = np.cos(2 * np.pi * hw @ orbits.d.T) * w
            Q6 = _quadratic_components(structure.Q(hw))
            dw = factors(hw)[0]
            X *= dw[:, orbits.i] * dw[:, orbits.j]
            for s in range(index.shape[1]):
                k = index[:, s]
                used = k >= 0
                proj = Q6 @ _tensor_components(value[used, s]).T
                S = csr_matrix(
                    (np.ones(used.sum()), (np.arange(used.sum()), k[used])),
                    shape=(used.sum(), len(tensors)),
                )
                A[start : start + tile] += (S.T @ (X[:, used] * proj).T).T
    return A


def magnetic_amplitude(sites, ions, moments, g=None):
    r"""
    Magnetic scattering amplitudes of the positions.

    Position :math:`i` carries the moment of whichever kind occupies it.
    With kinds :math:`k` of fraction :math:`c_k`, moment :math:`\mu_k`
    (Bohr magnetons) and form factor :math:`f_k(Q)`, the pair amplitude
    is :math:`a_i = p \sum_k c_k \mu_k f_k(Q) / \sum_k c_k` and the self
    amplitude is :math:`a^2_{ii} = p^2 \sum_k c_k \mu_k^2 f_k^2(Q) /
    \sum_k c_k`, with :math:`p = 2.69544` fm (chemical-magnetic cross
    correlations are neglected).

    Parameters
    ----------
    sites : Sites
        Magnetic positions, one entry per position (e.g. ``"Fe1"`` of a
        mixed Fe1/Mn1 site).
    ions : dict
        ``{label: ion}`` or ``{label: [(fraction, ion), ...]}`` for mixed
        positions, e.g. ``{"Fe1": [(0.77, "Fe3+"), (0.23, "Mn3+")]}``; an
        ion of None is a non-magnetic occupant (or vacancy).
    moments : dict
        ``{ion: moment}`` in Bohr magnetons.
    g : dict, optional
        ``{ion: g}`` Lande factors (2 by default), entering
        :math:`f = \langle j_0\rangle + (2/g - 1)\langle j_2\rangle`.

    Returns
    -------
    amplitude : callable
        ``amplitude(Q_norm, columns=None) -> (a, a2)``, arrays of shape
        ``(m, n_sites)`` (or ``(m, len(columns))`` for selected positions)
        in fm and fm^2.

    """

    from rmc_discord.crystal.tables import MAGNETIC_LENGTH, magnetic_form_factor

    g = g or {}
    kinds = []
    for label in sites.label:
        spec = ions[label]
        kinds.append([(1.0, spec)] if isinstance(spec, str) else [(float(c), ion) for c, ion in spec])

    keys = [tuple(k) for k in kinds]
    unique = list(dict.fromkeys(keys))
    kind_of = np.array([unique.index(k) for k in keys])

    def amplitude(Q, columns=None):
        Q = np.asarray(Q, float)
        columns = np.arange(len(sites)) if columns is None else np.asarray(columns)
        need = np.unique(kind_of[columns])
        cache, per_kind = {}, {}
        for u in need:  # one evaluation per distinct occupant mixture
            comps = unique[u]
            total = sum(c for c, _ in comps)
            a_u, a2_u = np.zeros(len(Q)), np.zeros(len(Q))
            for c, ion in comps:
                if ion is None or not moments.get(ion):
                    continue
                if ion not in cache:
                    cache[ion] = magnetic_form_factor(ion, Q, g.get(ion, 2.0))
                term = MAGNETIC_LENGTH * moments[ion] * cache[ion]
                a_u += c * term / total
                a2_u += c * term**2 / total
            per_kind[u] = (a_u, a2_u)
        a = np.empty((len(Q), len(columns)))
        a2 = np.empty_like(a)
        for k, col in enumerate(columns):
            a[:, k], a2[:, k] = per_kind[kind_of[col]]
        return a, a2

    return amplitude


def magnetic_design_matrix(
    h,
    orbits,
    sites,
    structure,
    amplitude,
    tensors=None,
    widths=None,
    thermal=True,
    max_elements=2**22,
    operators=None,
    projection=None,
    backend=None,
):
    r"""
    Magnetic intensity per unit spin correlation.

    Unpolarized neutrons see the moments perpendicular to
    :math:`\mathbf{Q}`:

    .. math::

        I(\mathbf{Q}) = \sum_p a_i a_j\, e^{-W_i - W_j}
        \operatorname{tr}\!\left[(1 - \hat{\mathbf{Q}}\hat{\mathbf{Q}}^\mathsf{T})
        V_p\right] \cos(2\pi\, \mathbf{h}\cdot\mathbf{d}_p),
        \qquad V_p = \langle \hat{\mathbf{S}}_i(\mathbf{0})\,
        \hat{\mathbf{S}}_j(\mathbf{R})^\mathsf{T}\rangle,

    with amplitudes from :func:`magnetic_amplitude` (the self amplitude on
    zero-length pairs). Only the symmetric part of :math:`V_p` is seen;
    spin products transform as polar tensors, so
    :func:`~rmc_discord.pairs.symmetry.tensor_orbits` gives their
    symmetry-adapted basis.

    * Isotropic (``tensors`` is None): :math:`V_p = C_p\, \mathbb{1}/3`
      with :math:`C_p = \langle \hat{\mathbf{S}}_i \cdot
      \hat{\mathbf{S}}_j\rangle`, one column per pair orbit with weight
      :math:`2/3`. The self orbits have :math:`C = 1` (fix them to set
      the absolute scale, or drop them for difference data).
    * Anisotropic: one column per symmetric tensor coefficient.

    Debye-Waller, bin and symmetry averaging follow :func:`design_matrix`.

    Parameters
    ----------
    h : array_like, (m, 3)
    orbits : PairOrbits
    sites : Sites
        Magnetic positions.
    structure : Structure
    amplitude : callable
        From :func:`magnetic_amplitude`.
    tensors : TensorOrbits, optional
        Anisotropic spin-tensor basis.
    widths, thermal, max_elements, operators, projection, backend
        As for :func:`design_matrix`.

    Returns
    -------
    A : ndarray, (m, n_orbits) or (m, len(tensors))

    """

    from scipy.sparse import csr_matrix

    from rmc_discord.pairs.symmetry import coefficient_slots

    h = np.asarray(h, dtype=float).reshape(-1, 3)
    if operators is None or len(operators) == 0:
        operators = [np.eye(3)]
    self_pair = (orbits.i == orbits.j) & np.all(orbits.R == 0, axis=1)
    U6 = _tensor_components(sites.U)
    if tensors is None:
        n_col = orbits.n_orbits
        tile = max(1, max_elements // max(1, len(orbits)))
    else:
        index, value = coefficient_slots(tensors, len(orbits), (3, 3))
        n_col = len(tensors)
        tile = max(1, max_elements // max(1, 6 * len(orbits)))

    if (backend or BACKEND) == "numba":

        def factors(hw):
            Q = structure.Q(hw)
            a, a2 = amplitude(np.linalg.norm(Q, axis=1))
            if thermal:
                dw = np.exp(-0.5 * _quadratic_components(Q) @ U6.T)
                return a * dw, a2 * dw * dw
            return a, a2

        if tensors is None:
            return _fused(h, orbits, n_col, operators, widths, projection, 2.0 / 3.0, orbits.orbit[:, None],
                          np.ones((len(orbits), 1, 1)), lambda hw: np.ones((len(hw), 1)), factors,
                          self_pair=self_pair)

        def features(hw):
            Q = structure.Q(hw)
            norm = np.linalg.norm(Q, axis=1, keepdims=True)
            return np.hstack([np.ones((len(Q), 1)), _quadratic_components(Q / np.where(norm > 0, norm, 1.0))])

        V6 = _tensor_components(value.reshape(-1, 3, 3)).reshape(value.shape[:2] + (6,))
        coef = np.concatenate([V6[..., :3].sum(-1, keepdims=True), -V6], -1)
        return _fused(h, orbits, n_col, operators, widths, projection, 1.0, index, coef, features, factors,
                      self_pair=self_pair)

    A = np.zeros((len(h), n_col))
    for W, fraction in zip(*operator_weights(operators)):
        d_rot = orbits.d @ W.T
        beta = fraction * (bin_factor(d_rot, widths, projection) if widths is not None else np.ones(len(orbits)))
        for start in range(0, len(h), tile):
            hw = h[start : start + tile] @ W
            Q = structure.Q(hw)
            a, a2 = amplitude(np.linalg.norm(Q, axis=1))
            X = np.cos(2 * np.pi * hw @ orbits.d.T) * beta
            X *= np.where(self_pair, a2[:, orbits.i], a[:, orbits.i] * a[:, orbits.j])
            if thermal:
                dw = np.exp(-0.5 * _quadratic_components(Q) @ U6.T)
                X *= dw[:, orbits.i] * dw[:, orbits.j]
            if tensors is None:
                S = csr_matrix(
                    (np.full(len(orbits), 2.0 / 3.0), (np.arange(len(orbits)), orbits.orbit)),
                    shape=(len(orbits), n_col),
                )
                A[start : start + tile] += (S.T @ X.T).T
                continue
            norm = np.linalg.norm(Q, axis=1, keepdims=True)
            Qh6 = _quadratic_components(Q / np.where(norm > 0, norm, 1.0))
            for s in range(index.shape[1]):
                k = index[:, s]
                used = k >= 0
                V6 = _tensor_components(value[used, s])
                proj = V6[:, :3].sum(1)[None, :] - Qh6 @ V6.T
                S = csr_matrix(
                    (np.ones(used.sum()), (np.arange(used.sum()), k[used])),
                    shape=(used.sum(), n_col),
                )
                A[start : start + tile] += (S.T @ (X[:, used] * proj).T).T
    return A
