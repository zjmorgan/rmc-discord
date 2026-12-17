r"""
Streaming least squares from accumulated normal equations.

Design matrices for :math:`10^6` intensities and hundreds of columns do
not fit in memory. They are row-separable, so the weighted Gram matrix
:math:`G = X^\mathsf{T} W X`, :math:`\mathbf{g} = X^\mathsf{T} W
\mathbf{y}` and :math:`y^\mathsf{T} W y` are accumulated tile by tile,
with :math:`X = [A \mid B]` the design columns of the pair orbits and the
background basis. The refinement of :func:`~rmc_discord.pairs.refine.refine`
(constraints :math:`\mathbf{c} = \mathbf{c}_0 + N\boldsymbol{\theta}`,
scale set by fixed coefficients, ridge, rank cutoff) then needs only
these :math:`k \times k` matrices, and the :math:`\chi^2` of any solution
on held-out data follows from that set's own normal equations.
"""

from dataclasses import dataclass, field

import numpy as np

from rmc_discord.pairs.refine import Refinement


@dataclass
class NormalEquations:
    """
    Weighted normal equations of columns ``[A | B]``.

    Attributes
    ----------
    n_design, n_background : int
        Number of design (orbit) and background columns.
    G : ndarray, (k, k)
        :math:`X^\\mathsf{T} W X`.
    g : ndarray, (k,)
        :math:`X^\\mathsf{T} W \\mathbf{y}`.
    yy : float
        :math:`\\mathbf{y}^\\mathsf{T} W \\mathbf{y}`.
    n_obs : int
        Rows added.

    """

    n_design: int
    n_background: int = 0
    G: np.ndarray = field(default=None)
    g: np.ndarray = field(default=None)
    yy: float = 0.0
    n_obs: int = 0

    def __post_init__(self):
        k = self.n_design + self.n_background
        if self.G is None:
            self.G = np.zeros((k, k))
        if self.g is None:
            self.g = np.zeros(k)

    def add(self, A, y, sigma, B=None):
        """Accumulate rows with design ``A``, background ``B``, data ``y`` and errors ``sigma``."""

        A = np.asarray(A, float)
        X = A if B is None or self.n_background == 0 else np.hstack([A, np.asarray(B, float)])
        if X.shape[1] != len(self.g):
            raise ValueError(f"expected {len(self.g)} columns, got {X.shape[1]}")
        w = 1.0 / np.asarray(sigma, float) ** 2
        Xw = X * w[:, None]
        self.G += X.T @ Xw
        self.g += Xw.T @ y
        self.yy += float(np.sum(w * y * y))
        self.n_obs += len(y)
        return self

    def chi2(self, q):
        """Weighted squared residual of column coefficients ``q`` (design then background)."""

        q = np.asarray(q, float)
        return float(self.yy - 2 * q @ self.g + q @ self.G @ q)

    def select(self, design=None, background=True):
        """Equations restricted to some design columns (and optionally no background)."""

        nd, nb = self.n_design, self.n_background
        design = np.arange(nd) if design is None else np.asarray(design)
        cols = np.concatenate([design, nd + np.arange(nb)]) if background else design
        return NormalEquations(len(design), nb if background else 0, self.G[np.ix_(cols, cols)].copy(),
                               self.g[cols].copy(), self.yy, self.n_obs)


def accumulate(design, h, y, sigma, background=None, split=None, tile=20000, transform=None):
    """
    Normal equations for rows of ``h`` in tiles.

    Parameters
    ----------
    design : callable
        ``design(h_tile) -> A_tile`` (e.g. a closure over
        :func:`~rmc_discord.pairs.design.design_matrix`); several channels
        are concatenated by the caller.
    h, y, sigma : ndarray
        Positions (m, 3), intensities and uncertainties.
    background : callable, optional
        ``background(h_tile) -> B_tile``.
    split : ndarray of bool, optional
        Held-out rows; their equations are accumulated separately.
    tile : int, optional
        Rows per tile.
    transform : ndarray, (n_design, n), optional
        Accumulate the equations of ``A @ transform`` instead of ``A``,
        e.g. :func:`parameter_transform` of the constraints, so that the
        Gram matrices are those of the free parameters (``n`` columns)
        rather than of all orbit coefficients.

    Returns
    -------
    train : NormalEquations
    test : NormalEquations or None
        Held-out equations if ``split`` is given.

    """

    train = test = None
    for start in range(0, len(h), tile):
        sl = slice(start, start + tile)
        A = design(h[sl])
        if transform is not None:
            A = A @ transform
        B = background(h[sl]) if background is not None else None
        if train is None:
            nb = 0 if B is None else B.shape[1]
            train = NormalEquations(A.shape[1], nb)
            test = NormalEquations(A.shape[1], nb) if split is not None else None
        held = np.zeros(len(A), bool) if split is None else np.asarray(split[sl])
        if np.any(~held):
            train.add(A[~held], y[sl][~held], sigma[sl][~held], None if B is None else B[~held])
        if np.any(held):
            test.add(A[held], y[sl][held], sigma[sl][held], None if B is None else B[held])
    return train, test


def poisson_deviance(counts, expected):
    r"""Poisson deviance :math:`2\sum [N \ln(N/\lambda) - (N - \lambda)]` (per row)."""

    N, lam = np.asarray(counts, float), np.asarray(expected, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.where(N > 0, N * np.log(N / lam), 0.0)
    return 2 * (log - (N - lam))


def profile_background(mu, counts, exposure, background_counts, background_exposure, scale=1.0):
    r"""
    Background rate maximizing the likelihood of a bin with a measured background.

    The sample counts are :math:`N \sim \mathrm{Poisson}(E(\mu + t\beta))`
    and the background counts :math:`N_b \sim \mathrm{Poisson}(E_b \beta)`
    with an unknown rate :math:`\beta \ge 0` per bin and the background
    scale :math:`t`. For given :math:`\mu \ge 0`, :math:`\partial \ell /
    \partial \beta = 0` is the quadratic

    .. math::

        (Et + E_b)\,t\,\beta^2 - [(N + N_b)t - (Et + E_b)\mu]\,\beta
        - N_b \mu = 0,

    whose non-negative root is returned (the profile likelihood of
    Cash's W statistic, with the scale).

    Returns
    -------
    beta : ndarray
    """

    mu, N, E = np.asarray(mu, float), np.asarray(counts, float), np.asarray(exposure, float)
    Nb, Eb = np.asarray(background_counts, float), np.asarray(background_exposure, float)
    t = float(scale)
    a = (E * t + Eb) * t
    b = (N + Nb) * t - (E * t + Eb) * mu
    c = Nb * mu
    disc = np.sqrt(b * b + 4 * a * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(b >= 0, (b + disc) / (2 * a), 2 * c / (disc - b))
    return np.where(np.isfinite(beta), np.maximum(beta, 0.0), 0.0)


def accumulate_poisson(design, h, counts, exposure, q=None, background=None, offset=None, split=None,
                       tile=20000, floor=0.1, background_counts=None, background_exposure=None,
                       background_scale=1.0):
    r"""
    Normal equations of one Fisher-scoring step for Poisson counts.

    The counts are :math:`N_i \sim \mathrm{Poisson}(E_i \mu_i)` with
    exposure :math:`E_i` and model intensity :math:`\mu_i = \mathbf{x}_i
    \cdot \mathbf{q} + b_i`, linear in the column coefficients
    :math:`\mathbf{q}` of ``[A | B]`` plus a fixed ``offset`` :math:`b`.
    For an identity link the scoring step is weighted least squares of
    :math:`y_i - b_i` (:math:`y = N/E`) on :math:`\mathbf{x}_i` with
    weights :math:`E_i/\mu_i` evaluated at the current :math:`\mathbf{q}`,
    so these equations go to :func:`refine_normal` unchanged; at
    convergence their inverse is the inverse Fisher information (the
    covariance of the maximum-likelihood estimate).

    Parameters
    ----------
    design, h, background, split, tile
        As for :func:`accumulate`.
    counts, exposure : ndarray, (m,)
        :math:`N` and :math:`E`.
    q : ndarray, optional
        Current column coefficients (``[A | B]`` order). ``None`` starts
        from the observed counts, :math:`\mu = \max(N, 1)/E` (the
        weights of a Gaussian fit).
    offset : ndarray, (m,), optional
        Fixed background :math:`b` per row, on the scale of :math:`y`.
    floor : float, optional
        Expected counts :math:`E\mu` below this are raised to it in the
        weights and the statistics (a model at or below zero where counts
        were measured would have infinite deviance).
    background_counts, background_exposure : ndarray, (m,), optional
        Counts :math:`N_b` and exposure :math:`E_b` of a measured
        background, which contributes :math:`t\beta` (``background_scale``
        :math:`t`) to the sample's rate. Its rate :math:`\beta` is profiled
        out bin by bin (:func:`profile_background`): the scoring step uses
        the information of :math:`\mu` with :math:`\beta` eliminated,
        :math:`w = 1/(m/E + t^2\beta/E_b)`, :math:`m = \mu + t\beta`, and
        the working response :math:`\mu + (N/m - E)/w`. A background
        measured much longer than the sample (:math:`E_b \gg E`) gives the
        plug-in fit (:math:`\beta = N_b/E_b` as a fixed offset); one
        measured as long carries its own counting noise into the weights.
        The first pass (``q`` None) is the Gaussian fit of the subtracted
        data, :math:`y = N/E - tN_b/E_b` with
        :math:`\sigma^2 = \max(N,1)/E^2 + t^2\max(N_b,1)/E_b^2`.

    Returns
    -------
    train, test : NormalEquations
        ``test`` is None without ``split``.
    stats : dict
        For ``q`` (absent when ``q`` is None): ``deviance`` and
        ``pearson`` (:math:`\sum (N - E\mu)^2/E\mu`; with a measured
        background :math:`\sum w\,(N/E - tN_b/E_b - \mu)^2`) of the
        training and held-out rows (``*_test``), and ``floored`` rows. With
        a background the deviance includes its counts.

    """

    counts, exposure = np.asarray(counts, float), np.asarray(exposure, float)
    measured = background_counts is not None and float(background_scale) != 0
    if measured:
        background_counts = np.asarray(background_counts, float)
        background_exposure = np.asarray(background_exposure, float)
    t = float(background_scale)
    train = test = None
    stats = dict(deviance=0.0, pearson=0.0, deviance_test=0.0, pearson_test=0.0, floored=0)
    for start in range(0, len(h), tile):
        sl = slice(start, start + tile)
        A = design(h[sl])
        B = background(h[sl]) if background is not None else None
        if train is None:
            nb = 0 if B is None else B.shape[1]
            train = NormalEquations(A.shape[1], nb)
            test = NormalEquations(A.shape[1], nb) if split is not None else None
        N, E = counts[sl], exposure[sl]
        b = np.zeros(len(N)) if offset is None else np.asarray(offset[sl], float)
        if measured:
            Nb, Eb = background_counts[sl], background_exposure[sl]
        if q is None:
            mu = np.maximum(N, 1) / E
            sigma = np.sqrt(mu / E)
            y = N / E - b
            if measured:
                sigma = np.sqrt(mu / E + t * t * np.maximum(Nb, 1) / Eb**2)
                y = y - t * Nb / Eb
        else:
            X = A if B is None or train.n_background == 0 else np.hstack([A, B])
            mu = X @ q + b
            low = E * mu < floor
            stats["floored"] += int(low.sum())
            mu = np.where(low, floor / E, mu)
            if measured:
                beta = profile_background(mu, N, E, Nb, Eb, t)
                m = mu + t * beta
                w = E * Eb / (E * t * t * beta + Eb * m)
                sigma = 1 / np.sqrt(w)
                y = mu + (N / m - E) / w - b  # working response
            else:
                sigma = np.sqrt(mu / E)
                y = N / E - b
        held = np.zeros(len(A), bool) if split is None else np.asarray(split[sl])
        if q is not None:
            if measured:
                dev = poisson_deviance(N, E * m) + poisson_deviance(Nb, Eb * beta)
                pear = w * (N / E - t * Nb / Eb - mu) ** 2
            else:
                lam = E * mu
                dev, pear = poisson_deviance(N, lam), (N - lam) ** 2 / lam
            stats["deviance"] += float(dev[~held].sum())
            stats["pearson"] += float(pear[~held].sum())
            stats["deviance_test"] += float(dev[held].sum())
            stats["pearson_test"] += float(pear[held].sum())
        if np.any(~held):
            train.add(A[~held], y[~held], sigma[~held], None if B is None else B[~held])
        if np.any(held):
            test.add(A[held], y[held], sigma[held], None if B is None else B[held])
    return train, test, (stats if q is not None else None)


def _transform(neq, parameterization):
    """Map parameters ``p = (s?, u, beta)`` to columns: ``q = M p``."""

    c0, N = parameterization.c0, parameterization.N
    nd, nb = neq.n_design, neq.n_background
    k = N.shape[1]
    has_scale = bool(np.any(c0 != 0))
    offset = 1 if has_scale else 0
    M = np.zeros((nd + nb, offset + k + nb))
    if has_scale:
        M[:nd, 0] = c0
    M[:nd, offset : offset + k] = N
    M[nd:, offset + k :] = np.eye(nb)
    return M, has_scale, offset, k


def parameter_transform(parameterization):
    """
    Design-column map of the parameters of :func:`refine_normal`.

    Returns ``T = [c0 | N]`` (or ``N`` when no coefficient is fixed, i.e.
    no refined scale), so that ``A @ T`` are the columns of the scale and
    free parameters; equations accumulated with ``transform=T`` are
    refined with ``projected=True``.
    """

    c0, N = parameterization.c0, parameterization.N
    return np.column_stack([c0, N]) if np.any(c0 != 0) else np.asarray(N, float)


def _identity(neq, parameterization):
    """As :func:`_transform` for equations already in parameter columns."""

    has_scale = bool(np.any(parameterization.c0 != 0))
    offset = 1 if has_scale else 0
    k = parameterization.N.shape[1]
    if neq.n_design != offset + k:
        raise ValueError(f"expected {offset + k} parameter columns, got {neq.n_design}")
    return np.eye(neq.n_design + neq.n_background), has_scale, offset, k


def refine_normal(neq, fixed=None, parameterization=None, ridge=0.0, rcond=1e-10, relative=False,
                  projected=False, scale=None, normalized=False):
    r"""
    Refine from normal equations, as :func:`~rmc_discord.pairs.refine.refine`.

    The weighted Gram matrix of the parameters is diagonalized; its
    eigenvalues are the squared singular values of the weighted design
    matrix, cut at ``max(rcond, 1e-7)`` relative to the largest singular
    value (the normal equations square the condition number).

    Parameters
    ----------
    neq : NormalEquations
    fixed, parameterization, ridge, rcond
        As for :func:`~rmc_discord.pairs.refine.refine`.
    relative : bool, optional
        ``ridge`` is relative to the mean diagonal of the free-parameter
        normal matrix (independent of the data scale), e.g. ``1e-6`` to
        damp nearly collinear orbits.
    projected : bool, optional
        ``neq`` holds the equations of the parameters, accumulated with
        ``transform=parameter_transform(parameterization)``; the result is
        the same as from the equations of all orbit coefficients.
    scale : float, optional
        Hold the scale factor ``s`` at this (positive) value instead of
        refining it, when coefficients are fixed (``c0`` nonzero). The
        scale rests on the fixed terms alone (e.g. the self term and the
        exclusive pairs of a cluster); when a smooth background can mimic
        them it is poorly determined and may even refine negative, which
        flips the sign of every refined coefficient. A scale from another
        source (Bragg peaks, a fit with a stiffer background) avoids that.
    normalized : bool, optional
        Apply the cutoff to the Gram matrix of unit-norm columns, so that
        ``rcond`` is a relative singular value whatever the column scales:
        combinations the data barely determine (e.g. coefficients that
        twinning makes nearly indistinguishable) are left at the minimum
        norm instead of being refined from noise. The number kept is
        ``Refinement.rank``.

    Returns
    -------
    result : Refinement
        ``chi2`` is the training value; ``predict`` works as usual.

    """

    from rmc_discord.pairs.constraints import parameterize

    if parameterization is None:
        parameterization = parameterize(neq.n_design, fixed)
    M, has_scale, offset, k = _transform(neq, parameterization) if not projected else _identity(neq, parameterization)
    G = M.T @ neq.G @ M
    g = M.T @ neq.g
    if ridge > 0 and k:
        if relative:
            ridge = ridge * float(np.mean(np.diag(G)[offset : offset + k]))
        G[offset : offset + k, offset : offset + k] += ridge * np.eye(k)

    held = scale is not None and has_scale
    if scale is not None and not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"a fixed scale must be positive, got {scale}")
    if held:  # p = (s, rest) with s fixed: G_rr rest = g_r - G_r0 s
        g = g[1:] - G[1:, 0] * scale
        G = G[1:, 1:]
    if normalized:  # Jacobi scaling: G = D Gn D, unit diagonal
        dg = np.sqrt(np.clip(np.diag(G), 0, None))
        dg[dg == 0] = 1.0
        G, g = G / np.outer(dg, dg), g / dg
    lam, V = np.linalg.eigh(G)
    lam_max = max(lam.max(), 0.0)
    keep = lam > (max(rcond, 1e-7) ** 2) * lam_max
    p = V[:, keep] @ ((V[:, keep].T @ g) / lam[keep])
    cov = (V[:, keep] / lam[keep]) @ V[:, keep].T
    if normalized:
        p, cov = p / dg, cov / np.outer(dg, dg)
    if held:
        p = np.concatenate([[scale], p])
        cov = np.pad(cov, ((1, 0), (1, 0)))

    q = M @ p
    chi2 = neq.chi2(q)  # data misfit only (ridge rows are not data)

    c0, N = parameterization.c0, parameterization.N
    s = p[0] if has_scale else 1.0
    u = p[offset : offset + k]
    c = c0 + N @ u / s
    J = N / s
    if has_scale:
        J = np.hstack([(-N @ u / s**2)[:, None], J])
        block = cov[: offset + k, : offset + k]
    else:
        block = cov[offset : offset + k, offset : offset + k]
    esd = np.sqrt(np.maximum(np.einsum("na,ab,nb->n", J, block, J), 0))
    cov_c = J @ block @ J.T if len(J) <= 8000 else None
    free = np.any(np.abs(N) > 1e-10, axis=1)
    beta = p[offset + k :]
    beta_esd = np.sqrt(np.maximum(np.diag(cov)[offset + k :], 0))
    sv = np.sqrt(np.clip(lam[::-1], 0, None))
    return Refinement(c, esd, free, float(s), float(np.sqrt(max(cov[0, 0], 0))) if has_scale else 0.0,
                      beta, beta_esd, chi2, neq.n_obs, M.shape[1], int(keep.sum()), sv, cov_c,
                      params=p if projected else None)


def column_coefficients(result):
    """Coefficients of the ``[A | B]`` columns: ``(s c, beta)`` concatenated."""

    return np.concatenate([result.scale * result.c, result.background])


def held_out_chi2(result, test):
    """Reduced chi^2 of a refinement on held-out normal equations (of the same columns as the training ones)."""

    q = column_coefficients(result) if result.params is None else result.params
    return test.chi2(q) / max(1, test.n_obs)
