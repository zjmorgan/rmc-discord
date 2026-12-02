r"""
Fused, threaded evaluation of design rows.

Every channel's design matrix has the form

.. math::

    A_{rk} = \\sum_p \\sum_{s:\\,k_{ps}=k} t(2\\pi\\,\\mathbf{h}_r\\cdot\\mathbf{d}_p)\\,
    w_p\\, f_{r i_p} f_{r j_p}\\, \\boldsymbol{\\phi}_r\\cdot\\mathbf{c}_{ps},

with :math:`t` a cosine (or minus sine), pair weights :math:`w_p`
(scattering lengths and bin factor), per-row site factors :math:`f`
(Debye-Waller and magnetic amplitude), per-row features
:math:`\\boldsymbol{\\phi}_r` (1, :math:`\\mathbf{Q}`, the quadratic
components of :math:`\\mathbf{Q}`, ...) and per-pair coefficient values
:math:`\\mathbf{c}_{ps}` scattered into columns :math:`k_{ps}`. Evaluating
it in one pass over rows avoids the (rows x pairs) temporaries of the
NumPy reference, which dominate its cost.

The phases are built from tables rather than one sine and cosine per
pair: every pair vector is a lattice translation plus a site offset,
:math:`\mathbf{d}_p = \mathbf{R}_p + \boldsymbol{\delta}_{c_p}`, with
few distinct offsets (one per site pair), so

.. math::

    e^{2\pi i\,\mathbf{h}\cdot\mathbf{d}_p} = E_{c_p}
    \prod_a P_a[R_{pa}],\qquad E_c = e^{2\pi i\,\mathbf{h}\cdot
    \boldsymbol{\delta}_c},\quad P_a[n] = e^{2\pi i\, h_a n},

three complex products per pair after a few sines and cosines per row
(``phase_tables``).

"""

import numpy as np
from numba import njit, prange

TWO_PI = 2.0 * np.pi


@njit(cache=True)
def _row_tables(h0, h1, h2, offsets, rmin, rlen, Er, Ei, Pr, Pi):
    """Offset phases ``E`` and lattice phases ``P[a, n - rmin[a]]`` of one row (angles ``2 pi h``)."""
    for c in range(offsets.shape[0]):
        x = h0 * offsets[c, 0] + h1 * offsets[c, 1] + h2 * offsets[c, 2]
        Er[c] = np.cos(x)
        Ei[c] = np.sin(x)
    hs = (h0, h1, h2)
    for a in range(3):
        for n in range(rlen[a]):
            x = hs[a] * (n + rmin[a])
            Pr[a, n] = np.cos(x)
            Pi[a, n] = np.sin(x)


BLOCK = 8  # rows sharing one pass over the pair data (reused from cache instead of streamed per row)


@njit(cache=True)
def _block_tables(hw, r0, r1, offsets, rmin, rlen, Er, Ei, Pr, Pi):
    for q in range(r1 - r0):
        _row_tables(TWO_PI * hw[r0 + q, 0], TWO_PI * hw[r0 + q, 1], TWO_PI * hw[r0 + q, 2], offsets, rmin, rlen,
                    Er[q], Ei[q], Pr[q], Pi[q])


@njit(parallel=True, cache=True)
def accumulate_rows_lattice(hw, cls, R, offsets, rmin, rlen, w, si, sj, selfp, f, fself, index, coef, phi,
                            slot_sine, slot_phi, slot_m, out):
    """
    :func:`accumulate_rows` with phases from tables, for several channels at once.

    Pair vectors are ``R[p] + rmin + offsets[cls[p]]`` (``R`` integer,
    shifted to start at zero; ``rlen`` table lengths per axis). The slots
    ``s`` of ``index``/``coef`` may belong to different channels (columns
    already offset; ``-1`` where a pair has no slot): slot ``s`` takes
    ``-sin`` if ``slot_sine[s]`` else ``cos``, and the features
    ``phi[:, slot_phi[s] : slot_phi[s] + slot_m[s]]``. One phase per pair
    and row then serves every channel. Rows are processed in blocks of
    ``BLOCK`` per pass over the pairs.
    """

    t = hw.shape[0]
    n = cls.shape[0]
    S = index.shape[1]
    L = rlen.max()
    nc = offsets.shape[0]
    for blk in prange((t + BLOCK - 1) // BLOCK):
        r0 = blk * BLOCK
        r1 = min(t, r0 + BLOCK)
        Er = np.empty((BLOCK, nc))
        Ei = np.empty((BLOCK, nc))
        Pr = np.empty((BLOCK, 3, L))
        Pi = np.empty((BLOCK, 3, L))
        _block_tables(hw, r0, r1, offsets, rmin, rlen, Er, Ei, Pr, Pi)
        for p in range(n):
            c, n0, n1, n2 = cls[p], R[p, 0], R[p, 1], R[p, 2]
            a, b, wp, own = si[p], sj[p], w[p], selfp[p]
            for q in range(r1 - r0):
                r = r0 + q
                re, im = Er[q, c], Ei[q, c]
                pr, pi = Pr[q, 0, n0], Pi[q, 0, n0]
                re, im = re * pr - im * pi, re * pi + im * pr
                pr, pi = Pr[q, 1, n1], Pi[q, 1, n1]
                re, im = re * pr - im * pi, re * pi + im * pr
                pr, pi = Pr[q, 2, n2], Pi[q, 2, n2]
                re, im = re * pr - im * pi, re * pi + im * pr
                base = wp * fself[r, a] if own else wp * f[r, a] * f[r, b]
                vc, vs = base * re, -base * im
                for s in range(S):
                    k = index[p, s]
                    if k < 0:
                        continue
                    acc = 0.0
                    e0 = slot_phi[s]
                    for e in range(slot_m[s]):
                        acc += phi[r, e0 + e] * coef[p, s, e]
                    out[r, k] += (vs if slot_sine[s] else vc) * acc


@njit(parallel=True, cache=True)
def accumulate_rows(hw, d, w, si, sj, selfp, f, fself, sine, index, coef, phi, out):
    """
    Add design rows into ``out``.

    Parameters
    ----------
    hw : (t, 3) Miller indices (after the operator).
    d : (n, 3) pair vectors.
    w : (n,) pair weights.
    si, sj : (n,) site indices into the columns of ``f``.
    selfp : (n,) bool, pairs taking ``fself[:, si]`` instead of
        ``f[:, si] * f[:, sj]``.
    f, fself : (t, n_sites) per-row site factors.
    sine : bool, use ``-sin`` instead of ``cos``.
    index : (n, s) int, columns (``-1`` padding at the end).
    coef : (n, s, m) per-pair coefficient values.
    phi : (t, m) per-row features.
    out : (t, n_columns), accumulated in place.

    """

    t = hw.shape[0]
    n = d.shape[0]
    S = index.shape[1]
    m = phi.shape[1]
    for r in prange(t):
        h0 = TWO_PI * hw[r, 0]
        h1 = TWO_PI * hw[r, 1]
        h2 = TWO_PI * hw[r, 2]
        for p in range(n):
            x = h0 * d[p, 0] + h1 * d[p, 1] + h2 * d[p, 2]
            v = -np.sin(x) if sine else np.cos(x)
            if selfp[p]:
                v *= w[p] * fself[r, si[p]]
            else:
                v *= w[p] * f[r, si[p]] * f[r, sj[p]]
            for s in range(S):
                k = index[p, s]
                if k < 0:
                    break
                acc = 0.0
                for c in range(m):
                    acc += phi[r, c] * coef[p, s, c]
                out[r, k] += v * acc


@njit(parallel=True, cache=True)
def accumulate_unit_rows(hw, d, w, gw, ui, uj, Fr, Fi, Gr, Gi, sine, index, coef, phi, out):
    r"""
    Add design rows of factored unit pairs into ``out``
    (:mod:`rmc_discord.pairs.units`).

    As :func:`accumulate_rows` with the product of site factors replaced
    by the unit structure factors and the trigonometric term by the real
    (or minus the imaginary, ``sine``) part of

    .. math::

        \left[\beta\, F_A^* F_B + \nabla\beta \cdot
        (F_A^* \mathbf{G}_B - \mathbf{G}_A^* F_B)\right]
        e^{2\pi i \mathbf{h}\cdot\mathbf{D}},

    the bin factor to first order in the member offsets
    (``G = sum b f r e^{i phi}``). ``d`` are the centre separations ``D``,
    ``w`` and ``gw (n, 3)`` the bin factors and their gradients, ``Fr, Fi
    (t, n_units)`` and ``Gr, Gi (t, n_units, 3)`` real and imaginary
    parts (scattering lengths included; ``Gr.shape[2] == 0`` without a
    gradient term).
    """

    t = hw.shape[0]
    n = d.shape[0]
    S = index.shape[1]
    m = phi.shape[1]
    grad = Gr.shape[2] > 0
    for r in prange(t):
        h0 = TWO_PI * hw[r, 0]
        h1 = TWO_PI * hw[r, 1]
        h2 = TWO_PI * hw[r, 2]
        for p in range(n):
            x = h0 * d[p, 0] + h1 * d[p, 1] + h2 * d[p, 2]
            a, b = ui[p], uj[p]
            # M = beta conj(F_a) F_b + grad beta . (conj(F_a) G_b - conj(G_a) F_b) = Mr + i Mi
            Mr = w[p] * (Fr[r, a] * Fr[r, b] + Fi[r, a] * Fi[r, b])
            Mi = w[p] * (Fr[r, a] * Fi[r, b] - Fi[r, a] * Fr[r, b])
            if grad:
                for c in range(3):
                    g = gw[p, c]
                    if g == 0.0:
                        continue
                    Mr += g * (Fr[r, a] * Gr[r, b, c] + Fi[r, a] * Gi[r, b, c]
                               - Gr[r, a, c] * Fr[r, b] - Gi[r, a, c] * Fi[r, b])
                    Mi += g * (Fr[r, a] * Gi[r, b, c] - Fi[r, a] * Gr[r, b, c]
                               - Gr[r, a, c] * Fi[r, b] + Gi[r, a, c] * Fr[r, b])
            co, si = np.cos(x), np.sin(x)
            v = -(Mr * si + Mi * co) if sine else Mr * co - Mi * si
            for k in range(S):
                col = index[p, k]
                if col < 0:
                    break
                acc = 0.0
                for q in range(m):
                    acc += phi[r, q] * coef[p, k, q]
                out[r, col] += v * acc


@njit(parallel=True, cache=True)
def accumulate_unit_rows_lattice(hw, cls, R, offsets, rmin, rlen, w, gw, ui, uj, Fr, Fi, Gr, Gi, index, coef, phi,
                                 slot_sine, slot_phi, slot_m, out):
    """:func:`accumulate_unit_rows` with phases from tables, several channels at once (see
    :func:`accumulate_rows_lattice`)."""

    t = hw.shape[0]
    n = cls.shape[0]
    S = index.shape[1]
    grad = Gr.shape[2] > 0
    L = rlen.max()
    nc = offsets.shape[0]
    for blk in prange((t + BLOCK - 1) // BLOCK):
        r0 = blk * BLOCK
        r1 = min(t, r0 + BLOCK)
        Er = np.empty((BLOCK, nc))
        Ei = np.empty((BLOCK, nc))
        Pr = np.empty((BLOCK, 3, L))
        Pi = np.empty((BLOCK, 3, L))
        _block_tables(hw, r0, r1, offsets, rmin, rlen, Er, Ei, Pr, Pi)
        for p in range(n):
            c, n0, n1, n2 = cls[p], R[p, 0], R[p, 1], R[p, 2]
            a, b, wp = ui[p], uj[p], w[p]
            for q in range(r1 - r0):
                r = r0 + q
                Mr = wp * (Fr[r, a] * Fr[r, b] + Fi[r, a] * Fi[r, b])
                Mi = wp * (Fr[r, a] * Fi[r, b] - Fi[r, a] * Fr[r, b])
                if grad:
                    for e in range(3):
                        g = gw[p, e]
                        if g == 0.0:
                            continue
                        Mr += g * (Fr[r, a] * Gr[r, b, e] + Fi[r, a] * Gi[r, b, e]
                                   - Gr[r, a, e] * Fr[r, b] - Gi[r, a, e] * Fi[r, b])
                        Mi += g * (Fr[r, a] * Gi[r, b, e] - Fi[r, a] * Gr[r, b, e]
                                   - Gr[r, a, e] * Fi[r, b] + Gi[r, a, e] * Fr[r, b])
                co, sn = Er[q, c], Ei[q, c]
                pr, pi = Pr[q, 0, n0], Pi[q, 0, n0]
                co, sn = co * pr - sn * pi, co * pi + sn * pr
                pr, pi = Pr[q, 1, n1], Pi[q, 1, n1]
                co, sn = co * pr - sn * pi, co * pi + sn * pr
                pr, pi = Pr[q, 2, n2], Pi[q, 2, n2]
                co, sn = co * pr - sn * pi, co * pi + sn * pr
                vc = Mr * co - Mi * sn
                vs = -(Mr * sn + Mi * co)
                for k in range(S):
                    col = index[p, k]
                    if col < 0:
                        continue
                    acc = 0.0
                    e0 = slot_phi[k]
                    for e in range(slot_m[k]):
                        acc += phi[r, e0 + e] * coef[p, k, e]
                    out[r, col] += (vs if slot_sine[k] else vc) * acc
