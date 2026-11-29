r"""
Rigid units factored out of the pair sums.

The members of a co-occupied unit share one occupation variable (and,
with the size effect or displacements, one translation), so every atom
pair between two units carries the same correlation. Their sum over the
pair vectors :math:`\mathbf{D} + \mathbf{r}_b - \mathbf{r}_a` between
unit centres separated by :math:`\mathbf{D}` factors through the unit
structure factors

.. math::

    F_U(\mathbf{h}) = \sum_{a \in U} b_a\, e^{-W_a(\mathbf{h})}\,
    e^{2\pi i\, \mathbf{h} \cdot \mathbf{r}_a},

with :math:`\mathbf{r}_a` relative to the unit centre:

.. math::

    \sum_{a \in A,\, b \in B} b_a b_b\, e^{-W_a - W_b}
    \cos 2\pi\,\mathbf{h}\cdot(\mathbf{D} + \mathbf{r}_b - \mathbf{r}_a)
    = \mathrm{Re}\left[F_A^* F_B\, e^{2\pi i\, \mathbf{h}\cdot\mathbf{D}}\right]

(and the imaginary part for the sine terms of the size effect). One
complex exponential per pair of centres then replaces
:math:`|A|\,|B|` cosines. The centre is the member nearest the unit's
centroid (the carbon of a carbonate). The bin factor is taken at the
centre vector to first order in the member offsets,
:math:`\beta(\mathbf{D}) + \nabla\beta(\mathbf{D}) \cdot
(\mathbf{r}_b - \mathbf{r}_a)`, through the first moments
:math:`\mathbf{G}_U = \sum_a b_a e^{-W_a} \mathbf{r}_a e^{2\pi i\,
\mathbf{h}\cdot\mathbf{r}_a}`; the remainder is of second order,
about :math:`(\pi\, \Delta h\, r / a)^2` relative for a unit of
radius :math:`r`.

The factored columns are those of the tied coefficients only: they give
``A @ c`` for coefficients ``c`` satisfying the unit constraints (all
atom pairs of a unit pair equal), not the individual orbit columns.
Unit pairs cut by the pair range (some atom pairs outside it) and atoms
outside units are summed pair by pair as before.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class UnitPairs:
    """
    Pairs of an orbit set split into factored unit pairs and explicit pairs.

    Attributes
    ----------
    explicit : ndarray of int
        Pairs summed atom by atom.
    centre : ndarray of int
        Representative pair (centre to centre) of each factored unit pair;
        its vector is the centre separation and its columns and
        coefficient values are those of the unit pair.
    ui, uj : ndarray of int
        Units of the two ends of each factored pair.
    sites : ndarray of int, (n_units, m)
        Member positions of each unit (``-1`` padding).
    r : ndarray, (n_units, m, 3)
        Member positions relative to the unit centre (fractional).
    n_atom_pairs : int
        Atom pairs replaced by the factored unit pairs.
    """

    explicit: np.ndarray
    centre: np.ndarray
    ui: np.ndarray
    uj: np.ndarray
    sites: np.ndarray
    r: np.ndarray
    n_atom_pairs: int

    def structure_factors(self, hw, b, f, W=None, moments=False):
        """
        Unit structure factors at ``hw = h @ W`` with site factors ``f (t, n_sites)``.

        Returns ``F (t, n_units)`` (complex) and, with ``moments``, the
        first moments ``G (t, n_units, 3)`` of the member offsets rotated
        like the pair vectors (``W r``), for the bin-factor gradient.
        """

        W = np.eye(3) if W is None else np.asarray(W, float)
        on = self.sites >= 0
        s = np.where(on, self.sites, 0)
        amplitude = np.where(on, b[s], 0.0)  # (n_units, m)
        term = np.exp(2j * np.pi * (hw @ self.r.reshape(-1, 3).T)).reshape(len(hw), *s.shape)
        term *= amplitude * f[:, s]
        F = term.sum(axis=2)
        if not moments:
            return F, np.zeros((len(hw), len(s), 0), complex)
        G = np.einsum("tum,umc->tuc", term, self.r @ W.T)
        return F, G


def unit_pairs(orbits, sites, clusters, structure=None, decimals=6):
    """
    Factor the co-occupied units of ``clusters`` out of the pairs of ``orbits``.

    Returns
    -------
    units : UnitPairs or None
        ``None`` when no unit pair can be factored.
    """

    n = len(sites)
    unit = np.arange(n)
    members = [[k] for k in range(n)]
    rel = np.zeros((n, 3))
    x = np.asarray(sites.x, float)
    A = None if structure is None else np.asarray(structure.A, float)
    for cluster in clusters:
        if cluster.kind != "co-occupied" or len(cluster) < 2:
            continue
        m = np.asarray(cluster.members)
        pos = x[m] + np.asarray(cluster.offsets, float)
        cart = pos if A is None else pos @ A.T
        centre = int(np.argmin(np.linalg.norm(cart - cart.mean(0), axis=1)))
        u = int(m[centre])
        for k, p in zip(m, pos):
            unit[k] = u
            rel[k] = p - pos[centre]
        members[u] = [int(k) for k in m[np.argsort(m != u, kind="stable")]]  # centre first
        for k in m:
            if k != u:
                members[k] = []
    used = np.array(sorted({int(u) for u in unit}))
    if len(used) == n:
        return None
    index = np.full(n, -1)
    index[used] = np.arange(len(used))
    size = np.array([len(members[u]) for u in used])

    i, j = np.asarray(orbits.i), np.asarray(orbits.j)
    D = np.asarray(orbits.d, float) - rel[j] + rel[i]
    ui, uj = index[unit[i]], index[unit[j]]
    key = np.column_stack([ui, uj, np.round(D, decimals) + 0.0])
    _, group, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    centre_pair = (i == unit[i]) & (j == unit[j])
    has_centre = np.zeros(len(count), bool)
    has_centre[group[centre_pair]] = True
    expected = np.zeros(len(count), int)
    expected[group] = size[ui] * size[uj]
    complete = (count == expected) & has_centre & (expected > 1)
    factored = complete[group]
    rep = np.flatnonzero(factored & centre_pair)
    if not len(rep):
        return None
    explicit = np.flatnonzero(~factored)

    m = size.max()
    usites = np.full((len(used), m), -1)
    ur = np.zeros((len(used), m, 3))
    for k, u in enumerate(used):
        usites[k, : size[k]] = members[u]
        ur[k, : size[k]] = rel[members[u]]
    return UnitPairs(explicit, rep, ui[rep], uj[rep], usites, ur, int(factored.sum()))
