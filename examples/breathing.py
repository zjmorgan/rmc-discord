r"""Breathing of rigid units coupled to occupancy: a scalar size-effect channel.

A rigid unit (a centre atom C with arms at offsets :math:`\mathbf{p}_a`, e.g. P
with its three S) breathes with one amplitude :math:`\varepsilon_U` per unit:
its arm atoms move radially, :math:`\mathbf{u}_a = \varepsilon_U
\hat{\mathbf{p}}_a`. Coupled to the occupancy fluctuations :math:`\delta n_i`
of an active site, the coefficients are

.. math::

    \beta = \langle \delta n_i\, \varepsilon_U \rangle \quad (\mathrm{\AA}),

one per symmetry orbit of (active site, unit centre) pairs: a scalar is
invariant under the operators that map the pair. To first order in
:math:`\mathbf{u}`, each pair adds the cross term

.. math::

    I_\beta(\mathbf{Q}) = -\sum_{a} 2\, b_i b_a\, f_i f_a\, e^{-W_i - W_a}\,
    (\mathbf{Q}\cdot\hat{\mathbf{p}}_a)\,
    \sin 2\pi\,\mathbf{h}\cdot(\mathbf{d} + \mathbf{p}_a)\;\beta,

with :math:`\mathbf{d}` the vector from the active site to the unit centre.
:math:`\beta > 0`: the unit expands when the site is occupied.
"""

import numpy as np

from rmc_discord.pairs.constraints import parameterize
from rmc_discord.pairs.symmetry import pair_orbits
from rmc_discord.pairs.workflow import Block


def units_of(structure, sites, centre, arms, bond):
    """Arms (index, fractional offset) of every centre position within ``bond`` A."""

    out = {}
    for c in np.flatnonzero(sites.label == centre):
        idx = np.flatnonzero(np.isin(sites.label, arms))
        dx = sites.x[idx] - sites.x[c]
        best = []
        for shift in np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T:
            d = dx + shift
            r = structure.distance(d)
            best += [(k, dd) for k, dd, rr in zip(idx, d, r) if rr < bond]
        out[c] = best
    return out


def breathing_terms(structure, sites, active, centre, arms, r_max, bond=2.3):
    """Terms (site i, arm a, vector D = d + p_a, weight, unit radial direction, orbit) of the cross channel."""

    sub = np.flatnonzero(np.isin(sites.label, [active, centre]))
    orbits = pair_orbits(structure, sites.select([active, centre]), r_max)
    gi, gj = sub[orbits.i], sub[orbits.j]
    keep = (sites.label[gi] == active) & (sites.label[gj] == centre)
    orbit = np.unique(orbits.orbit[keep], return_inverse=True)[1].ravel()
    units = units_of(structure, sites, centre, arms, bond)
    I, A, D, P, K = [], [], [], [], []
    for i, j, d, k in zip(gi[keep], gj[keep], orbits.d[keep], orbit):
        for a, p in units[j]:
            I.append(i), A.append(a), D.append(d + p), P.append(p), K.append(k)
    P = np.array(P) @ structure.A.T
    phat = P / np.linalg.norm(P, axis=1, keepdims=True)
    dist = np.array([structure.distance(d) for d in orbits.d[keep]])
    order = np.array([dist[orbit == k].mean() for k in range(orbit.max() + 1)])
    for k, n in zip(*np.unique(np.array([len(units[j]) for j in gj[keep]]), return_counts=True)):
        assert k == len(arms), f"a unit with {k} arms"
    return dict(i=np.array(I), a=np.array(A), D=np.array(D), phat=phat, orbit=np.array(K), n=orbit.max() + 1,
                distance=order)


def design(h, terms, sites, structure, widths=None, projection=None, sine=True, tile=512):
    """Columns (m, n_orbits) of the cross channel at Miller indices ``h``."""

    h = np.asarray(h, float).reshape(-1, 3)
    Q = structure.Q(h)
    form = sites.form(np.linalg.norm(Q, axis=1))  # (m, n_sites)
    U = sites.U
    dw = np.exp(-0.5 * np.einsum("ma,sab,mb->ms", Q, U, Q))
    f = form * dw * sites.b
    out = np.zeros((len(h), terms["n"]))
    i, a, D, phat, k = terms["i"], terms["a"], terms["D"], terms["phat"], terms["orbit"]
    if widths is not None:
        Dw = D @ (np.eye(3) if projection is None else np.asarray(projection))  # h . D = w . (W^T D)
        box = np.prod(np.sinc(np.asarray(widths)[None] * Dw), axis=1)
    else:
        box = np.ones(len(D))
    from scipy.sparse import csr_matrix

    onehot = csr_matrix((np.ones(len(k)), (np.arange(len(k)), k)), shape=(len(k), terms["n"]))
    for s in range(0, len(D), tile):
        t = slice(s, s + tile)
        phase = 2 * np.pi * h @ D[t].T
        if sine:
            val = -2 * f[:, i[t]] * f[:, a[t]] * (Q @ phat[t].T) * np.sin(phase)
        else:
            val = f[:, i[t]] * f[:, a[t]] * np.cos(phase)
        val *= box[t]
        out += (onehot[t].T @ val.T).T
    return out


def block(model, active, centre, arms, r_max, bond=2.3):
    """A free :class:`Block` of the breathing coefficients, appended to ``model.blocks`` by the caller."""

    terms = breathing_terms(model.structure, model.sites, active, centre, arms, r_max, bond)
    fn = lambda h, w, p, o: design(h, terms, model.sites, model.structure, w, p)
    b = Block("breathing", terms["n"], parameterize(terms["n"]), fn, None, None, "orbit", report=False)
    return b, terms
