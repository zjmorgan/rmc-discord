r"""
Data symmetry and twin domains.

Operators are rotations :math:`R` acting on fractional coordinates,
:math:`\mathbf{x}' = R\mathbf{x}` (``"x, y, z"`` notation). On Miller
indices the same operation is :math:`\mathbf{h}' = R^{-\mathsf{T}}
\mathbf{h}` (``"h, k, l"`` notation, as Mantid's ``transformHKL``), and
the intensity of a domain rotated by :math:`R` is :math:`I_0(\mathbf{h}
R)` with row vectors (``h @ R``, as everywhere in :mod:`~rmc_discord.pairs`).

A twinned crystal of domains :math:`R_t` with volume fractions
:math:`f_t` (the first domain :math:`R_0 = 1`) scatters

.. math::

    I(\mathbf{h}) = \sum_t f_t\, I_0(\mathbf{h} R_t),

so the design rows of the model are averaged over the domains with
these weights (:class:`DomainOperators`). Equal fractions over cosets of
the Laue group are the over-symmetrized data of ``extra`` operators.

Bins may only be merged by operators :math:`g` that are symmetries of
:math:`I`. Since :math:`I_0` is invariant under the Laue group
:math:`G` of the structure, :math:`I_0(\mathbf{h} X)` depends only on
the coset :math:`X G`, and :math:`I(\mathbf{h} g) = I(\mathbf{h})` for
any :math:`I_0` when left multiplication by :math:`g` permutes the
domain cosets preserving their total fractions
(:func:`is_symmetry_of_twins`): always for :math:`g \in G` when the twin
laws normalize :math:`G` (merohedral twins), and for operators that
exchange domains only when those domains have equal fractions.
"""

import re
from fractions import Fraction

import numpy as np

from rmc_discord.pairs.selection import laue_operators


def rotation(op, convention="xyz"):
    """
    Rotation :math:`R` on fractional coordinates of an operator.

    Parameters
    ----------
    op : str or array_like
        ``"-y, x-y, z"`` (``convention="xyz"``), ``"-h-k, h, l"``
        (``convention="hkl"``: the action on Miller indices) or a matrix
        (in the given convention).
    convention : {"xyz", "hkl"}
    """

    if isinstance(op, str):
        from rmc_discord.pairs.structure import parse_symop

        text = op.lower()
        if convention == "hkl":
            if any(c in text for c in "xyz"):
                raise ValueError(f"{op!r}: write the reciprocal operator in h, k, l")
            text = text.translate(str.maketrans("hkl", "xyz"))
        elif any(c in text for c in "hkl"):
            raise ValueError(f"{op!r}: write the direct operator in x, y, z")
        M = parse_symop(text)[0]
    else:
        M = np.asarray(op, float)
    if M.shape != (3, 3) or abs(np.linalg.det(M)) < 1e-8:
        raise ValueError(f"{op!r} is not an invertible 3x3 operator")
    return np.linalg.inv(M).T if convention == "hkl" else M


AXIS_ANGLE = re.compile(r"^\s*(?:rot(?:ate|ation)?\s*)?([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*(?:deg|°)?\s*"
                        r"(?:@|about|around|,)?\s*\[([^\]]+)\]\s*$", re.IGNORECASE)


def is_axis_angle(text):
    """Whether ``text`` is an axis-angle rotation such as ``"60 [0,0,1]"`` (see :func:`axis_rotation`)."""
    return isinstance(text, str) and AXIS_ANGLE.match(text) is not None


def axis_rotation(angle, axis, structure):
    r"""
    Fractional rotation :math:`R` of a proper rotation about a lattice direction.

    The rotation by ``angle`` degrees (right-handed) about the direct
    lattice direction :math:`[u\,v\,w]` is taken in Cartesian space,
    :math:`R_c`, and expressed on fractional coordinates,
    :math:`R = A^{-1} R_c A`. It need not be a lattice symmetry: a
    pseudo-merohedral twin law (e.g. 60 degrees about c of a C-centred
    orthorhombic cell with :math:`b \approx \sqrt{3}\,a`) has irrational
    coefficients that depend on the metric, and the domains' reciprocal
    lattices then coincide only approximately.

    Parameters
    ----------
    angle : float
        Degrees.
    axis : array_like, (3,)
        Direct lattice direction :math:`[u\,v\,w]`.
    structure : Structure
        Supplies the cell (``A``: direct basis vectors as columns).
    """

    A = np.asarray(structure.A, float)
    n = A @ np.asarray(axis, float)
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("the rotation axis must not be zero")
    n = n / np.linalg.norm(n)
    t = np.radians(float(angle))
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    Rc = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    R = np.linalg.inv(A) @ Rc @ A
    return np.where(np.abs(R - np.rint(R)) < 1e-10, np.rint(R), R) + 0.0


def parse_operator(op, structure=None):
    """
    Rotation of a twin-law text: ``"x, y, z"`` form, ``"h, k, l"`` form or axis-angle ``"60 [0,0,1]"``.

    The axis-angle form (degrees about a direct lattice direction, also
    ``"rot 60 @ [0 0 1]"``) needs the ``structure`` for the cell metric
    (:func:`axis_rotation`).
    """

    m = AXIS_ANGLE.match(op) if isinstance(op, str) else None
    if m:
        if structure is None:
            raise ValueError("an axis-angle twin law needs the structure (cell metric)")
        axis = [float(v) for v in re.split(r"[\s,]+", m.group(2).strip()) if v]
        if len(axis) != 3:
            raise ValueError(f"{op!r}: the axis needs three components [u, v, w]")
        return axis_rotation(float(m.group(1)), axis, structure)
    notation = "hkl" if isinstance(op, str) and any(c in op.lower() for c in "hkl") else "xyz"
    return rotation(op.strip() if isinstance(op, str) else op, notation)


def hkl_matrix(R):
    """The action :math:`R^{-\\mathsf{T}}` on Miller indices (column vectors) of a rotation."""
    return np.linalg.inv(np.asarray(R, float)).T


def format_operator(M, letters="xyz"):
    """``"x-y, x, -z"`` (or ``"h-k, h, -l"`` with ``letters="hkl"``) of a matrix acting on columns."""

    rows = []
    for row in np.asarray(M, float):
        text = ""
        for c, letter in zip(row, letters):
            if abs(c) < 1e-8:
                continue
            q = Fraction(float(c)).limit_denominator(12)
            sign = "-" if q < 0 else "+"
            q = abs(q)
            body = letter if q == 1 else (f"{q}{letter}" if abs(float(q) - abs(c)) < 1e-6 else f"{abs(c):.4g}{letter}")
            text += sign + body
        rows.append(text.lstrip("+") or "0")
    return ", ".join(rows)


def _key(M):
    return (np.round(np.asarray(M, float), 6) + 0.0).tobytes()  # no negative zeros


def closure(matrices, limit=48):
    """
    Group generated by ``matrices`` (rotations, any convention closed under products).

    Raises ``ValueError`` when it exceeds ``limit`` elements (not a finite
    crystallographic group, e.g. a non-merohedral twin law).
    """

    group = {_key(np.eye(3)): np.eye(3)}
    for M in matrices:
        group.setdefault(_key(M), np.round(np.asarray(M, float), 10))
    while True:
        new = {}
        for a in group.values():
            for b in group.values():
                c = np.round(a @ b, 10)
                k = _key(c)
                if k not in group and k not in new:
                    new[k] = c
        if not new:
            return list(group.values())
        group.update(new)
        if len(group) > limit:
            raise ValueError("the operators do not generate a finite crystallographic group")


def _normalized(twins):
    """Domains ``[(R, f)]`` with positive fractions, normalized; the identity domain first."""

    out = [(np.asarray(R, float), float(f)) for R, f in twins if float(f) > 0]
    total = sum(f for _, f in out)
    if not out or total <= 0:
        return [(np.eye(3), 1.0)]
    return [(R, f / total) for R, f in out]


class DomainOperators(np.ndarray):
    """Domain rotations ``(n, 3, 3)`` (``h @ R``) with their fractions in ``weights``."""

    def __new__(cls, matrices, weights):
        obj = np.asarray(matrices, float).view(cls)
        w = np.asarray(weights, float)
        obj.weights = w / w.sum()
        return obj

    def __array_finalize__(self, obj):
        self.weights = getattr(obj, "weights", None)


def domain_operators(twins):
    """
    The operator average of a twinned model, or ``None`` for one domain.

    Parameters
    ----------
    twins : sequence of (R, fraction)
        Domain rotations (``x, y, z`` convention) and relative fractions.
    """

    twins = _normalized(twins)
    if len(twins) == 1 and np.allclose(twins[0][0], np.eye(3)):
        return None
    return DomainOperators([R for R, _ in twins], [f for _, f in twins])


def operator_weights(operators):
    """``(matrices, weights)`` of an operator average (uniform unless :class:`DomainOperators`)."""

    if operators is None or len(operators) == 0:
        return [np.eye(3)], np.ones(1)
    weights = getattr(operators, "weights", None)
    mats = [np.asarray(W, float) for W in operators]
    if weights is None or len(weights) != len(mats):
        weights = np.full(len(mats), 1.0 / len(mats))
    return mats, np.asarray(weights, float)


def is_symmetry_of_twins(g, twins, G, tol=1e-6):
    """Whether ``h -> h @ g`` leaves the twinned intensity unchanged for any structure of Laue group ``G``."""

    G = [np.asarray(w, float) for w in G]

    def coset(X):
        return frozenset(_key(X @ w) for w in G)

    F = {}
    for R, f in _normalized(twins):
        F[coset(R)] = F.get(coset(R), 0.0) + f
    g = np.asarray(g, float)
    return all(abs(F.get(coset(g @ R), 0.0) - F[coset(R)]) <= tol for R, f in _normalized(twins))


def symmetry_operators(structure, twins=()):
    """
    Candidate operators for merging the data, with the twins' group.

    Returns
    -------
    rows : list of dict
        ``R`` (rotation, ``x, y, z`` convention), ``xyz`` and ``hkl``
        strings, ``source`` ("structure" or "twins") and ``valid`` (a
        symmetry of the twinned intensity, :func:`is_symmetry_of_twins`).
        The Laue group of the structure comes first, in the order of its
        operators; then the operators generated with the twin laws (when
        they form a finite group).
    """

    G = [w.astype(float) for w in laue_operators(structure)]
    ordered, seen = [], set()
    rotations = [np.eye(3)] + [np.rint(W).astype(float) for W, _ in structure.operators]
    for M in rotations + [-M for M in rotations]:  # the identity, the CIF order, then the inversion images
        if _key(M) not in seen:
            seen.add(_key(M))
            ordered.append(M)
    ordered = [M for M in ordered if _key(M) in {_key(w) for w in G}]
    twins = list(twins) or [(np.eye(3), 1.0)]
    laws = [np.asarray(R, float) for R, _ in _normalized(twins)]
    extra = []
    if all(np.allclose(R, np.rint(R)) for R in laws):
        try:
            extra = [M for M in closure(ordered + laws) if _key(M) not in seen]
        except ValueError:
            extra = []
    rows = []
    for M, source in [(M, "structure") for M in ordered] + [(M, "twins") for M in extra]:
        rows.append(dict(R=M, xyz=format_operator(M, "xyz"), hkl=format_operator(hkl_matrix(M), "hkl"),
                         source=source, valid=bool(is_symmetry_of_twins(M, twins, G))))
    return rows
