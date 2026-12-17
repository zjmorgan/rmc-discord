r"""
Layer stacking correlations from diffuse rods.

Identical rigid layers, :math:`n_\ell` per cell along :math:`\mathbf{c}`,
sit at :math:`\mathbf{r}_n = (D_{n,a}, D_{n,b}, z_0 + n / n_\ell)` in
fractional coordinates, the lateral offset :math:`\mathbf{D}_n` taken
modulo the in-plane lattice (and in-plane centring) from a finite group
:math:`G` (e.g. :math:`\{(i/3, j/3)\}` for honeycomb layers). On a rod
:math:`(H, K)` the intensity per layer is

.. math::

    I(\mathbf{h}) = |F_L(\mathbf{h})|^2 \sum_{\Delta} \sum_{\mathbf{D} \in G}
    P_\Delta(\mathbf{D})\, e^{2\pi i\, [H D_a + K D_b + L\Delta / n_\ell]},

linear in the layer-pair probabilities :math:`P_\Delta(\mathbf{D})`
(two layers :math:`\Delta` apart offset by :math:`\mathbf{D}`), with
:math:`F_L` the structure factor of one layer of the average structure
(occupancies, Debye-Waller, X-ray form factors included). Rods with
:math:`\mathbf{h} \cdot \mathbf{D} \in \mathbb{Z}` for all
:math:`\mathbf{D} \in G` carry no stacking diffuse scattering.

Long-range order :math:`P^\infty_\Delta` gives Bragg peaks (masked); the
diffuse rods carry :math:`a_\Delta(\mathbf{D}) = P_\Delta(\mathbf{D}) -
P^\infty_\Delta(\mathbf{D})` with :math:`\sum_\mathbf{D} a_\Delta = 0`
(eliminating :math:`\mathbf{D} = 0`):

.. math::

    \frac{I}{|F_L|^2} = \sum_{\mathbf{D} \ne 0} a_0(\mathbf{D})
        [\cos 2\pi\phi_\mathbf{D} - 1]
      + 2 \sum_{\Delta \ge 1} \beta_\Delta \sum_{\mathbf{D} \ne 0}
        a_\Delta(\mathbf{D}) [\cos 2\pi(\phi_\mathbf{D} + L\Delta/n_\ell)
        - \cos 2\pi L\Delta/n_\ell],

:math:`\phi_\mathbf{D} = H D_a + K D_b`, :math:`\beta_\Delta =
\operatorname{sinc}(w\Delta/n_\ell)` the exact average over L bins of
width :math:`w`. With no long-range stacking order visible on the
diffuse rods (``long_range="uniform"``: :math:`P^\infty = 1/|G|`),
:math:`a_0(\mathbf{D}) = -1/|G|` and the :math:`\Delta = 0` term is
exactly :math:`|F_L|^2`, which fixes the absolute scale like the self
term of pair correlations. Otherwise (``long_range="free"``) the
:math:`a_0` are refined and the scale must be given (e.g. from the Bragg
peaks).

Symmetry: inversion :math:`(\Delta, \mathbf{D}) \to (-\Delta,
-\mathbf{D})` (the cosine pairing) and the rotations of the average
structure that keep the stacking axis and the layer, acting on the pair
vector :math:`(D_a, D_b, \Delta/n_\ell)`.
"""

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

# ----------------------------------------------------------------------------- layer


def _in_plane_centring(structure, tol=1e-6):
    """In-plane centring translations (identity rotation, no z component), the origin included."""
    out = [np.zeros(2)]
    for W, t in structure.operators:
        t = np.asarray(t, float) % 1
        if np.allclose(W, np.eye(3)) and min(t[2], 1 - t[2]) < tol and np.linalg.norm(t[:2] % 1) > tol:
            out.append(t[:2] % 1)
    return np.unique(np.round(np.array(out), 8) % 1, axis=0)


def _snap(x, denominator=48, tol=1e-6):
    """Values within ``tol`` of a fraction with denominator up to ``denominator`` snapped onto it."""
    x = np.asarray(x, float)
    q = np.array([float(Fraction(v).limit_denominator(denominator)) for v in x.ravel()]).reshape(x.shape)
    return np.where(np.abs(q - x) < tol, q, x)


def _canonical(D, centring):
    """A unique representative of in-plane offsets ``D`` (..., 2) modulo the lattice and centring."""
    D = np.asarray(D, float)
    cands = _snap((D[..., None, :] + centring) % 1) % 1
    order = np.lexsort((cands[..., 1], cands[..., 0]), axis=-1)
    return np.take_along_axis(cands, order[..., :1, None], axis=-2)[..., 0, :]


def offset_group(generators, centring=None, limit=64):
    """
    Finite group of in-plane offsets generated modulo the lattice (and centring).

    Parameters
    ----------
    generators : array_like, (n, 2)
        Fractional in-plane offsets, e.g. ``[(1/3, 0), (0, 1/3)]``.
    centring : ndarray, (m, 2), optional
        In-plane centring translations (origin included).

    Returns
    -------
    D : ndarray, (|G|, 2)
        The offsets, the origin first.
    """

    centring = np.zeros((1, 2)) if centring is None else np.asarray(centring, float)
    key = lambda v: tuple(np.round(_canonical(v, centring), 6))
    group = {key(np.zeros(2)): np.zeros(2)}
    frontier = [np.zeros(2)]
    gens = [np.asarray(g, float) for g in generators]
    while frontier:
        new = []
        for v in frontier:
            for g in gens:
                w = _canonical(v + g, centring)
                if key(w) not in group:
                    group[key(w)] = w
                    new.append(w)
        frontier = new
        if len(group) > limit:
            raise ValueError("the offsets do not generate a finite group modulo the lattice")
    D = np.array(list(group.values()))
    origin = np.all(np.isclose(D, 0), axis=1)
    return np.concatenate([D[origin], D[~origin]])


@dataclass
class Layer:
    """
    One rigid layer of the average structure and its allowed lateral offsets.

    Attributes
    ----------
    structure : Structure
    sites : Sites
        Atoms of the layer at ``z0`` (fractional coordinates of the cell).
    n_layers : int
        Layers per cell along c.
    z0 : float
        Fractional height of the layer.
    offsets : ndarray, (|G|, 2)
        The offset group, origin first.
    centring : ndarray, (m, 2)
        In-plane centring translations.
    """

    structure: object
    sites: object
    n_layers: int
    z0: float
    offsets: np.ndarray
    centring: np.ndarray

    def factor(self, h):
        """Layer structure factor :math:`F_L(\\mathbf{h})` (fm), Debye-Waller and X-ray form factors included."""
        h = np.asarray(h, float).reshape(-1, 3)
        Q = self.structure.Q(h)
        s = self.sites
        amp = s.b * s.occupancy
        U = np.asarray(s.U)
        dw = np.exp(-0.5 * np.einsum("mi,nij,mj->mn", Q, U, Q))
        form = s.form(np.linalg.norm(Q, axis=1))
        weight = amp * dw * (1.0 if form is None else form)
        return (weight * np.exp(2j * np.pi * h @ s.x.T)).sum(1)

    def phases(self, h):
        """:math:`\\phi_\\mathbf{D} = H D_a + K D_b` for each offset, (m, |G|)."""
        h = np.asarray(h, float).reshape(-1, 3)
        return h[:, :2] @ self.offsets.T

    def sharp(self, hk, tol=1e-6):
        """Rods ``(H, K)`` without stacking diffuse scattering (all phases integer)."""
        phi = np.asarray(hk, float).reshape(-1, 2) @ self.offsets.T
        return np.all(np.abs(phi - np.rint(phi)) < tol, axis=1)

    def allowed(self, hk, tol=1e-6):
        """Rods ``(H, K)`` allowed by the in-plane centring."""
        p = np.asarray(hk, float).reshape(-1, 2) @ self.centring.T
        return np.all(np.abs(p - np.rint(p)) < tol, axis=1)


def layer(structure, n_layers=1, z0=0.0, offsets=((1 / 3, 0), (0, 1 / 3)), radiation="neutron", sites=None):
    """
    The layer of ``structure`` at height ``z0`` and its offset group.

    Parameters
    ----------
    structure : Structure
        Average structure; its c axis is the stacking axis.
    n_layers : int
        Layers per cell along c (3 for a rhombohedral stack in hexagonal
        axes, 1 for a monoclinic C2/m cell).
    z0 : float
        Fractional height of the layer; atoms within half a layer
        spacing belong to it.
    offsets : array_like, (n, 2)
        Generators of the lateral offsets (fractional, in-plane).
    radiation : {"neutron", "xray"}
    sites : Sites, optional
        All positions of the cell (default ``structure.sites(radiation=...)``).
    """

    sites = structure.sites(radiation=radiation) if sites is None else sites
    dz = (sites.x[:, 2] - z0 + 0.5) % 1 - 0.5
    keep = np.abs(dz) < 0.5 / n_layers - 1e-9
    if not keep.any():
        raise ValueError(f"no atoms within half a layer spacing of z = {z0}")
    s = sites.select(list(dict.fromkeys(sites.label[keep])))
    dz_s = (s.x[:, 2] - z0 + 0.5) % 1 - 0.5
    inside = np.abs(dz_s) < 0.5 / n_layers - 1e-9
    x = s.x[inside].copy()
    x[:, 2] = z0 + dz_s[inside]
    from rmc_discord.pairs.structure import Sites

    s = Sites(s.label[inside], s.species[inside], s.occupancy[inside], x, s.U[inside], np.asarray(s.ion)[inside],
              s.radiation)
    centring = _in_plane_centring(structure)
    return Layer(structure, s, int(n_layers), float(z0), offset_group(offsets, centring), centring)


# ----------------------------------------------------------------------------- symmetry


def layer_operators(lay, tol=1e-6, n_test=40, seed=0):
    """
    Rotations of the average structure that keep the stacking axis, the layer and the offset group.

    Returns rotations ``W`` on fractional coordinates (``d' = W d``) with
    ``W`` mapping c to +-c and the plane to itself, ``|F_L(h W)| =
    |F_L(h)|`` and ``W G = G`` (modulo lattice and centring).
    """

    rng = np.random.default_rng(seed)
    hk = rng.integers(-6, 7, (4 * n_test, 2))  # on rods only: the one-cell layer sum is periodic in integer H, K
    hk = hk[lay.allowed(hk)][:n_test]
    h = np.column_stack([hk, rng.uniform(-6, 6, len(hk))])
    F = np.abs(lay.factor(h))
    keys = {tuple(np.round(_canonical(D, lay.centring), 6)) for D in lay.offsets}
    out, seen = [], set()
    for W, _ in lay.structure.operators:
        for M in (np.asarray(W, float), -np.asarray(W, float)):
            M = (np.rint(M) if np.allclose(M, np.rint(M)) else M) + 0.0  # no negative zeros
            k = M.round(6).tobytes()
            if k in seen:
                continue
            seen.add(k)
            if not (np.allclose(M[2, :2], 0) and np.allclose(M[:2, 2], 0) and np.isclose(abs(M[2, 2]), 1)):
                continue
            if not np.allclose(np.abs(lay.factor(h @ M)), F, rtol=1e-8, atol=tol * F.max()):
                continue
            images = _canonical(lay.offsets @ M[:2, :2].T, lay.centring)
            if {tuple(np.round(v, 6)) for v in images} != keys:
                continue
            out.append(M)
    return out


@dataclass
class StackingOrbits:
    """Orbits of layer pairs ``(Delta, D)`` with ``Delta >= 0`` and ``D != 0``."""

    delta: np.ndarray  # (n,) layer separation of each orbit
    members: list  # list of (k, 2) int arrays: offset indices with their Delta sign handled (all Delta >= 0)
    n_offsets: int

    def __len__(self):
        return len(self.delta)

    @property
    def n_orbits(self):
        return len(self.delta)

    def label(self, k, offsets):
        D = offsets[self.members[k]]
        return f"Delta={self.delta[k]}: " + " ".join(f"({a:.3g},{b:.3g})" for a, b in D)


def stacking_orbits(lay, delta_max, operators=None):
    """
    Symmetry orbits of ``(Delta, D)``, ``0 <= Delta <= delta_max``, ``D != 0``.

    ``operators`` default to :func:`layer_operators`.
    """

    ops = layer_operators(lay) if operators is None else operators
    key_of = {tuple(np.round(_canonical(D, lay.centring), 6)): i for i, D in enumerate(lay.offsets)}

    def index(D):
        return key_of[tuple(np.round(_canonical(D, lay.centring), 6))]

    def canonical(d, i):
        # (Delta, D) and (-Delta, -D) are the same pair term; at Delta = 0 also D ~ -D
        if d < 0 or (d == 0 and index(-lay.offsets[i]) < i):
            return -d, index(-lay.offsets[i])
        return d, i

    deltas, members, seen = [], [], set()
    for d in range(delta_max + 1):
        for i in range(1, len(lay.offsets)):
            start = canonical(d, i)
            if start in seen:
                continue
            orbit = set()
            for M in ops:
                dz = int(round(M[2, 2])) * start[0]
                Dp = lay.offsets[start[1]] @ M[:2, :2].T
                orbit.add(canonical(dz, index(Dp)))
            orbit.add(start)
            seen |= orbit
            deltas.append(start[0])
            members.append(np.array(sorted(i for _, i in orbit)))
    return StackingOrbits(np.array(deltas, int), members, len(lay.offsets))


# ----------------------------------------------------------------------------- design


def stacking_design(h, lay, orbits, widths=None, long_range="uniform"):
    """
    Columns per orbit coefficient :math:`a_\\Delta(\\mathbf{D})` and the fixed :math:`\\Delta = 0` term.

    Parameters
    ----------
    h : ndarray, (m, 3)
        Rod positions (H, K, L), L in the cell's units.
    lay : Layer
    orbits : StackingOrbits
    widths : array_like, (m,) or float, optional
        L bin widths (exact bin averaging).
    long_range : {"uniform", "free"}
        Uniform :math:`P^\\infty`: the :math:`\\Delta = 0` orbits are fixed
        (returned as ``fixed``) and left out of the columns. ``"free"``:
        they are columns.

    Returns
    -------
    X : ndarray, (m, k)
    labels : list of int
        Orbit index of each column.
    fixed : ndarray, (m,) or None
        The fixed :math:`\\Delta = 0` intensity for uniform long-range order.
    """

    h = np.asarray(h, float).reshape(-1, 3)
    F2 = np.abs(lay.factor(h)) ** 2
    phi = lay.phases(h)
    L = h[:, 2]
    n = lay.n_layers
    w = np.zeros(len(h)) if widths is None else np.broadcast_to(np.asarray(widths, float), (len(h),))
    cols, labels = [], []
    for k, (d, idx) in enumerate(zip(orbits.delta, orbits.members)):
        if d == 0:
            if long_range == "uniform":
                continue
            c = (np.cos(2 * np.pi * phi[:, idx]) - 1).sum(1)
        else:
            x = L * d / n
            c = 2 * np.sinc(w * d / n) * (np.cos(2 * np.pi * (phi[:, idx] + x[:, None]))
                                          - np.cos(2 * np.pi * x)[:, None]).sum(1)
        cols.append(F2 * c)
        labels.append(k)
    X = np.array(cols).T if cols else np.zeros((len(h), 0))
    fixed = None
    if long_range == "uniform":
        fixed = F2 * (1 - np.cos(2 * np.pi * phi[:, 1:])).sum(1) / len(lay.offsets)
    elif long_range != "free":
        raise ValueError(f"long_range must be 'uniform' or 'free', got {long_range!r}")
    return X, labels, fixed


def rod_intensity(h, lay, P, widths=None):
    """
    Intensity per layer of a full correlation table (for simulations and checks).

    ``P`` : (n_delta, |G|) probabilities :math:`P_\\Delta(\\mathbf{D})` for
    :math:`\\Delta = 0, 1, \\ldots`, decaying to uniform (no long-range
    order on the diffuse rods; the uniform part is subtracted).
    """

    h = np.asarray(h, float).reshape(-1, 3)
    F2 = np.abs(lay.factor(h)) ** 2
    phi = lay.phases(h)
    n = lay.n_layers
    w = np.zeros(len(h)) if widths is None else np.broadcast_to(np.asarray(widths, float), (len(h),))
    a = np.asarray(P, float) - 1.0 / len(lay.offsets)
    S = (a[0] * np.cos(2 * np.pi * phi)).sum(1)
    for d in range(1, len(a)):
        S += 2 * np.sinc(w * d / n) * (a[d] * np.cos(2 * np.pi * (phi + h[:, 2:3] * d / n))).sum(1)
    return F2 * S


# ----------------------------------------------------------------------------- rods


@dataclass
class Rods:
    """Integrated rod profiles: rows (H, K, L) with intensity, error and L bin width."""

    h: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    widths: np.ndarray
    rod: np.ndarray  # rod index of each row
    hk: np.ndarray  # (n_rods, 2)
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def select(self, keep):
        keep = np.asarray(keep, bool)
        return Rods(self.h[keep], self.y[keep], self.sigma[keep], self.widths[keep], self.rod[keep], self.hk,
                    dict(self.info))


def extract_rods(volume, lay, radius=0.05, background=(0.08, 0.15), q_max=None, unique=True, min_fraction=0.8,
                 operators=None):
    """
    Rod profiles integrated over their in-plane cross-section.

    One axis of the volume must run along l (a column of ``W`` parallel
    to (0, 0, 1)) and the other two lie in the (h, k) plane. For each rod
    :math:`(H, K)` allowed by the centring and not sharp, each L plane is
    integrated over the voxels within ``radius`` (1/A, perpendicular to
    the rod) minus the mean of the annulus ``background`` (1/A).

    Parameters
    ----------
    volume : Volume
    lay : Layer
    radius : float
    background : (float, float)
    q_max : float, optional
        Largest |Q| (1/A) of the rows.
    unique : bool
        Keep one rod per symmetry orbit (symmetrized data repeat them).
    min_fraction : float
        Smallest fraction of measured core voxels in an L plane.
    """

    W = np.asarray(volume.W, float)
    l_axis = [a for a in range(3) if np.allclose(W[:2, a], 0) and not np.isclose(W[2, a], 0)]
    if len(l_axis) != 1:
        raise ValueError("one axis of the volume must run along l (a column of W parallel to (0, 0, 1))")
    l_axis = l_axis[0]
    plane = [a for a in range(3) if a != l_axis]
    if not np.allclose(W[2, plane], 0):
        raise ValueError("the other two axes of the volume must lie in the (h, k) plane")
    st = lay.structure
    u = volume.centers
    U0, U1 = np.meshgrid(u[plane[0]], u[plane[1]], indexing="ij")
    hk = np.stack([U0, U1], -1) @ W[:2, plane].T  # in-plane indices of each column
    L = u[l_axis] * W[2, l_axis]
    widths = np.full(len(L), abs(volume.widths[l_axis] * W[2, l_axis]))
    cstar = st.Q(np.array([0.0, 0.0, 1.0]))
    cstar = cstar / np.linalg.norm(cstar)

    def perp(dhk):
        v = st.Q(np.concatenate([dhk, np.zeros(dhk.shape[:-1] + (1,))], -1))
        return np.linalg.norm(v - (v @ cstar)[..., None] * cstar, axis=-1)

    H0 = np.rint(hk)
    dist = perp(hk - H0)
    candidates = np.unique(H0[dist < background[1]].reshape(-1, 2), axis=0).astype(int)
    candidates = candidates[lay.allowed(candidates) & ~lay.sharp(candidates)]
    if unique:
        ops = layer_operators(lay) if operators is None else operators
        reps = {}
        for H in candidates:
            images = [tuple(np.rint(np.r_[H, 0] @ M)[:2].astype(int)) for M in ops] + [tuple(H)]
            key = min(images)
            reps.setdefault(key, tuple(H))
        candidates = np.array(sorted(reps.values()), int)

    S = np.moveaxis(np.asarray(volume.signal, float), l_axis, -1)  # (plane0, plane1, l)
    V = np.moveaxis(np.asarray(volume.variance, float), l_axis, -1)
    rows_h, rows_y, rows_s, rows_w, rows_r, used = [], [], [], [], [], []
    for H in candidates:
        d = perp(hk - H)
        core, ring = d < radius, (d >= background[0]) & (d < background[1])
        if core.sum() == 0 or ring.sum() == 0:
            continue
        s_core, v_core = S[core], V[core]  # (n_core, n_l)
        s_ring, v_ring = S[ring], V[ring]
        ok_core = np.isfinite(s_core).sum(0)
        ok_ring = np.isfinite(s_ring).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = np.nanmean(s_ring, 0)
            bv = np.nansum(v_ring, 0) / ok_ring**2
            n_core = core.sum()
            y = (np.nansum(s_core, 0) / ok_core - b) * n_core
            var = (np.nansum(v_core, 0) / ok_core**2 + bv) * n_core**2
        good = (ok_core >= min_fraction * n_core) & (ok_ring >= 3) & np.isfinite(y) & (var > 0)
        hrow = np.column_stack([np.full(len(L), H[0]), np.full(len(L), H[1]), L])
        if q_max is not None:
            good &= np.linalg.norm(st.Q(hrow), axis=1) <= q_max
        if not good.any():
            continue
        r = len(used)
        used.append(H)
        rows_h.append(hrow[good])
        rows_y.append(y[good])
        rows_s.append(np.sqrt(var[good]))
        rows_w.append(widths[good])
        rows_r.append(np.full(good.sum(), r))
    if not used:
        raise ValueError("no diffuse rods found in the volume")
    return Rods(np.concatenate(rows_h), np.concatenate(rows_y), np.concatenate(rows_s), np.concatenate(rows_w),
                np.concatenate(rows_r), np.array(used), dict(radius=radius, background=background, q_max=q_max))


def bragg_l_mask(rods, lay, width):
    """Rows within ``width`` (in L) of positions where long-range stacking puts Bragg peaks.

    For a constant drift :math:`\\mathbf{t} \\in G` per layer the peaks sit at
    :math:`L/n_\\ell + \\mathbf{h}\\cdot\\mathbf{t} \\in \\mathbb{Z}`; all of them are masked.
    """

    n = lay.n_layers
    phi = lay.phases(rods.h)  # (m, |G|)
    x = rods.h[:, 2:3] / n + phi
    return np.any(np.abs(x - np.rint(x)) * n < width, axis=1)


def sum_rule_scale(rods, lay, background=0.0, min_periods=1, method="ratio"):
    r"""
    Scale from the sum rule of each rod, Bragg peaks included.

    Divided by :math:`|F_L|^2` and integrated over whole periods
    :math:`n_\ell` of L, every :math:`\Delta \ne 0` term vanishes and

    .. math::

        \frac{1}{n_\ell} \int \frac{I(L) - b}{|F_L(L)|^2}\, dL
        = s \sum_{\mathbf{D}} P_0(\mathbf{D}) e^{2\pi i \phi_\mathbf{D}} = s,

    whatever the long-range order, since :math:`P_0 = \delta_{\mathbf{D}0}`
    (``method="exact"``). Real rods pass through zeros of :math:`|F_L|^2`,
    where the division amplifies noise and background, so the default
    ``method="ratio"`` takes :math:`\int (I - b)\,dL / \int |F_L|^2\,dL`
    over the whole periods instead: exact for :math:`|F_L|^2` constant over
    a period, otherwise approximate (the :math:`\Delta \ne 0` terms then
    average out only over many periods). Use it before masking the Bragg
    peaks; extinction of strong peaks and missing bins bias it low.

    Returns
    -------
    scale : float
        Median over rods.
    per_rod : ndarray
        One estimate per rod with at least ``min_periods`` complete periods
        (NaN otherwise).
    """

    n = lay.n_layers
    F2 = np.abs(lay.factor(rods.h)) ** 2
    out = np.full(len(rods.hk), np.nan)
    for r in range(len(rods.hk)):
        sel = np.where(rods.rod == r)[0]
        if len(sel) < 2:
            continue
        sel = sel[np.argsort(rods.h[sel, 2])]
        L, w = rods.h[sel, 2], rods.widths[sel]
        periods = int(np.floor((L[-1] - L[0] + w[0]) / n))
        if periods < min_periods:
            continue
        span = L[0] - w[0] / 2 + periods * n
        use = sel[L + w / 2 <= span + 1e-9]
        expected_bins = int(round(periods * n / w[0]))
        if len(use) < 0.95 * expected_bins:  # gaps would bias the integral
            continue
        if method == "exact":
            out[r] = np.sum((rods.y[use] - background) / F2[use] * rods.widths[use]) / (periods * n)
        elif method == "ratio":
            out[r] = np.sum((rods.y[use] - background) * rods.widths[use]) / np.sum(F2[use] * rods.widths[use])
        else:
            raise ValueError(f"method must be 'ratio' or 'exact', got {method!r}")
    return float(np.nanmedian(out)), out


# ----------------------------------------------------------------------------- fit


@dataclass
class StackingResult:
    orbits: StackingOrbits
    labels: list
    a: np.ndarray  # refined a_Delta(D) per column orbit (per offset)
    esd: np.ndarray
    cov: np.ndarray
    scale: float
    scale_esd: float
    background: float
    background_esd: float
    chi2_train: float
    chi2_test: float
    long_range: str
    n_offsets: int

    def table(self, lay, truth=None):
        """Rows ``(Delta, offsets, a, esd)``; ``P = a + 1/|G|`` for uniform long-range order."""
        rows = []
        for k, (o, a, e) in enumerate(zip(self.labels, self.a, self.esd)):
            rows.append(dict(delta=int(self.orbits.delta[o]), offsets=lay.offsets[self.orbits.members[o]], a=a,
                             esd=e, P=a + 1 / self.n_offsets if self.long_range == "uniform" else None))
        return rows

    def registry(self, lay):
        """
        Same-registry probability per refined separation, ``{Delta: (value, esd)}``.

        :math:`P_\\Delta(\\mathbf{0})` for uniform long-range order; with
        ``long_range="free"`` the deviation :math:`P_\\Delta(\\mathbf{0}) -
        P^\\infty_\\Delta(\\mathbf{0})` from the long-range part (Bragg peaks).
        """
        out = {}
        for d in sorted(set(self.orbits.delta[self.labels].tolist()) - {0}):
            cols = [k for k, o in enumerate(self.labels) if self.orbits.delta[o] == d]
            mult = np.array([len(self.orbits.members[self.labels[k]]) for k in cols], float)
            val = -(mult @ self.a[cols])
            var = mult @ self.cov[np.ix_(cols, cols)] @ mult
            out[d] = (val + (1 / self.n_offsets if self.long_range == "uniform" else 0.0), np.sqrt(var))
        return out


def _wls(X, y, s, ridge=1e-9):
    """Weighted least squares with a ridge relative to each column's diagonal (conditioning only)."""
    w = 1 / s**2
    A = X.T @ (X * w[:, None])
    A = A + ridge * np.diag(np.diag(A))
    x = np.linalg.solve(A, X.T @ (w * y))
    return x, np.linalg.inv(A)


def fit_stacking(rods, lay, delta_max, long_range="uniform", scale=None, held_out=0.2, seed=0, operators=None,
                 mask=None, ridge=1e-9):
    """
    Refine :math:`a_\\Delta(\\mathbf{D})` from rod profiles (weighted least squares).

    The model is ``scale * I + background``. With uniform long-range order
    the scale is refined (linear in ``scale`` and ``scale * a``); with
    ``long_range="free"`` it must be given.

    Parameters
    ----------
    rods : Rods
    lay : Layer
    delta_max : int
    long_range : {"uniform", "free"}
    scale : float, optional
        Required for ``"free"``.
    held_out : float
        Fraction of rows held out for :attr:`StackingResult.chi2_test`.
    mask : ndarray of bool, optional
        Rows to leave out (e.g. :func:`bragg_l_mask`).
    ridge : float
        Damping relative to each column's diagonal (conditioning near the
        Nyquist separation or with masked gaps).
    """

    orbits = stacking_orbits(lay, delta_max, operators)
    X, labels, fixed = stacking_design(rods.h, lay, orbits, rods.widths, long_range)
    keep = np.ones(len(rods), bool) if mask is None else ~np.asarray(mask, bool)
    test = np.random.default_rng(seed).random(len(rods)) < held_out
    if long_range == "uniform":
        M = np.column_stack([fixed, X, np.ones(len(rods))])
    else:
        if scale is None:
            raise ValueError("long_range='free' needs the scale (the Delta = 0 term no longer fixes it)")
        M = np.column_stack([scale * X, np.ones(len(rods))])
    y, s = rods.y, rods.sigma
    train = keep & ~test
    x, cov = _wls(M[train], y[train], s[train], ridge)
    chi2 = lambda sel: float(np.mean(((y[sel] - M[sel] @ x) / s[sel]) ** 2)) if sel.any() else np.nan
    if test.any():
        chi2_test = chi2(keep & test)
        x, cov = _wls(M[keep], y[keep], s[keep], ridge)  # final fit on all rows
    else:
        chi2_test = np.nan
    if long_range == "uniform":
        sc = x[0]
        J = np.zeros((len(x) - 2, len(x)))
        J[:, 0] = -x[1:-1] / sc**2
        J[:, 1:-1] = np.eye(len(x) - 2) / sc
        a, a_cov = x[1:-1] / sc, J @ cov @ J.T
        sc_esd = float(np.sqrt(cov[0, 0]))
    else:
        sc, sc_esd = float(scale), 0.0
        a, a_cov = x[:-1], cov[:-1, :-1]
    return StackingResult(orbits, labels, a, np.sqrt(np.diag(a_cov)), a_cov, float(sc), sc_esd, float(x[-1]),
                          float(np.sqrt(cov[-1, -1])), chi2(train), chi2_test, long_range, len(lay.offsets))


def scan_stacking(rods, lay, deltas, **kwargs):
    """Fit for each ``Delta_max`` in ``deltas``; returns ``(results, best)`` by held-out chi^2.

    Warns (in the result list) nothing; check that ``max(deltas) < n_layers / (2 w)`` (the
    Nyquist limit of the L bins), beyond which separations alias.
    """

    results = [fit_stacking(rods, lay, d, **kwargs) for d in deltas]
    best = int(np.nanargmin([r.chi2_test for r in results]))
    return results, best


# ----------------------------------------------------------------------------- rigid layers in a pair model


def rigid_layer_block(structure, lay, delta_max, xi, operators=None, sub=4, twins=None):
    r"""
    Rigid-layer stacking channel of a :class:`~rmc_discord.pairs.workflow.PairModel`.

    Each layer is an exclusive cluster of :math:`|G|` virtual layers, one
    per lateral offset, each a rigid unit with the layer structure factor
    as its prefactor. One coefficient per symmetry orbit of
    :math:`g_\Delta(\mathbf{E}) = P_\Delta(\mathbf{E}) -
    P^\infty_\Delta(\mathbf{E})`, :math:`0 \le \Delta \le` ``delta_max``
    (the :math:`\Delta = 0` terms free: the coefficients are on the scale
    of the data). Every voxel is modelled: the rods get a Gaussian
    in-plane cross-section of coherence length ``xi`` (A), averaged over
    the in-plane bin on ``sub`` x ``sub`` points; along L the bin
    factor is exact. Twin domains (the operators of the sampled data)
    are averaged with their fractions.

    Returns
    -------
    block : Block
        Kind ``"stacking"``; ``block.orbits`` is the
        :class:`StackingOrbits`, ``block.fields`` the :class:`Layer`
        and ``block.sites`` its atoms.
    """

    from rmc_discord.pairs.constraints import parameterize
    from rmc_discord.pairs.twins import operator_weights
    from rmc_discord.pairs.workflow import Block

    ops = layer_operators(lay) if operators is None else operators
    orbits = stacking_orbits(lay, delta_max, ops)
    A_par = abs(np.linalg.det(structure.A[:2, :2]))  # in-plane cell area (A^2): a and b lie in the xy plane
    n_col = len(orbits)
    f = (np.arange(sub) + 0.5) / sub - 0.5
    du = np.array([[x, y] for x in f for y in f])  # (sub^2, 2) offsets in bin units

    def design(h, widths, projection, operators):
        h = np.asarray(h, float).reshape(-1, 3)
        P = np.eye(3) if projection is None else np.asarray(projection, float)
        w = np.zeros(3) if widths is None else np.asarray(widths, float)
        axis_l = int(np.argmax(np.abs(P[2])))  # the volume axis along c*
        inplane = [a for a in range(3) if a != axis_l]
        dh = (du * w[inplane]) @ P[:, inplane].T  # (sub^2, 3) in h
        out = np.zeros((len(h), n_col))
        for W, frac in zip(*operator_weights(operators)):
            hp = h @ W
            rod = np.column_stack([np.rint(hp[:, :2]), hp[:, 2]])
            X, _, _ = stacking_design(rod, lay, orbits, widths=w[axis_l] * abs(P[2, axis_l]), long_range="free")
            prof = np.zeros(len(h))
            for d in dh @ W:
                q = hp + d - rod
                q[:, 2] = 0.0
                prof += np.exp(-0.5 * (xi * np.linalg.norm(structure.Q(q), axis=1)) ** 2)
            prof *= 2 * np.pi * xi**2 / A_par / len(dh)
            out += frac * X * prof[:, None]
        return out

    return Block("stacking", n_col, parameterize(n_col), design, orbits, lay.sites, "stacking", fields=lay,
                 columns=np.arange(n_col))


def stacking_table(structure, lay, orbits, c, esd=None):
    r"""
    Layer-pair table of refined :math:`g_\Delta(\mathbf{E})`: one row per
    layer pair vector :math:`(\mathbf{E}, \Delta / n_\ell)` of every orbit
    (both signs), as a :class:`~rmc_discord.analysis.correlations.Correlations`
    of quantity ``"stacking"`` (shells, export and the 3D view as for
    pair correlations).
    """

    from rmc_discord.analysis.correlations import Correlations

    c = np.asarray(c, float)
    esd = np.zeros_like(c) if esd is None else np.asarray(esd, float)
    x, value, error = [], [], []
    for k, (d, members) in enumerate(zip(orbits.delta, orbits.members)):
        for m in members:
            E = lay.offsets[m] - np.rint(lay.offsets[m])
            for sign in (1, -1):
                x.append(sign * np.array([E[0], E[1], d / lay.n_layers]))
                value.append(c[k])
                error.append(esd[k])
    x = np.array(x).reshape(-1, 3)
    x = np.unique(np.round(np.column_stack([x, value, error]), 12), axis=0)  # Delta = 0: E and -E once each
    x, value, error = x[:, :3], x[:, 3], x[:, 4]
    r = x @ structure.A.T
    n = len(x)
    return Correlations(quantity="stacking", sites=np.zeros((n, 2), int), labels=["layer-layer"] * n,
                        orbits=np.zeros((n, 2), int), dR=np.rint(x).astype(int), r=r,
                        distance=np.linalg.norm(r, axis=1), value=value, error=error, count=np.ones(n),
                        tensor=None, normalized=False)
