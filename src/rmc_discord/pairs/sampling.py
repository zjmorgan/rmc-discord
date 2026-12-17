r"""
Diffuse-scattering observations from a measured volume.

Bins are used as measured (no snapping to a supercell grid): centers
:math:`\mathbf{h}`, intensities, uncertainties, the bin widths and the
projection matrix for exact bin averaging. Bragg regions, a
:math:`|\mathbf{Q}|` range and powder rings can be masked, and
Laue-equivalent bins can be merged into one observation per orbit.
"""

from dataclasses import dataclass, field

import numpy as np

from rmc_discord.pairs.selection import (bragg_mask, canonical, coset_operators, in_fundamental_domain, laue_operators,
                                         powder_ring_mask)
from rmc_discord.pairs.twins import _normalized, closure


@dataclass
class Observations:
    """
    Intensities at measured bins.

    Attributes
    ----------
    h : ndarray, (m, 3)
        Miller indices of the bin centers (one measured member per orbit
        when merged).
    y, sigma : ndarray, (m,)
        Intensities and uncertainties.
    index : ndarray of int, (m, 3)
        Volume bin of each observation.
    count : ndarray of int, (m,)
        Bins merged into each observation.
    widths : ndarray, (3,)
        Bin widths along the volume axes.
    projection : ndarray, (3, 3)
        Projection matrix of the volume (``h = W u``).
    held : ndarray of bool, (m,)
        Held-out observations for validation.
    info : dict
        Masking summary.
    counts, exposure : ndarray, (m,) or None
        Total counts :math:`N` and exposure :math:`E` (summed normalization)
        of each observation, when the volume came with them: :math:`N` is
        Poisson with mean :math:`E\\,\\mu`, :math:`\\mu` the model intensity
        on the scale of ``y = N / E``. Needed for ``likelihood="poisson"``
        fits (:meth:`~rmc_discord.pairs.workflow.PairModel.fit`).
    background_counts, background_exposure : ndarray, (m,) or None
        Counts :math:`N_b` and exposure :math:`E_b` of a measured
        background, ``background_scale`` times whose rate adds to the
        sample's; ``y`` is then the subtracted intensity. A Poisson fit
        profiles the background rate out bin by bin
        (:func:`~rmc_discord.pairs.normal.profile_background`).

    """

    h: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    index: np.ndarray
    count: np.ndarray
    widths: np.ndarray
    projection: np.ndarray
    held: np.ndarray
    info: dict = field(default_factory=dict)
    counts: np.ndarray = None
    exposure: np.ndarray = None
    background_counts: np.ndarray = None
    background_exposure: np.ndarray = None
    background_scale: float = 1.0

    def __len__(self):
        return len(self.y)

    @property
    def measured_background(self):
        """Whether background counts and exposures are available."""
        return self.background_counts is not None and self.background_exposure is not None

    def _rows(self, keep):
        take = lambda a: None if a is None else a[keep]  # noqa: E731
        return dict(counts=take(self.counts), exposure=take(self.exposure),
                    background_counts=take(self.background_counts),
                    background_exposure=take(self.background_exposure), background_scale=self.background_scale)

    @property
    def poisson(self):
        """Whether counts and exposures are available."""
        return self.counts is not None and self.exposure is not None

    def select(self, keep):
        keep = np.asarray(keep)
        return Observations(self.h[keep], self.y[keep], self.sigma[keep], self.index[keep], self.count[keep],
                            self.widths, self.projection, self.held[keep], dict(self.info), **self._rows(keep))

    def split(self, fraction, seed=0):
        """Same observations with a new random held-out set."""
        held = np.random.default_rng(seed).random(len(self)) < fraction
        return Observations(self.h, self.y, self.sigma, self.index, self.count, self.widths,
                            self.projection, held, dict(self.info), **self._rows(slice(None)))


def from_volume(
    volume,
    structure,
    bragg_radius=0.15,
    bragg_outlier=None,
    bragg_reference=None,
    bragg_signal_radius=None,
    q_range=(0.0, np.inf),
    h_max=None,
    rings=False,
    merge="mean",
    extra=(),
    symmetry=None,
    twins=None,
    error_floor=0.0,
    held_out=0.1,
    seed=0,
    planes=(),
    rods=None,
    strong=None,
    counts=None,
    exposure=None,
    background_counts=None,
    background_exposure=None,
    background_scale=1.0,
):
    r"""
    Observations from a volume.

    Parameters
    ----------
    volume : rmc_discord.data.volume.Volume
        Measured (diffuse) intensity.
    structure : Structure
        Average structure (Bragg positions, Laue group, metric).
    bragg_radius : float, optional
        Exclusion radius around allowed Bragg peaks (inverse Angstrom);
        zero keeps them.
    q_range : tuple of float, optional
        Kept :math:`|\mathbf{Q}|` range (inverse Angstrom).
    h_max : float, optional
        Keep :math:`\max_a |h_a| \le` ``h_max``.
    rings : bool, optional
        Mask powder rings found in the radial profile.
    merge : {"mean", "first", None}, optional
        Merge Laue-equivalent bins: inverse-variance mean (for data that
        are not symmetrized), one member (symmetrized data: only bins in
        the fundamental domain are kept, which also covers operators that
        do not map the grid onto itself), or keep all.
    extra : sequence, optional
        Extra Laue operators when the data symmetry exceeds the
        structure's (see :func:`~rmc_discord.pairs.selection.laue_operators`):
        equal twin domains over the cosets, merged by the enlarged group.
    bragg_outlier : float, optional
        Mask only the Tukey-fence outliers within ``bragg_radius`` of each
        peak (:func:`~rmc_discord.pairs.selection.bragg_mask`), e.g. 1.5;
        default the whole sphere.
    bragg_reference : ndarray or Volume, optional
        Intensities on the volume's grid whose fences define the Bragg
        outliers, instead of the fitted signal, e.g. the high-temperature
        data of a temperature difference, where the peaks and their tails
        are strong and the low-temperature diffuse scattering is weak.
    bragg_signal_radius : float, optional
        With ``bragg_reference``, also mask the Tukey-fence outliers of
        the fitted signal itself within this radius (inverse Angstrom),
        e.g. peaks of a temperature difference that do not subtract
        (lattice contraction, extinction, Debye-Waller changes).
    symmetry : sequence of (3, 3), optional
        Rotations (``x, y, z`` convention, ``h @ R``) to merge equivalent
        bins by, e.g. a subset of the Laue group; their closure is used.
        Default: the Laue group with ``extra``.
    twins : sequence of (R, fraction), optional
        Twin domains (:mod:`~rmc_discord.pairs.twins`): rotations and
        relative volume fractions, the main domain ``(identity, f_0)``
        included. The Bragg peaks of every domain are masked, and the fit
        averages the model over the domains with these weights. Default:
        from ``extra``.
    error_floor : float, optional
        Relative uncertainty added in quadrature, :math:`\sigma^2 \to
        \sigma^2 + (f y)^2`.
    held_out : float, optional
        Fraction of observations held out for validation.
    planes : sequence of (normal, value, half_width), optional
        Planes to exclude, e.g. ``((0, 0, 1), 0.0, 0.15)`` for the slab
        ``|l| <= 0.15``: bins with ``|h . normal - value| <= half_width``
        for any Laue image of ``h`` (artefacts copied by symmetrization are
        masked on every equivalent plane).
    rods : tuple, optional
        ``(axis, conditions, half_widths)`` of :func:`rod_mask`: bins on
        rods along a Miller axis through the integer positions of the
        other two indices that meet the reflection conditions (e.g.
        stacking-fault rods), masked like the excluded planes.
    strong : tuple, optional
        ``(fraction, radius)`` of :func:`strong_bragg_mask`: bins within
        ``radius`` (1/A) of the Bragg positions of any domain whose
        :math:`|F|^2` exceeds ``fraction`` of the largest (the tails of
        the strongest peaks reach beyond the Bragg mask), removed after
        the powder rings.
    seed : int, optional
        Seed of the held-out split.
    counts, exposure : ndarray or Volume, optional
        Counts :math:`N` and exposure :math:`E` of every bin (arrays of the
        volume's shape, or volumes whose ``signal`` they are), with
        ``volume.signal = N / E``: the raw counts and the normalization
        of a neutron measurement, or :func:`rmc_discord.data.volume.poisson_counts`
        of a volume reduced by the Poisson maximum-likelihood estimator.
        ``counts="infer"`` takes them from the volume that way. They are
        kept with the observations for Poisson fits; merged bins add both
        (the sum of Poisson counts with one mean intensity is Poisson).
        ``error_floor`` does not apply to them.
    background_counts, background_exposure : ndarray or Volume, optional
        Counts and exposure of a measured background (with ``counts``),
        the volume being the subtracted
        ``N/E - background_scale * N_b/E_b``. Merged bins add them too,
        which is exact when :math:`E/E_b` is the same over the merged bins
        (e.g. normalizations differing by the proton charge only).
    background_scale : float, optional
        Scale :math:`t` of the background.

    Returns
    -------
    obs : Observations

    """

    if twins is None:
        twins = [(R, 1.0) for R in coset_operators(structure, extra)] if extra else [(np.eye(3), 1.0)]
    twins = _normalized(twins)
    ops = (laue_operators(structure, extra).astype(float) if symmetry is None
           else np.array(closure([np.asarray(R, float) for R in symmetry])))

    if isinstance(counts, str):
        if counts != "infer":
            raise ValueError(f"counts must be an array, a volume or 'infer', got {counts!r}")
        from rmc_discord.data.volume import poisson_counts

        counts, exposure = poisson_counts(volume)
    if (counts is None) != (exposure is None):
        raise ValueError("give both counts and exposure or neither")
    if counts is not None:
        counts = np.asarray(getattr(counts, "signal", counts), float)
        exposure = np.asarray(getattr(exposure, "signal", exposure), float)
        if counts.shape != volume.signal.shape or exposure.shape != volume.signal.shape:
            raise ValueError("counts and exposure must have the volume's shape")
    if (background_counts is None) != (background_exposure is None):
        raise ValueError("give both background counts and exposure or neither")
    if background_counts is not None:
        if counts is None:
            raise ValueError("background counts need the sample's counts and exposure")
        background_counts = np.asarray(getattr(background_counts, "signal", background_counts), float)
        background_exposure = np.asarray(getattr(background_exposure, "signal", background_exposure), float)
        if background_counts.shape != volume.signal.shape or background_exposure.shape != volume.signal.shape:
            raise ValueError("background counts and exposure must have the volume's shape")

    valid = np.isfinite(volume.signal) & np.isfinite(volume.variance) & (volume.variance > 0)
    if counts is not None:
        valid &= np.isfinite(counts) & np.isfinite(exposure) & (exposure > 0) & (counts >= 0)
    if background_counts is not None:
        valid &= (np.isfinite(background_counts) & np.isfinite(background_exposure) & (background_exposure > 0)
                  & (background_counts >= 0))
    index = np.argwhere(valid)
    h = volume.hkl(index)
    y = volume.signal[valid]
    var = volume.variance[valid]
    N = counts[valid] if counts is not None else None
    E = exposure[valid] if counts is not None else None
    Nb = background_counts[valid] if background_counts is not None else None
    Eb = background_exposure[valid] if background_counts is not None else None
    info = {"bins": int(valid.sum()), "q_range": tuple(float(q) for q in q_range), "bragg_radius": float(bragg_radius),
            "bragg_outlier": bragg_outlier, "bragg_signal_radius": bragg_signal_radius,
            "h_max": h_max}

    keep = np.ones(len(y), bool)
    Q = np.linalg.norm(structure.Q(h), axis=1)
    keep &= (Q >= q_range[0]) & (Q <= q_range[1])
    if h_max is not None:
        keep &= np.all(np.abs(h) <= h_max, axis=1)
    masked = {"bragg": h[:0], "rings": h[:0], "planes": h[:0], "rods": h[:0]}
    if rods is not None:
        on = np.zeros(len(h), bool)
        on[keep] = rod_mask(h[keep], *rods)
        info["rods"] = int((on & keep).sum())
        masked["rods"] = h[on & keep]
        keep &= ~on
    if planes:
        on = np.zeros(len(h), bool)
        W = ops
        for normal, value, half_width in planes:
            normal = np.asarray(normal, float)
            for w in W:
                on[keep] |= np.abs((h[keep] @ w) @ normal - value) <= half_width
        info["planes"] = int((on & keep).sum())
        masked["planes"] = h[on & keep]
        keep &= ~on
    if bragg_radius > 0:
        bragg = np.zeros(len(h), bool)
        ref = y if bragg_reference is None else np.asarray(getattr(bragg_reference, "signal", bragg_reference),
                                                                 float)[valid]
        bragg[keep] = bragg_mask(h[keep], structure, bragg_radius, domains=[R for R, _ in twins], values=ref[keep],
                                 outlier=bragg_outlier)
        if bragg_signal_radius and bragg_reference is not None:
            bragg[keep] |= bragg_mask(h[keep], structure, bragg_signal_radius, domains=[R for R, _ in twins],
                                      values=y[keep], outlier=bragg_outlier)
        info["bragg"] = int((bragg & keep).sum())
        masked["bragg"] = h[bragg & keep]
        keep &= ~bragg
    if rings:
        ring, centers = powder_ring_mask(Q[keep], y[keep])
        info["ring_centers"] = centers
        sub = np.flatnonzero(keep)
        info["rings"] = int(ring.sum())
        masked["rings"] = h[sub[ring]]
        keep[sub[ring]] = False
    masked["strong"] = h[:0]
    if strong is not None:
        on = np.zeros(len(h), bool)
        on[keep] = strong_bragg_mask(h[keep], structure, *strong, domains=[R for R, _ in twins])
        info["strong"] = int(on.sum())
        masked["strong"] = h[on]
        keep &= ~on
    info["masked"] = masked
    index, h, y, var = index[keep], h[keep], y[keep], var[keep]
    if N is not None:
        N, E = N[keep], E[keep]
    if Nb is not None:
        Nb, Eb = Nb[keep], Eb[keep]
    var = var + (error_floor * y) ** 2

    count = np.ones(len(y), dtype=np.int64)
    if merge == "first" and len(y):
        # symmetrized data: keep the bins in the fundamental domain. Merging by exact images alone
        # misses operators that do not map the grid onto itself (e.g. the 6-fold on an orthogonal
        # grid), which would keep correlated copies of one orbit and leak them across the held-out split.
        inside = in_fundamental_domain(h, structure, operators=ops)
        info["outside_domain"] = int((~inside).sum())
        y, var, index, h = y[inside], var[inside], index[inside], h[inside]
        if N is not None:
            N, E = N[inside], E[inside]
        if Nb is not None:
            Nb, Eb = Nb[inside], Eb[inside]
    if merge is not None and len(y):
        key = canonical(h, structure, operators=ops)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        count = np.bincount(inverse)
        if merge == "mean":
            w = 1.0 / var
            sw = np.bincount(inverse, w)
            y = np.bincount(inverse, w * y) / sw
            var = 1.0 / sw
            if N is not None:
                N, E = np.bincount(inverse, N), np.bincount(inverse, E)
            if Nb is not None:
                Nb, Eb = np.bincount(inverse, Nb), np.bincount(inverse, Eb)
        else:
            y, var = y[first], var[first]
            if N is not None:
                N, E = N[first], E[first]
            if Nb is not None:
                Nb, Eb = Nb[first], Eb[first]
        index, h = index[first], h[first]
    info["observations"] = int(len(y))
    info["extra"] = tuple(extra)
    info["symmetry"] = int(len(ops))
    info["twins"] = tuple((R.tolist(), f) for R, f in twins)
    if N is not None:
        info["counts"] = dict(median=float(np.median(N)) if len(N) else 0.0, zero=int(np.sum(N == 0)))

    held = np.random.default_rng(seed).random(len(y)) < held_out
    return Observations(h, y, np.sqrt(var), index, count, np.asarray(volume.widths, float),
                        np.asarray(volume.W, float), held, info, N, E, Nb, Eb, float(background_scale))


def percentile_background(volume, structure, percentile=15.0, width=0.05, coarsen=2, counts=None, exposure=None,
                          mask=None, min_bins=200):
    r"""
    Fixed :math:`|\mathbf{Q}|`-dependent background: a low percentile of each shell.

    Meant to be added to the model (``offset`` of
    :meth:`~rmc_discord.pairs.workflow.PairModel.fit`) rather than
    subtracted from the data, so that a Poisson fit models the measured
    counts as :math:`E\,(\text{model} + b)`. The refined correlations
    then describe the intensity above the floor of each shell: the
    isotropic part of the diffuse scattering at that floor goes into
    :math:`b`.

    At a few counts per bin a low percentile is set by the counting
    noise (a bin of mean 3 counts reads zero 5% of the time), so bins are
    first merged in blocks of ``coarsen`` along each axis: as
    :math:`\sum N / \sum E` with counts, else the mean signal.

    Parameters
    ----------
    volume : rmc_discord.data.volume.Volume
    structure : Structure
        For :math:`|\mathbf{Q}|`.
    percentile, width : float, optional
        Percentile and shell width (inverse Angstrom).
    coarsen : int, optional
        Block size; 1 uses the bins as they are.
    counts, exposure : ndarray, Volume or "infer", optional
        As for :func:`from_volume`.
    mask : ndarray of bool, optional
        Bins to ignore (e.g. rods, a beam stop), the volume's shape.
    min_bins : int, optional
        Shells with fewer (coarse) bins are interpolated over.

    Returns
    -------
    background : callable
        ``background(h) -> b`` per row, interpolated in
        :math:`|\mathbf{Q}|` and constant beyond the measured shells.
    curve : tuple of ndarray
        ``(q, value, error)`` of the shells.

    """

    from rmc_discord.data.volume import poisson_counts, radial_percentile

    if isinstance(counts, str):
        counts, exposure = poisson_counts(volume)
    signal = np.array(volume.signal, float)
    bad = ~np.isfinite(signal)
    if mask is not None:
        bad |= np.asarray(mask, bool)
    c = max(int(coarsen), 1)
    shape = tuple(n // c for n in signal.shape)
    trim = tuple(slice(0, n * c) for n in shape)

    def blocks(a):
        a = a[trim]
        return a.reshape(shape[0], c, shape[1], c, shape[2], c)

    if counts is not None:
        N = np.where(bad, 0.0, np.asarray(getattr(counts, "signal", counts), float))
        E = np.where(bad, 0.0, np.asarray(getattr(exposure, "signal", exposure), float))
        N, E = np.nan_to_num(N), np.nan_to_num(E)
        sN, sE = blocks(N).sum((1, 3, 5)), blocks(E).sum((1, 3, 5))
        with np.errstate(invalid="ignore", divide="ignore"):
            coarse = np.where(sE > 0, sN / sE, np.nan)
    else:
        s = np.where(bad, np.nan, signal)
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            coarse = np.nanmean(blocks(s), axis=(1, 3, 5))
    centers = [0.5 * (e[1:] + e[:-1])[: n * c].reshape(n, c).mean(1) for e, n in zip(volume.edges, shape)]
    U = np.stack(np.meshgrid(*centers, indexing="ij"), -1).reshape(-1, 3)
    Q = np.linalg.norm(structure.Q(U @ np.asarray(volume.W, float).T), axis=1)
    q, value, error, _ = radial_percentile(coarse.ravel(), Q, percentile, width, min_bins)
    if len(q) == 0:
        raise ValueError("no shell has enough measured bins")

    def background(h):
        return np.interp(np.linalg.norm(structure.Q(np.asarray(h, float)), axis=1), q, value)

    return background, (q, value, error)


def parse_conditions(text):
    """
    Reflection conditions from text such as ``"h+k=2n, k≠3n"``: a list of
    ``(coefficients, modulus, equal)`` for ``c·(h, k, l) ≡ 0 (mod m)``
    (``equal``) or ``≢ 0`` (``"≠"`` or ``"!="``). Empty text: no condition.
    """
    import re

    out = []
    for entry in re.split(r"[,;]", text):
        entry = entry.replace(" ", "")
        if not entry:
            continue
        m = re.fullmatch(r"([-+0-9hkl]+)(=|!=|≠)(\d*)n", entry, flags=re.IGNORECASE)
        if not m:
            raise ValueError(f"cannot read the condition {entry!r}: use e.g. 'h+k=2n' or 'k≠3n'")
        coefficients = np.zeros(3, int)
        expression = m.group(1).lower()
        terms = re.findall(r"([-+]?)(\d*)([hkl])", expression)
        unsigned = any(not s for s, _, _ in terms[1:])  # "hk" is not "h+k"
        if not terms or unsigned or "".join(s + d + x for s, d, x in terms).lstrip("+") != expression.lstrip("+"):
            raise ValueError(f"cannot read the condition {entry!r}: use e.g. 'h+k=2n' or 'k≠3n'")
        for sign, digits, letter in terms:
            coefficients["hkl".index(letter)] += (-1 if sign == "-" else 1) * int(digits or 1)
        modulus = int(m.group(3) or 1)
        if modulus < 1:
            raise ValueError(f"{entry!r}: the modulus must be a positive integer")
        out.append((tuple(int(c) for c in coefficients), modulus, m.group(2) == "="))
    return out


def rod_mask(h, axis, conditions=(), half_widths=(0.05, 0.05)):
    """
    Bins on rods along Miller axis ``axis`` (0, 1, 2 for h, k, l): within
    ``half_widths`` (r.l.u., of the other two indices in order) of integer
    positions whose indices meet ``conditions`` (:func:`parse_conditions`
    or its text), e.g. ``rod_mask(h, 2, "h+k=2n, k≠3n", (0.05, 0.1))`` for
    the stacking-fault rods of a monoclinic layered crystal.
    """

    h = np.asarray(h, float).reshape(-1, 3)
    if isinstance(conditions, str):
        conditions = parse_conditions(conditions)
    other = [a for a in range(3) if a != axis]
    nearest = np.rint(h).astype(int)
    on = np.ones(len(h), bool)
    for a, w in zip(other, half_widths):
        on &= np.abs(h[:, a] - nearest[:, a]) <= w
    index = nearest.copy()
    index[:, axis] = 0  # the conditions concern the rod's in-plane indices
    for coefficients, modulus, equal in conditions:
        zero = (index @ np.asarray(coefficients)) % modulus == 0
        on &= zero if equal else ~zero
    return on


def strong_bragg_mask(h, structure, fraction, radius, domains=None):
    """
    Positions ``h`` within ``radius`` (1/A) of Bragg peaks of any domain
    with :math:`|F|^2` above ``fraction`` of the largest.

    The tails of the strongest peaks reach beyond the Bragg mask; they are
    not diffuse scattering. ``domains`` are the rotations of the twin
    domains (default the identity).
    """

    from rmc_discord.pairs.bragg import structure_factor

    h = np.asarray(h, float).reshape(-1, 3)
    out = np.zeros(len(h), bool)
    for W in domains if domains else [np.eye(3)]:
        hw = h @ np.asarray(W, float)
        G = np.rint(hw)
        uniq, inv = np.unique(G, axis=0, return_inverse=True)
        F2 = np.abs(structure_factor(uniq, structure)) ** 2
        strong = (F2 > fraction * F2.max())[inv.ravel()]
        out |= strong & (np.linalg.norm(structure.Q(hw - G), axis=1) < radius)
    return out
