"""Histogrammed reciprocal-space volumes read with Mantid."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def data_root():
    """
    Directory with private experimental data.

    Returns
    -------
    root : pathlib.Path or None
        ``$DIFFUSE_DATA_ROOT`` if set, else None.

    """

    root = os.environ.get("DIFFUSE_DATA_ROOT")
    return Path(root) if root else None


@dataclass
class Volume:
    r"""
    Regular-grid volume of intensity in reciprocal space.

    Attributes
    ----------
    signal : ndarray, (n0, n1, n2)
        Intensity; NaN where not measured.
    variance : ndarray, (n0, n1, n2)
        Squared uncertainty.
    edges : list of ndarray
        Bin edges along each axis in projection coordinates ``u``.
    W : ndarray, (3, 3)
        Projection matrix, :math:`\mathbf{h} = W \mathbf{u}`.
    lattice : tuple or None
        Oriented-lattice parameters stored with the data, if any.

    """

    signal: np.ndarray
    variance: np.ndarray
    edges: list
    W: np.ndarray
    lattice: tuple = None

    @property
    def shape(self):
        return self.signal.shape

    @property
    def centers(self):
        """Bin centers along each axis."""
        return [0.5 * (e[1:] + e[:-1]) for e in self.edges]

    @property
    def widths(self):
        """Bin widths along each axis."""
        return np.array([e[1] - e[0] for e in self.edges])

    def hkl(self, index):
        """
        Miller indices of bin centers.

        Parameters
        ----------
        index : array_like, (..., 3), int
            Bin indices.

        Returns
        -------
        hkl : ndarray, (..., 3)
            Miller indices.

        """

        index = np.asarray(index)
        u = np.stack(
            [self.edges[a][0] + (index[..., a] + 0.5) * self.widths[a] for a in range(3)],
            axis=-1,
        )
        return u @ self.W.T

    def index(self, hkl):
        """
        Bin containing each point.

        Parameters
        ----------
        hkl : array_like, (..., 3)
            Miller indices.

        Returns
        -------
        index : ndarray, (..., 3), int
            Bin indices.
        inside : ndarray of bool, (...)
            True where the point lies inside the volume.

        """

        u = np.asarray(hkl, dtype=float) @ np.linalg.inv(self.W).T
        index = np.stack(
            [np.floor((u[..., a] - self.edges[a][0]) / self.widths[a]) for a in range(3)],
            axis=-1,
        ).astype(int)
        inside = np.all((index >= 0) & (index < np.array(self.shape)), axis=-1)
        return index, inside

    def __truediv__(self, norm):
        """
        Normalized volume, e.g. ``data / norm``.

        The normalization is treated as exact; bins where it is not
        positive become NaN.
        """
        if self.shape != norm.shape or not np.allclose(self.W, norm.W):
            raise ValueError("volumes are on different grids")
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.where(norm.signal > 0, norm.signal, np.nan)
            signal = self.signal / n
            variance = self.variance / n**2
        return Volume(
            signal=signal,
            variance=variance,
            edges=self.edges,
            W=self.W,
            lattice=self.lattice,
        )

    def __mul__(self, factor):
        """Volume scaled by a number, e.g. ``0.9 * background`` (variance by its square)."""
        factor = float(factor)
        return Volume(
            signal=factor * self.signal,
            variance=factor**2 * self.variance,
            edges=self.edges,
            W=self.W,
            lattice=self.lattice,
        )

    __rmul__ = __mul__

    def __sub__(self, other):
        """Difference of two volumes on the same grid."""
        if self.shape != other.shape or not np.allclose(self.W, other.W):
            raise ValueError("volumes are on different grids")
        return Volume(
            signal=self.signal - other.signal,
            variance=self.variance + other.variance,
            edges=self.edges,
            W=self.W,
            lattice=self.lattice,
        )


def load(filename):
    """
    Read an MDHistoWorkspace NeXus file with ``LoadMD``.

    Parameters
    ----------
    filename : str or path
        File written by ``SaveMD``.

    Returns
    -------
    volume : Volume
        Signal, variance, bin edges, and projection.

    """

    from mantid.simpleapi import DeleteWorkspace, LoadMD

    name = "__rmc_discord_volume"
    ws = LoadMD(str(filename), LoadHistory=False, OutputWorkspace=name)

    signal = ws.getSignalArray().copy()
    variance = ws.getErrorSquaredArray().copy()

    edges = []
    for a in range(3):
        d = ws.getDimension(a)
        edges.append(np.linspace(d.getMinimum(), d.getMaximum(), d.getNBins() + 1))

    W, lattice = np.eye(3), None
    if ws.getNumExperimentInfo() > 0:
        info = ws.getExperimentInfo(0)
        run = info.run()
        if run.hasProperty("W_MATRIX"):
            value = run.getLogData("W_MATRIX").value
            if isinstance(value, str):
                value = [float(v) for v in value.split(",")]
            W = np.array(value, dtype=float).reshape(3, 3)
        sample = info.sample()
        if sample.hasOrientedLattice():
            ol = sample.getOrientedLattice()
            lattice = (ol.a(), ol.b(), ol.c(), ol.alpha(), ol.beta(), ol.gamma())

    DeleteWorkspace(name)

    bad = ~np.isfinite(signal) | ~np.isfinite(variance)
    signal[bad] = np.nan
    variance[bad] = np.nan

    return Volume(signal=signal, variance=variance, edges=edges, W=W, lattice=lattice)


def save(volume, filename):
    """
    Write a volume as an MDHistoWorkspace with ``SaveMD``.

    Parameters
    ----------
    volume : Volume
        Volume to write.
    filename : str or path
        Output NeXus file.

    """

    from mantid.simpleapi import (
        AddSampleLog,
        CreateMDHistoWorkspace,
        DeleteWorkspace,
        SaveMD,
    )

    name = "__rmc_discord_save"
    names = []
    for a in range(3):
        v = volume.W[:, a]
        names.append("[" + ",".join(f"{c:g}" for c in v) + "]")

    extents = []
    for e in volume.edges:
        extents += [e[0], e[-1]]

    CreateMDHistoWorkspace(
        SignalInput=volume.signal.ravel(order="F"),
        ErrorInput=np.sqrt(volume.variance).ravel(order="F"),
        Dimensionality=3,
        Extents=extents,
        NumberOfBins=list(volume.shape),
        Names=names,
        Units="rlu,rlu,rlu",
        OutputWorkspace=name,
    )
    AddSampleLog(
        Workspace=name,
        LogName="W_MATRIX",
        LogText=",".join(f"{v:.12g}" for v in volume.W.ravel()),
        LogType="String",
    )
    SaveMD(name, Filename=str(filename))
    DeleteWorkspace(name)


def placeholder_errors(signal, variance, tol=1e-12):
    """
    Whether the variance is a placeholder rather than an error estimate.

    True when every measured bin has :math:`\\sigma^2 = I^2` (relative error
    one, e.g. errors written as the signal itself) or :math:`\\sigma^2 = 0`.
    """

    signal, variance = np.asarray(signal, float), np.asarray(variance, float)
    on = np.isfinite(signal) & np.isfinite(variance) & (signal != 0)
    if not on.any():
        return False
    s, v = signal[on], variance[on]
    return bool(np.all(v == 0) or np.all(np.abs(v - s**2) <= tol * s**2))


def scatter_variance(signal, size=7, min_fraction=0.05):
    """
    Errors from the data's own scatter: a local variance for every bin.

    For white noise the second difference along an axis,
    :math:`d_2 = I_{i-1} - 2 I_i + I_{i+1}`, has mean square
    :math:`6\\sigma^2`, while smooth (diffuse) intensity contributes
    little. The variance of a bin is the mean of :math:`d_2^2 / 6` over the
    three axes and over a ``size``-cubed box around it (unmeasured bins
    left out), so it follows a noise level that varies across the volume
    (e.g. growing with :math:`|\\mathbf{Q}|` in reconstructed X-ray data).
    Sharp features (Bragg peaks, rods) inflate it near them; they are
    masked in a refinement anyway.

    Parameters
    ----------
    signal : ndarray
        Intensity on a grid (NaN for unmeasured bins).
    size : int, optional
        Box edge (bins).
    min_fraction : float, optional
        Smallest fraction of the box with second differences; bins below
        get NaN.

    Returns
    -------
    variance : ndarray
        NaN where the signal is NaN.
    """

    from scipy.ndimage import uniform_filter

    S = np.asarray(signal, float)
    total = np.zeros_like(S)
    count = np.zeros_like(S)
    for ax in range(S.ndim):
        a = np.moveaxis(S, ax, 0)
        d2 = np.full_like(a, np.nan)
        d2[1:-1] = (a[:-2] - 2 * a[1:-1] + a[2:]) ** 2 / 6
        d2 = np.moveaxis(d2, 0, ax)
        ok = np.isfinite(d2)
        total += np.where(ok, d2, 0.0)
        count += ok
    num = uniform_filter(total, size, mode="nearest")
    den = uniform_filter(count, size, mode="nearest")
    variance = np.where(den > min_fraction * S.ndim, num / np.maximum(den, 1e-12), np.nan)
    variance[~np.isfinite(S)] = np.nan
    return variance


def inject_errors(filename, variance, note):
    """
    Write ``variance`` into the ``errors_squared`` of a ``SaveMD`` NeXus file, in place.

    ``variance`` is in the file's array order (``signal`` dataset); the
    ``note`` describing the error model is stored as an attribute of the
    dataset.
    """

    import h5py

    with h5py.File(filename, "r+") as f:
        d = f["MDHistoWorkspace/data/errors_squared"]
        if d.shape != np.shape(variance):
            raise ValueError(f"variance shape {np.shape(variance)} is not the file's {d.shape}")
        d[...] = variance
        d.attrs["rmc_discord_error_model"] = note


def bin_Q(volume, B, chunk=16):
    r"""
    :math:`|\mathbf{Q}|` (inverse Angstrom) of every bin centre.

    Parameters
    ----------
    volume : Volume
    B : ndarray, (3, 3)
        Reciprocal basis with ``Q = 2 pi B h`` (e.g. ``Structure.B``).
    chunk : int
        Planes of the first axis per step.
    """

    c = volume.centers
    out = np.empty(volume.shape)
    M = 2 * np.pi * np.asarray(B, float) @ volume.W
    k, l = np.meshgrid(c[1], c[2], indexing="ij")
    for start in range(0, len(c[0]), chunk):
        h = c[0][start : start + chunk]
        u = np.stack(np.broadcast_arrays(h[:, None, None], k[None], l[None]), axis=-1)
        out[start : start + len(h)] = np.linalg.norm(u @ M.T, axis=-1)
    return out


def poisson_counts(volume, tol=1e-3):
    r"""
    Counts and exposure of a volume reduced by the Poisson maximum-likelihood estimator.

    A bin of total counts :math:`N` and exposure :math:`E = \sum 1/c`
    (summed inverse corrections) stores :math:`I = N / E` with
    :math:`\sigma^2 = \max(N, 1) / E^2`, so both are recovered exactly:
    :math:`N = (I/\sigma)^2` and :math:`E = N / I` when :math:`N \ge 1`,
    :math:`N = 0` and :math:`E = 1/\sigma` when :math:`I = 0`.

    Parameters
    ----------
    volume : Volume
    tol : float, optional
        Largest deviation of the recovered :math:`N` from an integer; a
        volume with other errors (inverse-variance merging, scatter
        estimates, a subtracted background) is rejected.

    Returns
    -------
    counts, exposure : ndarray
        Of the volume's shape; NaN where it is not measured.

    """

    I, var = np.asarray(volume.signal, float), np.asarray(volume.variance, float)
    ok = np.isfinite(I) & np.isfinite(var) & (var > 0) & (I >= 0)
    N = np.full(I.shape, np.nan)
    E = np.full(I.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.where(I[ok] > 0, I[ok] ** 2 / var[ok], 0.0)
        e = np.where(I[ok] > 0, n / I[ok], 1 / np.sqrt(var[ok]))
    off = np.abs(n - np.rint(n))
    bad = (off > tol) | ((I[ok] > 0) & (np.rint(n) < 1))
    if np.any(bad):
        raise ValueError(f"{bad.sum()} of {ok.sum()} bins do not have Poisson errors sigma^2 = max(N, 1)/E^2 "
                         f"(largest deviation of N from an integer {off.max():.3g}): give counts and exposure "
                         "explicitly")
    N[ok], E[ok] = np.rint(n), e
    return N, E


def radial_percentile(signal, Q, percentile=15.0, width=0.02, min_bins=200):
    r"""
    A :math:`|\mathbf{Q}|`-dependent background: a low percentile of the
    measured bins in each shell.

    In each shell of ``width`` the ``percentile`` of the finite bins is
    taken (most of a shell is diffuse, so a low percentile sits under the
    diffuse and well below the Bragg peaks); shells with fewer than
    ``min_bins`` measured bins are skipped and interpolated over.

    Returns
    -------
    q : ndarray
        Shell centres (inverse Angstrom) of the kept shells.
    value : ndarray
        The percentile per shell.
    error : ndarray
        Its standard error, from the order-statistic density:
        :math:`\sqrt{p(1-p)/n}\,(I_{p+\delta} - I_{p-\delta})/2\delta`
        with :math:`\delta = 0.05`.
    n : ndarray of int
        Bins per shell.
    """

    s, Q = np.ravel(signal), np.ravel(Q)
    ok = np.isfinite(s) & np.isfinite(Q)
    s, Q = s[ok], Q[ok]
    shell = np.floor(Q / width).astype(np.int64)
    order = np.argsort(shell, kind="stable")
    shell, s = shell[order], s[order]
    ids, starts, counts = np.unique(shell, return_index=True, return_counts=True)
    p, d = percentile / 100, 0.05
    q, value, error, n = [], [], [], []
    for i, a, m in zip(ids, starts, counts):
        if m < min_bins:
            continue
        lo, mid, hi = np.percentile(s[a : a + m], [100 * max(p - d, 0), 100 * p, 100 * min(p + d, 1)])
        q.append((i + 0.5) * width)
        value.append(mid)
        error.append(np.sqrt(p * (1 - p) / m) * (hi - lo) / (min(p + d, 1) - max(p - d, 0)))
        n.append(m)
    return np.array(q), np.array(value), np.array(error), np.array(n)


def inject_signal(filename, signal, note, variance=None, attrs=None):
    """
    Write ``signal`` (and optionally ``variance``) into a ``SaveMD`` NeXus file, in place.

    Arrays are in :func:`load` order (h, k, l); the file stores them
    transposed (``axes = D2:D1:D0``). ``note`` and ``attrs`` (e.g. a
    subtracted background curve) are stored as attributes of the
    ``signal`` dataset.
    """

    import h5py

    with h5py.File(filename, "r+") as f:
        g = f["MDHistoWorkspace/data"]
        d = g["signal"]
        if d.shape != np.shape(signal)[::-1]:
            raise ValueError(f"signal shape {np.shape(signal)} does not match the file's {d.shape[::-1]}")
        d[...] = np.asarray(signal).T
        d.attrs["rmc_discord_note"] = note
        for k, v in (attrs or {}).items():
            d.attrs[k] = v
        if variance is not None:
            e = g["errors_squared"]
            e[...] = np.asarray(variance).T
