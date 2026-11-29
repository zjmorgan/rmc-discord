"""
Shared helpers of the synthetic-data generators (``make_*.py``).

* :func:`laue_average`: average a volume over the Laue group of a
  structure, using only the symmetry images that fall on the grid (so any
  grid works, e.g. a hexagonal (h, k) box not closed under 6/mmm);
* :func:`write_volume`: noise, uncertainties, symmetrization, and the
  NeXus file, as reduced data would be.

The uncertainties combine multiplicative noise and the speckle of a finite
set of configurations, relative to the symmetry-averaged (smooth)
intensity. Basing them on each point's own speckled value would weight
points that happen to be low too strongly and bias merged and refined
intensities low.
"""

import numpy as np

from rmc_discord.data.volume import Volume, save
from rmc_discord.pairs.selection import laue_operators


def laue_average(values, axes, structure):
    """
    Average a volume over the Laue group of ``structure``.

    Parameters
    ----------
    values : ndarray, (n0, n1, n2)
        Values on the grid of bin centers ``axes`` (h, k, l; NaN allowed).
    axes : list of ndarray
        Bin centers along h, k, l (uniform, rational steps).
    structure : rmc_discord.pairs.Structure
        Supplies the Laue group.

    Returns
    -------
    mean : ndarray, (n0, n1, n2)
        Mean over the images of each point that lie on the grid.
    count : ndarray of int, (n0, n1, n2)
        Number of images averaged.
    """

    W = laue_operators(structure)
    h = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    start = np.array([a[0] for a in axes])
    step = np.array([a[1] - a[0] for a in axes])
    shape = np.array([len(a) for a in axes])
    flat = values.ravel()
    total = np.zeros(len(h))
    count = np.zeros(len(h), int)
    for w in W:
        hw = h @ w
        index = np.rint((hw - start) / step).astype(int)
        inside = np.all((index >= 0) & (index < shape), axis=1)
        inside &= np.all(np.abs(start + index * step - hw) < 1e-6, axis=1)  # on a grid point
        image = np.ravel_multi_index(index[inside].T, tuple(shape))
        v = flat[image]
        ok = np.isfinite(v)
        rows = np.flatnonzero(inside)[ok]
        total[rows] += v[ok]
        count[rows] += 1
    mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return mean.reshape(values.shape), count.reshape(values.shape)


def write_volume(path, I, axes, structure, n_configurations, rng, noise=0.03, raw=False, bragg=None):
    """
    Save a synthetic diffuse volume as reduced data.

    Parameters
    ----------
    path : path
        Output NeXus file.
    I : ndarray, (n0 * n1 * n2,)
        Exact intensity at the bin centers (mean over configurations).
    axes : list of ndarray
        Bin centers along h, k, l.
    structure : rmc_discord.pairs.Structure
        Supplies the Laue group for the symmetrization.
    n_configurations : int
        Independent configurations averaged (speckle ~ 1 / sqrt(n)).
    rng : numpy.random.Generator
    noise : float
        Relative multiplicative noise.
    raw : bool
        Keep every point independent (no symmetrization).
    bragg : ndarray of bool, optional
        Points to blank (default: integer h, k, l).

    Returns
    -------
    y : ndarray
        The saved signal.
    """

    shape = tuple(len(a) for a in axes)
    h = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if bragg is None:
        bragg = np.all(np.abs(h - np.round(h)) < 1e-9, axis=1)
    smooth, _ = laue_average(I.reshape(shape), axes, structure)
    smooth = smooth.ravel()
    speckle = 1 / np.sqrt(n_configurations)
    y = I * (1 + noise * rng.standard_normal(len(I)))
    var = (noise**2 + speckle**2) * smooth**2 + (1e-3 * np.mean(I)) ** 2
    if not raw:
        y, count = laue_average(y.reshape(shape), axes, structure)
        y, var = y.ravel(), var / np.maximum(count.ravel(), 1)
    y[bragg], var[bragg] = np.nan, np.nan
    steps = [a[1] - a[0] for a in axes]
    edges = [np.linspace(a[0] - s / 2, a[-1] + s / 2, len(a) + 1) for a, s in zip(axes, steps)]
    save(Volume(signal=y.reshape(shape), variance=var.reshape(shape), edges=edges, W=np.eye(3)), path)
    return y
