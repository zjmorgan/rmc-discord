import numpy as np


def spin_statistics(runs, *, variance_of_mean=False):
    """Mean and variance for each orientation bin over its defined runs.

    By default the variance describes the supplied configurations (ddof=0).
    With variance_of_mean, estimate the variance of the independent-run mean.
    An empty bin has no mean, and fewer than two runs cannot estimate its SEM.
    """
    values = np.asarray(runs, dtype=float)
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    total = np.where(valid, values, 0).sum(axis=0)
    mean = np.divide(total, n, out=np.full(n.shape, np.nan), where=n > 0)
    deviations = np.where(valid, values - mean, 0)
    denominator = n * (n - 1) if variance_of_mean else n
    variance = np.divide((deviations**2).sum(axis=0), denominator,
                         out=np.full(n.shape, np.nan), where=denominator > 0)
    return mean, variance
