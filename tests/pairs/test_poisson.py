"""Poisson likelihood, counts and exposure, and fixed (percentile) backgrounds."""

import numpy as np
import pytest

from rmc_discord.data.volume import Volume, poisson_counts
from rmc_discord.pairs.constraints import stack_parameterizations
from rmc_discord.pairs.normal import accumulate, accumulate_poisson, poisson_deviance
from rmc_discord.pairs.sampling import Observations, from_volume, percentile_background
from rmc_discord.pairs.workflow import ModelSpec, PairModel


def counts_data(model, rng, mean_counts, m=4000, scale=1.3, floor=0.5):
    """Poisson counts N ~ Poisson(E (scale A c + b)) with a fixed positive background b."""
    par = stack_parameterizations(*[b.parameterization for b in model.blocks])
    c = par.c0 + par.N @ (0.05 * rng.normal(size=par.n_free))
    h = rng.uniform(-4, 4, (m, 3))
    w = np.full(3, 0.05)
    A = model.design(h, w, np.eye(3))
    signal = scale * A @ c
    level = max(0.0, -signal.min()) / 0.9 + floor * np.abs(signal).mean()

    def offset(hh):
        return level * (1 + 0.1 * np.cos(np.linalg.norm(hh, axis=1)))

    mu = signal + offset(h)
    assert mu.min() > 0
    E = mean_counts / mu.mean() * rng.uniform(0.5, 1.5, m)
    N = rng.poisson(E * mu).astype(float)
    y = N / E
    sigma = np.sqrt(np.maximum(N, 1)) / E
    held = rng.random(m) < 0.2
    obs = Observations(h, y, sigma, np.zeros((m, 3), int), np.ones(m, int), w, np.eye(3), held, {}, N, E)
    return obs, c, offset


@pytest.fixture
def model(tetragonal):
    return PairModel(tetragonal, ModelSpec(r_max=5.0, cluster_distance=1.0, collapse=False))


def test_first_poisson_pass_is_the_gaussian_one(model):
    obs, _, _ = counts_data(model, np.random.default_rng(0), 20.0, m=500)

    def design(h):
        return model.design(h, obs.widths, obs.projection)

    g, gt = accumulate(design, obs.h, obs.y, obs.sigma, split=obs.held)
    p, pt, stats = accumulate_poisson(design, obs.h, obs.counts, obs.exposure, split=obs.held)
    assert stats is None
    assert np.allclose(p.G, g.G) and np.allclose(p.g, g.g) and np.allclose(pt.G, gt.G)


def test_deviance():
    assert np.allclose(poisson_deviance([0, 2, 5], [0.5, 2, 4]), [1.0, 0.0, 2 * (5 * np.log(5 / 4) - 1)])


def test_high_counts_poisson_matches_gaussian(model):
    obs, c, offset = counts_data(model, np.random.default_rng(1), 1e4)
    gauss = model.fit(obs, background=None, offset=offset)
    pois = model.fit(obs, background=None, offset=offset, likelihood="poisson")
    assert pois.likelihood == "poisson" and pois.stats["converged"] and pois.stats["passes"] <= 6
    r, rg = pois.refinement, gauss.refinement
    # the Gaussian fit is low by ~1 count in 1e4 per observation: a fraction of an esd here
    assert abs(r.scale - rg.scale) < r.scale_esd
    free = r.free
    assert np.all(np.abs(r.c - rg.c)[free] < 0.5 * r.esd[free] + 1e-12)
    assert np.allclose(r.esd[free], rg.esd[free], rtol=0.05)
    assert 0.8 < pois.chi2_train < 1.2 and 0.7 < pois.chi2_test < 1.3


def test_low_counts_gaussian_biased_poisson_not(model):
    # ~3 counts per observation: weighting by the observed counts favours low fluctuations
    obs, c, offset = counts_data(model, np.random.default_rng(2), 3.0, m=40000)
    gauss = model.fit(obs, background=None, offset=offset)
    pois = model.fit(obs, background=None, offset=offset, likelihood="poisson")
    r = pois.refinement
    assert pois.stats["converged"]
    assert abs(r.scale - 1.3) < 3 * r.scale_esd
    assert gauss.refinement.scale < 1.3 - 5 * gauss.refinement.scale_esd
    free = r.free
    z = (r.c - c)[free] / r.esd[free]
    assert np.sqrt(np.mean(z**2)) < 1.5  # esds from the Fisher information are calibrated
    assert 0.9 < pois.chi2_train < 1.1


def test_offset_is_in_the_model(model):
    obs, c, offset = counts_data(model, np.random.default_rng(3), 1e4, m=1500)
    fit = model.fit(obs, background="polynomial", degree=1, offset=offset)
    b = offset(obs.h)
    sub = Observations(obs.h, obs.y - b, obs.sigma, obs.index, obs.count, obs.widths, obs.projection, obs.held)
    ref = model.fit(sub, background="polynomial", degree=1)
    assert np.allclose(fit.refinement.c, ref.refinement.c)  # Gaussian weights: same as subtracting
    assert fit.refinement.background[-1] == 1.0 and fit.background(obs.h[:3]).shape == (3, 3)
    pred = model.predict(fit, obs.h[:5], obs.widths, obs.projection)
    assert np.allclose(pred, model.predict(ref, obs.h[:5], obs.widths, obs.projection) + b[:5])


def test_poisson_needs_counts(model):
    obs, _, _ = counts_data(model, np.random.default_rng(4), 10.0, m=100)
    plain = Observations(obs.h, obs.y, obs.sigma, obs.index, obs.count, obs.widths, obs.projection, obs.held)
    with pytest.raises(ValueError, match="counts and exposure"):
        model.fit(plain, likelihood="poisson")


def grid(n=12, span=3.0):
    e = np.linspace(-span, span, n + 1)
    return [e, e, e]


def test_poisson_counts_round_trip():
    rng = np.random.default_rng(5)
    shape = (12, 12, 12)
    E = rng.uniform(0.5, 3, shape)
    N = rng.poisson(4 * E).astype(float)
    v = Volume(N / E, np.maximum(N, 1) / E**2, grid(), np.eye(3))
    v.signal[0, 0, 0] = np.nan
    n, e = poisson_counts(v)
    ok = np.isfinite(v.signal)
    assert np.array_equal(n[ok], N[ok]) and np.allclose(e[ok], E[ok]) and np.isnan(n[0, 0, 0])
    with pytest.raises(ValueError, match="Poisson errors"):
        poisson_counts(Volume(v.signal, 1.1 * v.variance, v.edges, v.W))


def test_from_volume_keeps_and_merges_counts(tetragonal):
    rng = np.random.default_rng(6)
    shape = (12, 12, 12)
    E = rng.uniform(0.5, 3, shape)
    N = rng.poisson(4 * E).astype(float)
    v = Volume(N / E, np.maximum(N, 1) / E**2, grid(), np.eye(3))
    plain = from_volume(v, tetragonal, bragg_radius=0.0, merge=None, held_out=0.0, counts="infer")
    assert plain.poisson and np.allclose(plain.y, plain.counts / plain.exposure)
    merged = from_volume(v, tetragonal, bragg_radius=0.0, merge="mean", held_out=0.0, counts=N, exposure=E)
    assert merged.counts.sum() == N.sum() and np.isclose(merged.exposure.sum(), E.sum())
    assert len(merged) < len(plain) and merged.select(np.arange(3)).counts.shape == (3,)


def test_percentile_background(tetragonal):
    # a flat floor of 2 plus sparse strong diffuse: a low percentile recovers the floor once the bins
    # are coarse enough; at ~10 counts per bin it sits ~1 sigma below it (the counting noise)
    rng = np.random.default_rng(7)
    shape = (40, 40, 40)
    edges = [np.linspace(-4, 4, 41)] * 3
    mu = 2.0 + np.where(rng.random(shape) < 0.1, 20.0, 0.0)
    for rate, coarsen, low, high in [(5.0, 1, 1.2, 1.6), (50.0, 2, 1.85, 2.05)]:
        E = np.full(shape, rate)
        N = rng.poisson(E * mu).astype(float)
        v = Volume(N / E, np.maximum(N, 1) / E**2, edges, np.eye(3))
        b, (q, value, error) = percentile_background(v, tetragonal, percentile=15, width=0.5, coarsen=coarsen,
                                                     counts="infer", min_bins=100)
        assert np.all((value > low) & (value < high)), (rate, coarsen, value)
    h = np.array([[1.0, 1.0, 1.0]])
    assert np.allclose(b(h), np.interp(np.linalg.norm(tetragonal.Q(h), axis=1), q, value))


def test_profile_background_maximizes_likelihood():
    from rmc_discord.pairs.normal import profile_background

    rng = np.random.default_rng(8)
    grid_ = np.linspace(1e-6, 5, 500001)
    for _ in range(5):
        mu, E, Eb, t = rng.uniform(0.1, 1), rng.uniform(1, 20), rng.uniform(1, 20), rng.uniform(0.3, 1.5)
        N, Nb = rng.poisson(10), rng.poisson(5)
        beta = profile_background(mu, N, E, Nb, Eb, t)
        ll = N * np.log(E * (mu + t * grid_)) - E * (mu + t * grid_) + Nb * np.log(Eb * grid_) - Eb * grid_
        assert abs(beta - grid_[ll.argmax()]) < 2e-5
    assert profile_background(0.5, 0, 1.0, 0, 1.0, 1.0) == 0.0  # no counts at all
    assert np.isclose(profile_background(0.5, 3, 1.0, 0, 1.0, 1.0), 1.0)  # excess over the model, none in the run
    assert np.isclose(profile_background(0.5, 30, 10.0, 4000, 1e4, 1.0), 0.4, rtol=1e-2)  # long run: ~N_b / E_b


def measured_background_data(model, rng, ratio, m=30000, mean_counts=10.0, t=0.8):
    """Sample counts with a background of rate beta, measured over ``ratio`` times the sample's exposure."""
    par = stack_parameterizations(*[b.parameterization for b in model.blocks])
    c = par.c0 + par.N @ (0.05 * rng.normal(size=par.n_free))
    h = rng.uniform(-4, 4, (m, 3))
    w = np.full(3, 0.05)
    signal = 1.3 * model.design(h, w, np.eye(3)) @ c
    floor = max(0.0, -signal.min()) / 0.9 + 0.2 * np.abs(signal).mean()  # a fixed offset keeping the model positive
    beta = (signal + floor).mean() * (1 + 0.3 * np.cos(np.linalg.norm(h, axis=1)))
    E = mean_counts / (signal + floor + t * beta).mean() * rng.uniform(0.7, 1.3, m)
    Eb = ratio * E
    N = rng.poisson(E * (signal + floor + t * beta)).astype(float)
    Nb = rng.poisson(Eb * beta).astype(float)
    y = N / E - t * Nb / Eb
    sigma = np.sqrt(np.maximum(N, 1) / E**2 + t * t * np.maximum(Nb, 1) / Eb**2)
    held = rng.random(m) < 0.2

    def observations(**kw):
        return Observations(h, y, sigma, np.zeros((m, 3), int), np.ones(m, int), w, np.eye(3), held, {}, **kw)

    return observations, dict(N=N, E=E, Nb=Nb, Eb=Eb, t=t), np.full(m, floor)


@pytest.mark.parametrize("ratio", [1.0, 50.0])
def test_measured_background_profiled(model, ratio):
    # profiled background: unbiased whether the background run is as long as the sample's or much longer;
    # the plug-in (N_b / E_b as a fixed offset) is right only for the long run
    observations, d, floor = measured_background_data(model, np.random.default_rng(1), ratio)
    profiled = model.fit(observations(counts=d["N"], exposure=d["E"], background_counts=d["Nb"],
                                      background_exposure=d["Eb"], background_scale=d["t"]),
                         background=None, offset=floor, likelihood="poisson")
    plugin = model.fit(observations(counts=d["N"], exposure=d["E"]), background=None,
                       offset=floor + d["t"] * d["Nb"] / d["Eb"], likelihood="poisson")
    r = profiled.refinement
    assert profiled.stats["converged"] and abs(r.scale - 1.3) < 3 * r.scale_esd
    assert 0.9 < profiled.chi2_train < 1.1 and 0.85 < profiled.chi2_test < 1.15
    p = plugin.refinement
    if ratio == 1.0:
        assert abs(p.scale - 1.3) > 5 * p.scale_esd and plugin.chi2_train > 1.2
    else:
        assert abs(p.scale - r.scale) < r.scale_esd and abs(plugin.chi2_train - profiled.chi2_train) < 0.05


def test_from_volume_keeps_background_counts(tetragonal):
    rng = np.random.default_rng(9)
    shape = (12, 12, 12)
    E, Eb = rng.uniform(0.5, 3, shape), rng.uniform(0.5, 3, shape)
    N, Nb = rng.poisson(4 * E).astype(float), rng.poisson(1 * Eb).astype(float)
    v = Volume(N / E - 0.5 * Nb / Eb, np.maximum(N, 1) / E**2 + 0.25 * np.maximum(Nb, 1) / Eb**2, grid(), np.eye(3))
    obs = from_volume(v, tetragonal, bragg_radius=0.0, merge="mean", held_out=0.1, counts=N, exposure=E,
                      background_counts=Nb, background_exposure=Eb, background_scale=0.5)
    assert obs.measured_background and obs.background_scale == 0.5
    assert obs.background_counts.sum() == Nb.sum() and np.isclose(obs.background_exposure.sum(), Eb.sum())
    sub = obs.select(np.arange(4))
    assert sub.background_counts.shape == (4,) and sub.background_scale == 0.5
    with pytest.raises(ValueError, match="sample's counts"):
        from_volume(v, tetragonal, background_counts=Nb, background_exposure=Eb)


def test_poisson_fit_on_projected_equations(model):
    # more training rows than the pilot: the passes use the free-parameter equations
    obs, c, offset = counts_data(model, np.random.default_rng(10), 30.0, m=3000)
    n_train = int((~obs.held).sum())
    full = model.fit(obs, background=None, offset=offset, likelihood="poisson", pilot=None)
    fast = model.fit(obs, background=None, offset=offset, likelihood="poisson", pilot=n_train - 1)
    assert fast.refinement.params is not None and fast.stats["converged"]
    assert np.isclose(fast.refinement.scale, full.refinement.scale, rtol=1e-6)
    assert np.isclose(fast.chi2_test, full.chi2_test, rtol=1e-6)
