import numpy as np
import pytest

from rmc_discord.pairs.workflow import ModelSpec, PairModel

from test_workflow import synthetic


@pytest.fixture
def model(tetragonal):
    return PairModel(tetragonal, ModelSpec(r_max=6.0, cluster_distance=1.0, collapse=False))


def test_held_scale_matches_the_refined_one(model):
    obs, c = synthetic(model, np.random.default_rng(0))
    free = model.fit(obs, background="polynomial", degree=1)
    assert free.notes == ()
    for pilot in (None, 200):  # both solver paths: all coefficients, and projected parameters
        held = model.fit(obs, background="polynomial", degree=1, scale=free.refinement.scale, pilot=pilot)
        assert held.refinement.scale == free.refinement.scale and held.refinement.scale_esd == 0
        assert np.allclose(held.refinement.c, free.refinement.c, atol=1e-6)
        assert held.refinement.esd.max() <= free.refinement.esd.max() * (1 + 1e-9)  # s no longer uncertain
        assert np.isclose(held.chi2_train, free.chi2_train, rtol=1e-6) and held.notes == ()


def test_negative_scale_is_reported(model):
    obs, _ = synthetic(model, np.random.default_rng(1), scale=-1.3)
    with pytest.warns(UserWarning, match="negative"):
        fit = model.fit(obs, background="polynomial", degree=1)
    assert fit.refinement.scale < 0 and "flips the sign" in fit.notes[0]
    with pytest.raises(ValueError, match="positive"):
        model.fit(obs, background="polynomial", degree=1, scale=-1.0)
