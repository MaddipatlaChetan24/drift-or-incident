import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from src.attributions import Groups, top_k
from src.detectors import make_detector
from src.faithfulness import deletion_test

ARGS = {"iforest": {}, "conv_ae": {"epochs": 10}}


def data(n=200, L=16, m=5, seed=0):
    return np.random.default_rng(seed).normal(size=(n, L, m)).astype(np.float32)


@pytest.mark.parametrize("name", ARGS)
@pytest.mark.parametrize("sign", [1, -1])
def test_spiked_metric_scores_high_and_ranks_first(name, sign):
    d = make_detector(name, ARGS[name]).fit(data(), seed=0)
    W = data(5, seed=1)
    before = d.score(W)
    for j in range(5):
        W[j, 4:12, j] += sign * 10
    assert (d.score(W) > before).all()
    A = d.attribute(W)
    assert A.shape == (5, 5) and (A.argmax(1) == np.arange(5)).all()
    assert (A[np.arange(5), np.arange(5)] > 0).all()


def test_tree_shap_sign_and_sum_follow_the_score():
    """More anomalous = shorter path = larger summed attribution."""
    d = make_detector("iforest").fit(data(), seed=0)
    W = data(100, seed=1) * np.linspace(0.5, 4, 100)[:, None, None].astype(np.float32)
    assert spearmanr(d.attribute(W).sum(1), d.score(W)).statistic > 0.999


def test_autoencoder_attribution_sums_to_score():
    d = make_detector("conv_ae", ARGS["conv_ae"]).fit(data(), seed=0)
    np.testing.assert_allclose(d.attribute(data(9)).sum(1), d.score(data(9)))


@pytest.mark.parametrize("name", ARGS)
def test_seeded_and_window_independent(name):
    W = data(20, seed=3)
    a, b, c = (make_detector(name, ARGS[name]).fit(data(), seed=s) for s in (0, 0, 1))
    np.testing.assert_array_equal(a.score(W), b.score(W))
    assert not np.array_equal(a.score(W), c.score(W))
    np.testing.assert_allclose(a.score(W)[3:4], a.score(W[3:4]), rtol=1e-4)


@pytest.mark.parametrize("name", ARGS)
@pytest.mark.parametrize("L", [7, 16, 33])
def test_univariate_constant_and_odd_lengths(name, L):
    d = make_detector(name, ARGS[name]).fit(data(60, L, 1), seed=0)
    assert d.attribute(data(3, L, 1)).shape == (3, 1)
    W = data(60, L, 2)
    W[:, :, 1] = 0
    assert np.isfinite(make_detector(name, ARGS[name]).fit(W, seed=0).score(W)).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_device():
    d = make_detector("conv_ae", {"epochs": 2, "device": "mps"}).fit(data(50), seed=0)
    assert np.isfinite(d.score(data(5))).all()


def test_groups_and_top_k():
    g = Groups(["a", "b", "c", "d"], {"a": "s", "b": "s", "c": None, "d": float("nan")})
    assert g.names == ["service:s", "metric:c", "metric:d"]
    assert g.sum(np.array([1.0, 2, 3, 4])).tolist() == [3, 3, 4]
    assert g.top_services(np.ones(4)) == ["s"] and Groups(["a"], {}).top_services(np.ones(1)) == []
    assert top_k(np.array([1.0, 5, 3]), ["a", "b", "c"], 2) == ["b", "c"]


def test_deletion_test():
    d = make_detector("iforest").fit(data(), seed=0)
    x = data(1, seed=1)[0]
    x[:, 2] += 10
    rng = np.random.default_rng(0)
    a = d.attribute(x[None])[0]
    for how in ("background", "mean"):
        one, three, five = deletion_test(d, x, a, data(5), [1, 3, 5], 20, rng, how)
        assert (one["k"], three["k"]) == (1, 3) and one["drop_top"] > one["drop_random"]
        assert one["share_beaten"] > 0.5 and np.isnan(five["drop_top"])   # k = all metrics: nothing to compare
    with pytest.raises(ValueError):
        deletion_test(d, x, a, data(5), [1], 19, rng)
