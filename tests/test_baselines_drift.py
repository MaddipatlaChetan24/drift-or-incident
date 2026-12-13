import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from src.baselines import BASELINES
from src.baselines.drift import ks_pvalues, ks_stat
from tests.test_baselines_policies import make_cal, make_obs, run

DETECTORS = ["adwin_raw", "kswin_raw", "shap_drift"]   # kswin_masked triggers exactly like kswin_raw


def noise(n, m, seed):
    """Stationary windows (n, 20 rows, m) and attributions (n, m); consecutive windows share no rows."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 20, m)), rng.gamma(2.0, size=(n, m))


def shifted(n, m, seed, at):
    X, A = noise(n, m, seed)
    X[at:] += 1.0
    A[at:, : max(1, m // 3)] *= 5.0
    return X, A


def setup(name, seed, n, m, at=None, n_cal=250, **cfg):
    X, A = noise(n, m, seed) if at is None else shifted(n, m, seed, at)
    obs = [make_obs(i, X[i], attribution=A[i]) for i in range(n)]
    p = BASELINES[name](cfg)
    p.calibrate(make_cal(obs[:n_cal], m, seed=seed))
    return p, obs[n_cal:]


@pytest.mark.parametrize("name", DETECTORS)
@pytest.mark.parametrize("m", [1, 4, 30])
@pytest.mark.parametrize("seed", range(4))
def test_fires_soon_after_shift(name, m, seed):
    if name == "shap_drift" and m == 1:
        pytest.skip("the attribution share of a single metric is always 1")
    p, stream = setup(name, seed, 700, m, at=450)
    out = run(p, stream)
    hits = [o.idx for o, d in zip(stream, out) if d.retrain and o.idx >= 450]
    assert hits and hits[0] < 600
    d = next(d for o, d in zip(stream, out) if d.retrain and o.idx >= 450)
    assert d.retrain_from >= 400   # trained on (nearly) post-change data only


@pytest.mark.parametrize("name", DETECTORS)
@pytest.mark.parametrize("m", [4, 30])
def test_quiet_on_stationary_noise(name, m):
    """Retrains per 1000 stationary, independent windows over 10 seeds."""
    total = windows = 0
    for seed in range(10):
        p, stream = setup(name, seed, 1250, m)
        total += sum(d.retrain for d in run(p, stream))
        windows += len(stream)
    rate = 1000 * total / windows
    print(f"\nFALSE-RATE {name} m={m}: {total} retrains in {windows} windows = {rate:.2f}/1000")
    assert rate <= 1.0


@pytest.mark.parametrize("name", ["adwin_raw", "kswin_raw"])
def test_correction_for_many_metrics(name):
    """Untuned defaults with 60 metrics must not fire more often than the per-metric level suggests."""
    total = 0
    for seed in range(5):
        p, stream = setup(name, seed, 750, 60, tune=False)
        total += sum(d.retrain for d in run(p, stream))
    print(f"\nUNTUNED {name} m=60: {total} retrains in 2500 windows")
    assert total <= 5


def test_raw_detectors_see_each_row_once():
    rows = np.arange(104.0)[:, None]
    obs = []
    for i in range(10):                      # 32 rows, stride 8
        o = make_obs(i, rows[8 * i: 8 * i + 32])
        o.t_start, o.t_end = (pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=8 * i + k) for k in (0, 31))
        obs.append(o)
    p = BASELINES["kswin_raw"]({})
    assert [p.value(o)[0] for o in obs] == [15.5] + [rows[8 * i + 24: 8 * i + 32].mean() for i in range(1, 10)]


@pytest.mark.parametrize("name", DETECTORS)
def test_quiet_on_overlapping_windows(name):
    """Harness defaults: 32-row windows every 8 rows of white noise."""
    total = 0
    for seed in range(10):
        rows = np.random.default_rng(seed).normal(size=(8 * 1250 + 32, 6))
        obs = []
        for i in range(1250):
            x = rows[8 * i: 8 * i + 32]
            o = make_obs(i, x, attribution=np.abs(x).mean(0))
            o.t_start, o.t_end = (pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=8 * i + k) for k in (0, 31))
            obs.append(o)
        p = BASELINES[name]({})
        p.calibrate(make_cal(obs[:250], 6, seed=seed))
        total += sum(d.retrain for d in run(p, obs[250:]))
    print(f"\nFALSE-RATE overlapping {name}: {total} retrains in 10000 windows")
    assert total <= 10


def test_single_metric_shap_is_silent():
    p, stream = setup("shap_drift", 0, 700, 1, at=450)
    assert not any(d.retrain for d in run(p, stream))


@pytest.mark.parametrize("name", DETECTORS)
def test_same_budget_and_tuning_log(name):
    p, _ = setup(name, 0, 250, 30)
    assert len(p.tuning) == 12
    assert p.chosen in [{k: t[k] for k in p.grid} for t in p.tuning]


@pytest.mark.parametrize("name", DETECTORS)
def test_tuning_prefers_caught_calibration_drift(name):
    X, A = shifted(250, 6, 1, at=150)
    obs = [make_obs(i, X[i], attribution=A[i]) for i in range(250)]
    mask = np.zeros(250, bool)
    mask[150:] = True
    p = BASELINES[name]({})
    p.calibrate(make_cal(obs, 6, drift=mask))
    assert max(t["hits"] for t in p.tuning) == 1
    chosen = next(t for t in p.tuning if {k: t[k] for k in p.grid} == p.chosen)
    assert chosen["hits"] == 1


@pytest.mark.parametrize("name", DETECTORS)
def test_tuning_uses_the_pool(name):
    """Another entity's calibration period, with another number of metrics, contributes drift to catch."""
    X, A = noise(250, 6, 1)
    own = make_cal([make_obs(i, X[i], attribution=A[i]) for i in range(250)], 6)
    Xo, Ao = shifted(250, 4, 2, at=150)
    mask = np.arange(250) >= 150
    own.pool = [make_cal([make_obs(i, Xo[i], attribution=Ao[i]) for i in range(250)], 4, drift=mask),
                make_cal([], 4)]
    p = BASELINES[name]({})
    p.calibrate(own)
    assert max(t["hits"] for t in p.tuning) == 1 and len(p.tuning) <= 12
    assert p.m == 6
    p.on_window(make_obs(250, X[0], attribution=A[0]))


@pytest.mark.parametrize("name", DETECTORS)
@pytest.mark.parametrize("n_cal", [12, 40])
def test_short_calibration(name, n_cal):
    p, stream = setup(name, 0, 400, 4, at=200, n_cal=n_cal)
    run(p, stream)


@pytest.mark.parametrize("name", DETECTORS)
def test_refit_clears_history(name):
    """After a refit, decisions must not depend on anything seen before it."""
    later = None
    for seed in (0, 1):                      # different past, same future
        p, stream = setup(name, seed, 420, 6, tune=False)
        X, A = shifted(400, 6, 9, at=250)
        for o in stream:
            p.on_window(o)
        p.on_retrained(stream[-1].idx)
        if name == "shap_drift":
            assert p.bank.ref == [] and p.bank.recent == [] and p.bank.limit is None
        if name == "kswin_raw":
            for j, g in enumerate(np.random.SeedSequence(0).spawn(6)):
                p.bank.rngs[j] = np.random.default_rng(g)   # compare the data history, not the draws
        out = [p.on_window(make_obs(1000 + i, X[i], attribution=A[i])) for i in range(400)]
        assert any(d.retrain for d in out)
        assert later is None or out == later
        later = out


def test_kswin_repeatable_and_seeded_per_metric():
    from src.baselines.drift import KswinBank
    runs = []
    for _ in range(2):
        p, stream = setup("kswin_raw", 3, 700, 6, at=450)
        runs.append(run(p, stream))
    assert runs[0] == runs[1]
    assert any(d.retrain for d in runs[0])
    cfg = {"vote": 0.0, "alpha": 0.005, "window_size": 100, "stat_size": 30}
    draws = lambda seed: [tuple(g.choice(70, 30, replace=False)) for g in KswinBank(6, cfg, seed).rngs]
    assert draws(0) == draws(0)
    assert len(set(draws(0))) == 6      # distinct per metric
    assert draws(0) != draws(1)         # derived from Calibration.seed


@pytest.mark.parametrize("r", [10, 30])
def test_ks_matches_scipy(r):
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(r, 40)), rng.normal(0.6, size=(r, 40))
    A[:, 20:], B[:, 20:] = A[:, 20:].round(0), B[:, 20:].round(0)   # ties
    D = ks_stat(A, B)
    p = ks_pvalues(r)[np.rint(D * r).astype(int)]
    for j in range(40):
        ref = ks_2samp(A[:, j], B[:, j], method="exact")
        assert D[j] == pytest.approx(ref.statistic)
        assert p[j] == pytest.approx(ref.pvalue, rel=1e-6)
