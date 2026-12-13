import numpy as np
import pandas as pd
import pytest

from src.baselines import BASELINES
from src.interfaces import Calibration, Decision, WindowObs

T0 = pd.Timestamp("2024-01-01")
NAMES = ["no_retrain", "periodic", "adwin_raw", "kswin_raw", "shap_drift", "every_alarm",
         "recalibrate_only", "k_alarms", "k_window_page", "kswin_masked", "periodic_masked"]
NEVER_REFIT = ["no_retrain", "recalibrate_only", "k_window_page"]
MASKED = ["kswin_masked", "periodic_masked"]


def make_obs(idx, x, alarm=False, attribution=None, minutes=20):
    return WindowObs(
        idx=idx, t_start=T0 + pd.Timedelta(minutes=minutes * idx),
        t_end=T0 + pd.Timedelta(minutes=minutes * (idx + 1)), x=x,
        score=2.0 if alarm else 0.0, threshold=1.0, is_alarm=alarm,
        attribution=np.ones(x.shape[1]) if attribution is None else attribution,
        changes=pd.DataFrame(columns=["entity", "change_id", "start", "end", "change_type"]))


def make_cal(obs, m, drift=None, seed=0):
    n = len(obs)
    return Calibration(obs=obs, incident_mask=np.zeros(n, bool),
                       drift_mask=np.zeros(n, bool) if drift is None else drift,
                       metrics=[f"m{i}" for i in range(m)], services={}, seed=seed)


def run(policy, stream):
    """Minimal harness: refits (nominally) whenever asked."""
    out = []
    for o in stream:
        d = policy.on_window(o)
        if d.retrain:
            policy.on_retrained(o.idx)
        out.append(d)
    return out


def stream(n=600, m=5, seed=0, start=200):
    rng = np.random.default_rng(seed)
    X, A = rng.normal(size=(n, 20, m)), rng.gamma(2.0, size=(n, m))
    X[n // 2:] += 1.5
    A[n // 2:, :2] *= 5
    alarm = rng.random(n) < 0.05
    return [make_obs(start + i, X[i], bool(alarm[i]), A[i]) for i in range(n)]


def fresh(name, obs, n_cal=200, **cfg):
    p = BASELINES[name](cfg)
    p.calibrate(make_cal(obs[:n_cal], obs[0].x.shape[1]))
    return p


def test_registry():
    assert list(sorted(BASELINES)) == sorted(NAMES)
    assert all(BASELINES[n].name == n for n in NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_decisions_ignore_the_future(name):
    obs = stream()
    other = stream(seed=1)
    cut = 400
    a = run(fresh(name, obs), obs[200:])
    b = run(fresh(name, obs), obs[200:cut] + other[cut:])
    assert a[: cut - 200] == b[: cut - 200]
    c = run(fresh(name, obs), obs[200:cut])
    assert a[: cut - 200] == c


@pytest.mark.parametrize("name", NAMES)
def test_decisions_are_valid(name):
    obs = stream(start=300)
    for o, d in zip(obs[200:], run(fresh(name, obs), obs[200:])):
        assert isinstance(d, Decision) and (d.exclude == set() or name in MASKED)
        assert (d.retrain_from is not None) == (d.retrain or d.recalibrate)
        if d.retrain_from is not None:
            assert 0 <= d.retrain_from <= o.idx
        if o.is_alarm and name != "k_window_page":
            assert len(d.top_metrics) == 3 and d.verdict != "none"
            assert d.top_metrics[0] == f"m{int(np.argmax(o.attribution))}"


@pytest.mark.parametrize("name", NAMES)
def test_deterministic_and_inputs_untouched(name):
    obs = stream()
    before = [o.x.copy() for o in obs]
    assert run(fresh(name, obs), obs[200:]) == run(fresh(name, obs), obs[200:])
    assert all(np.array_equal(o.x, x) for o, x in zip(obs, before))


@pytest.mark.parametrize("name", NAMES)
def test_survives_nan_and_harness_that_does_not_refit(name):
    obs = stream()
    for o in obs[250:260]:
        o.x[:, 0] = np.nan
        o.attribution[0] = np.nan
    p = fresh(name, obs)
    for o in obs[200:]:
        p.on_window(o)          # on_retrained never called


@pytest.mark.parametrize("name", [n for n in NAMES if n != "k_window_page"])
def test_every_alarm_window_pages(name):
    """page=None means "same as is_alarm": no baseline may suppress a page, even with verdict drift."""
    obs = stream()
    out = run(fresh(name, obs), obs[200:])
    assert any(o.is_alarm for o in obs[200:])
    assert all(d.page is None for d in out)
    assert not getattr(BASELINES[name], "gates_alerts", False)


@pytest.mark.parametrize("name", NAMES)
def test_p_drift_only_where_there_is_a_score(name):
    obs = stream()
    scores = [d.p_drift for d in run(fresh(name, obs), obs[200:])]
    if name in ("kswin_raw", "kswin_masked", "shap_drift"):
        assert len({s for s in scores if s is not None}) > 10
    else:
        assert set(scores) == {None}


@pytest.mark.parametrize("name", NEVER_REFIT)
def test_no_retrain_never_retrains(name):
    obs = stream()
    for o in obs:
        o.is_alarm = True
    assert not any(d.retrain for d in run(fresh(name, obs), obs[200:]))


def test_every_alarm_retrains_exactly_on_alarms():
    obs = stream()
    out = run(fresh("every_alarm", obs), obs[200:])
    assert [d.retrain for d in out] == [o.is_alarm for o in obs[200:]]


def test_min_gap_limits_every_alarm():
    obs = stream()
    for o in obs:
        o.is_alarm = True
    out = run(fresh("every_alarm", obs, min_gap=10), obs[200:])
    at = [i for i, d in enumerate(out) if d.retrain]
    assert at and set(np.diff(at)) == {10}


def test_periodic_retrains_daily():
    obs = stream()                              # 20-minute windows: 72 a day
    out = run(fresh("periodic", obs), obs[200:])
    at = [i for i, d in enumerate(out) if d.retrain]
    assert at[0] == 71 and set(np.diff(at)) == {72}


def test_periodic_uses_calibration_length_when_shorter_than_a_day():
    obs = stream()
    out = run(fresh("periodic", obs, n_cal=30), obs[30:])
    at = [i for i, d in enumerate(out) if d.retrain]
    assert at[0] == 29 and set(np.diff(at)) == {30}


def test_sliding_buffer_has_training_length():
    obs = stream(start=300)                     # training = windows 0..299
    p = fresh("every_alarm", obs)
    obs[250].is_alarm = True
    d = p.on_window(obs[250])
    assert d.retrain_from == obs[250].idx - 300 + 1


# ---------- alarm runs ----------
def alarms_at(obs, *spans):
    for o in obs:
        o.is_alarm = any(a <= o.idx < b for a, b in spans)
    return obs


def test_default_run_length_is_the_configured_decision_delay():
    import yaml
    with open("configs/detectors.yaml") as f:
        delay = yaml.safe_load(f)["episodes"]["decision_delay"]
    for name in ("k_alarms", "k_window_page", *MASKED):
        assert BASELINES[name]({}).cfg["decision_delay"] == delay


def test_recalibrate_only_follows_the_periodic_schedule():
    obs = stream()
    a = run(fresh("recalibrate_only", obs), obs[200:])
    b = run(fresh("periodic", obs), obs[200:])
    assert any(d.recalibrate for d in a)
    assert [d.recalibrate for d in a] == [d.retrain for d in b]
    assert [d.retrain_from for d in a] == [d.retrain_from for d in b]
    assert not any(d.recalibrate for n in NAMES if n != "recalibrate_only" for d in run(fresh(n, obs), obs[200:]))


def test_k_alarms_needs_k_consecutive_alarms():
    obs = alarms_at(stream(start=0), (300, 303), (304, 307), (400, 440))
    out = run(fresh("k_alarms", obs, decision_delay=4), obs[200:])
    fired = [(o.idx, d.retrain_from) for o, d in zip(obs[200:], out) if d.retrain]
    assert fired[0] == (403, 400)
    assert fired[1] == (407, 404)        # the minimal harness refits at once, then the count restarts
    assert [d.verdict for d in out[200:204]] == ["incident"] * 3 + ["drift"]


def test_k_alarms_asks_once_while_the_harness_waits():
    obs = alarms_at(stream(start=0), (300, 400))
    p = fresh("k_alarms", obs, decision_delay=4)
    assert sum(p.on_window(o).retrain for o in obs[200:]) == 1


def test_k_window_page_waits_for_k_alarms():
    obs = alarms_at(stream(start=0), (300, 303), (400, 410))
    out = run(fresh("k_window_page", obs, decision_delay=4), obs[200:])
    assert [o.idx for o, d in zip(obs[200:], out) if d.page] == list(range(403, 410))
    assert all(d.page is not None for d in out)


# ---------- masking ----------
def overlapping(n=600, **kw):
    """32-minute windows every 8 minutes: each shares rows with three neighbours either side."""
    obs = stream(n=n, start=0, **kw)
    for o in obs:
        o.t_start, o.t_end = (T0 + pd.Timedelta(minutes=8 * o.idx + k) for k in (0, 31))
    return obs


def masked_after(obs, until):
    p = fresh("periodic_masked", obs, decision_delay=6)
    for o in obs[200:until]:
        p._track(o)
    return p.masked


def test_short_run_is_masked_with_its_neighbours():
    assert masked_after(alarms_at(overlapping(), (300, 303)), 400) == set(range(297, 306))


def test_long_run_is_unmasked():
    obs = alarms_at(overlapping(), (300, 330))
    assert masked_after(obs, 305) == set(range(297, 305))     # undecided
    assert masked_after(obs, 306) == masked_after(obs, 400) == set()


def test_long_run_does_not_unmask_an_earlier_short_run():
    obs = alarms_at(overlapping(), (300, 302), (304, 330))
    assert masked_after(obs, 400) == set(range(297, 305))


def test_calibration_alarms_are_masked_too():
    assert masked_after(alarms_at(overlapping(), (100, 102)), 400) == set(range(97, 105))


@pytest.mark.parametrize("name", MASKED)
def test_masks_reported_from_request_until_refit(name):
    obs = alarms_at(overlapping(), (310, 312), (520, 522))
    p = fresh(name, obs)
    asked = False
    for o in obs[200:]:
        d = p.on_window(o)                     # the harness never gets round to refitting
        asked |= d.retrain
        assert d.exclude == ({i for i in p.masked if i >= p.request} if asked else set())
        assert all(i <= o.idx for i in d.exclude)
    assert asked and {520, 521} <= d.exclude
    p.on_retrained(obs[-1].idx)
    assert p.request is None


@pytest.mark.parametrize("name, plain", [("kswin_masked", "kswin_raw"), ("periodic_masked", "periodic")])
def test_masking_changes_nothing_else(name, plain):
    obs = stream()
    a, b = run(fresh(name, obs), obs[200:]), run(fresh(plain, obs), obs[200:])
    for d in a:
        d.exclude = set()
    assert a == b


@pytest.mark.parametrize("name", NAMES)
def test_labels_are_used_for_tuning_only(name):
    """Masks, pages and triggers come from the detector's own output: incident labels change nothing."""
    obs = stream()
    m = obs[0].x.shape[1]
    out = []
    for flag in (False, True):
        p = BASELINES[name]({})
        cal = make_cal(obs[:200], m)
        cal.incident_mask[:] = flag
        p.calibrate(cal)
        out.append(run(p, obs[200:]))
    assert out[0] == out[1]
