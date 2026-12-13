import numpy as np
import pandas as pd
import pytest

from src.adapt import ADIG, DEFAULTS, GATES, GRID, ADIGNoChange, DurationGate, RawSig
from src.gate import Gate
from src.signature import FEATURES, EpisodeTracker, SignatureExtractor, pairwise_agreement
from tests.conftest import make_calibration, make_obs

CFG = {**DEFAULTS}


# ---------- episodes ----------
def test_episode_merge_rule():
    t = EpisodeTracker(gap=3)
    pattern = [1, 0, 0, 1, 0, 0, 0, 1]
    out = [t.update(make_obs(i, [0.0], alarm=bool(a))) for i, a in enumerate(pattern)]
    assert all(e is out[0] for e in out[:7]) and out[0].closed   # two quiet windows merge, three close
    assert (out[0].n_alarms, out[0].last_alarm) == (2, 3) and out[7].onset == 7


# ---------- signature ----------
def run_episode(extract, attribution, x, n=3, first=200, changes=None):
    t = EpisodeTracker(gap=3)
    for i in range(first, first + n):
        obs = make_obs(i, attribution, x, alarm=True, changes=changes)
        ep = t.update(obs)
        extract.observe(obs, ep)
    return extract(ep, obs)


def extractor(m=4, services=None):
    cal = make_calibration(m=m, services=services)
    e = SignatureExtractor(cal, CFG)
    for o in cal.obs:
        e.observe(o, None)
    return e


def test_spread_and_coherence():
    e = extractor()
    s = run_episode(e, [50] * 4, [3, 3, 3, 3])
    assert s["spread"] == 1 and s["coherence"] == 1
    s = run_episode(e, [50] * 4, [3, 3, -3, -3])
    assert s["coherence"] == pytest.approx(-1 / 3)
    s = run_episode(e, [50, 0, 0, 0], [3, 0, 0, 0])
    assert s["spread"] == 0.25 and np.isnan(s["coherence"])   # one shifted group has no coherence


def test_coherence_direction_comes_from_the_values_not_the_attribution():
    e = extractor()
    up, mixed = (run_episode(e, [50] * 4, x)["coherence"] for x in ([3] * 4, [3, -3, 3, -3]))
    assert up > mixed


def test_spread_counts_services():
    e = extractor(services={"m0": "a", "m1": "a", "m2": "b", "m3": "b"})
    assert run_episode(e, [50, 50, 0, 0], [3, 3, 0, 0])["spread"] == 0.5


def test_univariate_is_undefined_not_zero():
    s = run_episode(extractor(m=1), [50], [3])
    assert np.isnan(s["spread"]) and np.isnan(s["coherence"])
    assert s["persistence"] == 3


def test_change_alignment():
    e = extractor()
    onset = make_obs(200, [0.0]).t_start
    change = lambda at: pd.DataFrame({"start": [at], "end": [pd.NaT]})
    align = lambda c: run_episode(e, [50] * 4, [3] * 4, changes=c)["change_alignment"]
    assert np.isnan(align(None))                                  # no documented change: undefined
    assert align(change(onset - pd.Timedelta("5min"))) == 1
    assert align(change(onset - pd.Timedelta("5h"))) == 0         # long ago


def test_persistence_counts_only_windows_seen_so_far():
    assert run_episode(extractor(), [50] * 4, [3] * 4, n=2)["persistence"] == 2


def test_kswin_is_seeded_undefined_until_full_and_cleared_on_refit():
    e = extractor()
    assert e.kswin.seed == 0
    e.kswin.update(0.0)
    assert len(e.kswin.window) > 0
    e.retrained([])
    assert len(e.kswin.window) == 0 and e.last_kswin == -1
    assert np.isnan(run_episode(e, [50] * 4, [3] * 4)["kswin"])


def test_levels_are_refreshed_from_quiet_windows_after_a_refit():
    e = extractor()
    before = e.levels, e.ref
    e.retrained([])
    spread = lambda: e.spread_coherence([make_obs(300, [50] * 4, alarm=True)])[0]
    rng = np.random.default_rng(1)
    quiet = [make_obs(i, 100 + rng.normal(size=4)) for i in range(200, 200 + CFG["refresh_windows"])]
    for o in quiet[:-1]:
        e.observe(o, None)
    e.observe(make_obs(229, [1e6] * 4, alarm=True), EpisodeTracker(3).update(make_obs(229, [1e6] * 4, alarm=True)))
    assert np.isnan(spread())                       # undefined until enough quiet windows were seen
    e.observe(quiet[-1], None)
    assert spread() == 0 and e.ref.max() < 200      # 50 is low for the new detector; alarms are left out


def test_rawsig_is_the_same_gate_on_metric_values():
    cal = make_calibration()
    raw, att = ({**CFG, "signature_input": i} for i in ("raw", "attribution"))
    r, a = SignatureExtractor(cal, raw), SignatureExtractor(cal, att)
    assert run_episode(r, [0] * 4, [3] * 4)["spread"] == 1 and run_episode(a, [0] * 4, [3] * 4)["spread"] < 1
    assert run_episode(r, [50] * 4, [0] * 4)["spread"] < 1
    diff = {k for k in DEFAULTS if RawSig({}).cfg[k] != ADIGNoChange({}).cfg[k]}
    assert diff == {"signature_input"}


def test_kswin_sees_a_lasting_attribution_shift():
    assert run_episode(extractor(), [50] * 4, [3] * 4, n=6)["kswin"] == 1


def test_pairwise_agreement():
    assert pairwise_agreement(np.ones(5)) == 1 and np.isnan(pairwise_agreement(np.ones(1)))


# ---------- gate ----------
def sig(v):
    return dict(spread=v, coherence=v, persistence=10 * v, change_alignment=np.nan, kswin=np.nan)


def test_logistic_path_needs_both_classes():
    rng = np.random.default_rng(0)
    s = [sig(0.9 + 0.05 * rng.normal()) for _ in range(6)] + [sig(0.1 + 0.05 * rng.normal()) for _ in range(6)]
    g = Gate(FEATURES).fit(s, [True] * 6 + [False] * 6, {})
    assert g.info()["path"] == "logistic" and "kswin" not in g.info()["coefficients"]
    assert g.is_drift(g.p_drift(sig(0.95))) and not g.is_drift(g.p_drift(sig(0.1)))
    assert not any(g.is_drift(g.p_drift(x)) for x in s[6:])
    assert 0 <= g.p_drift({f: np.nan for f in FEATURES}) <= 1


@pytest.mark.parametrize("labels", [[], [True] * 9, [False] * 9, [True] * 4 + [False] * 5])
def test_fallback_rule_when_a_class_is_missing(labels):
    g = Gate(FEATURES).fit([sig(0.5)] * len(labels), labels, {"spread": [0.1, 0.2], "persistence": [1]})
    assert g.info()["path"] == "rule"
    assert g.info()["calibration_drift_episodes"] == sum(labels)
    assert g.info()["mode"] == "no_adaptation"                             # C8: never drift
    assert g.p_drift(sig(0.9)) == 1 and not g.is_drift(g.p_drift(sig(0.9)))
    assert g.p_drift({**sig(0.9), "kswin": 0.0}) < 1 and g.p_drift({f: np.nan for f in FEATURES}) == 0


# ---------- ADIG ----------
def adig(drift: bool, **cfg):
    p = ADIG(cfg)
    p.calibrate(make_calibration())
    p.gate.is_drift = lambda _: drift
    return p


def feed(p, first, alarms):
    return [p.on_window(make_obs(i, [50] * 4, alarm=bool(a))) for i, a in enumerate(alarms, first)]


def test_calibration_without_events_uses_the_rule():
    p = ADIG({})
    p.calibrate(make_calibration(alarms=range(5, 8)))
    assert p.info()["gate"]["path"] == "rule" and p.info()["gate"]["calibration_incident_episodes"] == 0


def test_normal_persistence_comes_from_event_free_alarms_only():
    """Drift episodes run to the decision age; counting them as normal set the level at the cap, so persistence
    could never vote drift (Exathlon pilot)."""
    long_drift = [i for s in (10, 30, 50) for i in range(s, s + 8)]
    p = ADIG({})
    p.calibrate(make_calibration(alarms=long_drift + [70], drift=long_drift))
    assert p.info()["gate"]["levels"]["persistence"] == 1.0


def test_calibration_with_both_classes_fits_the_regression():
    inc, dri = [range(s, s + 3) for s in range(0, 80, 16)], [range(s, s + 3) for s in range(8, 80, 16)]
    flat = lambda rs: [i for r in rs for i in r]
    p = ADIG({})
    p.calibrate(make_calibration(alarms=flat(inc + dri), incident=flat(inc), drift=flat(dri)))
    assert p.info()["gate"]["path"] == "logistic"


def labelled(n_inc, n_dri, **kw):
    inc, dri = [range(s * 8, s * 8 + 3) for s in range(n_inc)], [range(s * 8, s * 8 + 3) for s in range(n_inc, n_inc + n_dri)]
    flat = lambda rs: [i for r in rs for i in r]
    return make_calibration(alarms=flat(inc + dri), incident=flat(inc), drift=flat(dri), **kw)


def test_pool_supplies_the_missing_class():
    cal = labelled(6, 0)
    p = ADIG({})
    p.calibrate(cal)
    assert p.info()["gate"]["path"] == "rule"
    cal.pool = [labelled(0, 6, m=1, seed=1)]         # another entity, even a univariate one
    p = ADIG({})
    p.calibrate(cal)
    g = p.info()
    assert (g["gate"]["path"], g["pool"], g["own_calibration_episodes"]) == ("logistic", 1, 6)
    assert (g["gate"]["calibration_drift_episodes"], g["gate"]["calibration_incident_episodes"]) == (6, 6)


@pytest.mark.parametrize("n_drift", [5, 0])
def test_tuning_budget(n_drift):
    n = {}
    for c in (ADIG, ADIGNoChange, RawSig, DurationGate):
        p = c({})
        p.calibrate(labelled(5, n_drift))
        n[c.name] = len(p.info()["tuning"])
        best = max(t["objective"] for t in p.tuning)
        first = next(t for t in p.tuning if t["objective"] == best)
        assert {**p.chosen, "objective": best} == first        # ties keep the default, listed first
    assert n == {"adig": 12, "adig_nochange": 12, "rawsig": 12, "duration_gate": 3}
    p = ADIG({"tune": False})
    p.calibrate(labelled(5, n_drift))
    assert p.chosen["shift_quantile"] == DEFAULTS["shift_quantile"] == GRID["shift_quantile"][0]


def test_bench_agrees_with_each_gate_alone():
    cal = labelled(5, 5)
    bench, alone = GATES["gate_bench"]({}), {n: c({}) for n, c in GATES.items() if n != "gate_bench"}
    for p in (bench, *alone.values()):
        p.calibrate(cal)
    b = feed(bench, 200, [1] * 7)
    for name, p in alone.items():
        d = feed(p, 200, [1] * 7)[5]
        assert b[5].signature[f"p_{name}"] == d.p_drift
    assert not any(x.retrain or x.recalibrate for x in b)


def test_top_services():
    p = ADIG({})
    p.calibrate(make_calibration(services={"m0": "a", "m1": "b", "m2": "b"}))
    d = [p.on_window(make_obs(i, [5, 4, 4, 9], alarm=True)) for i in range(200, 206)][-1]
    assert d.top_metrics[0] == "m3" and d.top_services == ["b", "a"]


def test_verdict_comes_at_the_decision_age_and_pages_then():
    d = feed(adig(False), 200, [1] * 8)
    assert [x.verdict for x in d] == ["none"] * 5 + ["incident"] * 3
    assert [x.page for x in d] == [False] * 5 + [True] * 3
    assert d[5].p_drift is not None and set(d[5].signature) == set(FEATURES) and len(d[5].top_metrics) == 3
    assert [x.page for x in feed(adig(False, page_pending=True), 200, [1] * 8)] == [True] * 8


def test_short_episode_is_judged_when_it_closes():
    d = feed(adig(False), 200, [1, 0, 0, 0, 0])
    assert [x.verdict for x in d] == ["none"] * 3 + ["incident", "none"]
    assert d[3].page and d[3].signature["persistence"] == 1
    d = feed(adig(True), 200, [1, 0, 0, 0])
    assert d[3].verdict == "drift" and not d[3].retrain and not d[3].page   # over already: no new model


def test_too_few_defined_features_is_undecided_pages_and_never_retrains():
    """C9: persistence alone is not enough."""
    p = adig(True, features=["spread", "coherence", "persistence"])
    p.extract.spread_coherence = lambda *a, **k: (np.nan, np.nan)
    d = feed(p, 200, [1] * 9)
    assert d[5].verdict == "undecided" and d[5].p_drift is None and d[5].page and d[5].signature
    assert not any(x.retrain for x in d) and all(x.page for x in d[5:])
    assert set(range(200, 209)) <= p.masked
    one = adig(True, features=["persistence"])            # a one-feature gate needs only that one
    assert feed(one, 200, [1] * 6)[5].verdict == "drift"


def test_drift_retrains_from_onset_and_never_pages():
    d = feed(adig(True), 200, [1] * 9)
    assert [i for i, x in enumerate(d) if x.retrain] == [5] and d[5].retrain_from == 200
    assert not any(x.page for x in d)


def test_incident_windows_and_their_overlaps_are_masked():
    p = adig(False)
    feed(p, 200, [0, 0, 0] + [1] * 6 + [0] * 4)          # incident 203-208; windows overlap by one step
    p.gate.is_drift = lambda _: True
    p.tracker.reset()
    d = feed(p, 213, [1] * 6)[-1]
    assert d.retrain and p.masked == set(range(202, 210))
    assert d.exclude == set()                             # all masked windows lie before the buffer
    p.adapting.onset = 200
    assert feed(p, 219, [1])[0].exclude == set(range(202, 210))


def test_masks_keep_growing_while_a_retrain_waits_and_undecided_alarms_are_masked():
    p = adig(True)
    feed(p, 200, [1] * 6 + [0] * 3)                       # drift, then quiet: retrain still pending
    p.gate.is_drift = lambda _: False
    d = feed(p, 209, [1] * 7)
    assert d[2].exclude == {209, 210, 211} and set(range(209, 216)) <= d[6].exclude
    q = adig(True, mask=False)
    feed(q, 200, [1] * 6 + [0] * 3)
    q.gate.is_drift = lambda _: False
    assert not any(x.exclude for x in feed(q, 209, [1] * 7))


def test_refit_clears_attribution_history_and_episode():
    p = adig(True)
    feed(p, 200, [1] * 6)
    p.on_retrained(205)
    assert p.tracker.current is None and p.adapting is None and len(p.extract.kswin.window) == 0
    assert feed(p, 206, [1])[0].verdict == "none"


def test_unknown_setting_is_rejected():
    with pytest.raises(ValueError):
        ADIG({"decison_delay": 3})
