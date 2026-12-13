import json

import numpy as np
import pandas as pd
import pytest

from src.adapt import ADIG, GATES
from src.baselines import BASELINES
from src.detectors import make_detector
from src.interfaces import Decision
from src.stream import (Stream, StreamConfig, TooShort, change_effect, conformal_threshold, prepare, run_stream, split_buffer,
                        visible_changes)
from tests.conftest import make_entity

CFG = StreamConfig(window=16, stride=4, min_fit=30, min_holdout=10, mem_every=0,
                   faithfulness=dict(k=[2], n_random=20, n_background=3))
IFOREST = lambda: make_detector("iforest", {"n_estimators": 20})
CONV_AE = lambda: make_detector("conv_ae", {"epochs": 3})


class Recorder:
    """Never retrains unless told to; keeps everything it was shown."""
    name = "recorder"

    def __init__(self, act=lambda obs: Decision()):
        self.act, self.seen, self.refits = act, [], []

    def calibrate(self, cal):
        self.cal = cal

    def on_window(self, obs):
        self.seen.append(obs)
        return self.act(obs)

    def on_retrained(self, idx):
        self.refits.append(idx)


class AlwaysDrift(ADIG):
    """ADIG whose gate calls every episode drift, so that the toy stream contains a retraining."""

    def calibrate(self, cal):
        super().calibrate(cal)
        self.gate.is_drift = lambda p: True


POLICIES = {**{k: (lambda v=v: v({})) for k, v in BASELINES.items()},
            **{k: (lambda v=v: v({})) for k, v in GATES.items()}, "adig_drift": lambda: AlwaysDrift({})}


def outputs(entity, policy, detector=IFOREST, cfg=CFG):
    return run_stream(entity, policy, detector, cfg, seed=0)


def logged_until(r, t):
    """Every output at or before t, without wall-clock columns."""
    timing = lambda df: df[[c for c in df if not c.startswith("seconds")]]
    w = timing(r.windows[r.windows.t_end <= t]).copy()
    w["attribution"] = w["attribution"].map(lambda a: tuple(a.tolist()))
    f = r.faithfulness[r.faithfulness.time <= t] if len(r.faithfulness) else r.faithfulness
    d = timing(r.decisions[r.decisions.time <= t])
    e = r.episodes[r.episodes.onset_time <= t][["onset", "start", "onset_time", "score", "threshold"]]
    decided = r.episodes[r.episodes.decision_time <= t][
        ["onset", "decision_time", "verdict", "p_drift", "signature", "top_metrics", "top_values"]]
    alerts = [a for a in r.alerts if pd.Timestamp(a["time"]) <= t]
    return [x.reset_index(drop=True) for x in (w, f, d, e, decided)], json.dumps(alerts)


def assert_same_until(a, b, t):
    (fa, aa), (fb, ab) = logged_until(a, t), logged_until(b, t)
    for x, y in zip(fa, fb):
        pd.testing.assert_frame_equal(x, y, check_exact=True)
    assert aa == ab


# ---------- no look-ahead ----------
@pytest.mark.parametrize("detector", [IFOREST, CONV_AE], ids=["iforest", "conv_ae"])
@pytest.mark.parametrize("policy", POLICIES)
def test_future_data_cannot_change_the_past(policy, detector):
    a, b = make_entity(), make_entity()
    cut = 1600
    t = a.series.index[cut - 1]
    b.series.iloc[cut:] = np.random.default_rng(9).normal(20, 5, size=b.series.iloc[cut:].shape).astype("float32")
    b.labels = pd.concat([b.labels, b.labels.assign(start=b.series.index[1700], end=b.series.index[1720])])
    b.changes = pd.concat([b.changes, b.changes.assign(start=b.series.index[1700], end=b.series.index[1720])])
    ra, rb = outputs(a, POLICIES[policy](), detector), outputs(b, POLICIES[policy](), detector)
    assert_same_until(ra, rb, t)
    after = lambda r: r.windows.loc[r.windows.t_end > t, "score"].to_numpy()
    assert not np.array_equal(after(ra), after(rb))  # the alteration did matter later


@pytest.mark.parametrize("policy", ["every_alarm", "periodic", "adig_drift"])
def test_look_ahead_test_covers_a_refit(policy):
    r = outputs(make_entity(), POLICIES[policy]())
    refits = r.decisions[r.decisions.event == "refit"]
    assert (refits.time <= make_entity().series.index[1599]).any()


@pytest.mark.parametrize("policy", POLICIES)
def test_labels_after_calibration_never_matter(policy):
    a, b = make_entity(), make_entity()
    b.labels = b.labels[b.labels.start < b.series.index[800]]
    b.rootcause = b.rootcause.iloc[:0]
    assert_same_until(outputs(a, POLICIES[policy]()), outputs(b, POLICIES[policy]()), a.series.index[-1])


def test_injected_changes_never_matter_in_the_stream():
    a, b = make_entity(), make_entity()
    b.changes = b.changes[b.changes.source == "documented"]
    assert_same_until(outputs(a, ADIG({})), outputs(b, ADIG({})), a.series.index[-1])


def test_change_end_and_source_stay_hidden(entity):
    p = Recorder()
    outputs(entity, p)
    doc = entity.changes.iloc[0]
    for o in p.cal.obs + p.seen:
        assert "source" not in o.changes and not (o.changes["change_id"] == "inj").any()
        assert (o.changes["start"] <= o.t_end).all()
        assert not (o.changes["end"] > o.t_end).any()
        assert len(o.changes) == int(doc["start"] <= o.t_end)
        if doc["start"] <= o.t_end < doc["end"]:
            assert o.changes["end"].isna().all()
    assert p.seen[-1].changes["end"].iloc[0] == doc["end"]


def test_visible_changes_tolerates_nat():
    c = pd.DataFrame({"start": pd.to_datetime(["2026-01-01"]), "end": [pd.NaT], "source": "documented"})
    assert visible_changes(c, pd.Timestamp("2026-01-02"))["end"].isna().all()


def test_policy_sees_labels_only_as_calibration_masks(entity):
    p = Recorder()
    outputs(entity, p)
    t = entity.series.index
    assert p.cal.obs[0].t_start == t[600] and p.cal.obs[-1].t_end <= t[799]
    assert p.seen[0].t_start == t[800] and p.cal.obs[-1].idx + 1 == p.seen[0].idx
    assert p.cal.incident_mask.any() and not p.cal.incident_mask.all()
    assert not p.cal.drift_mask.any()
    assert p.cal.obs[0].idx == len(range(0, 600 - 16 + 1, 4))  # idx counts from the start of training


def test_scaling_uses_training_rows_only():
    e = make_entity()
    X, _, _ = prepare(e.series, 600)
    later = e.series.copy()
    later.iloc[600:] *= 100
    np.testing.assert_array_equal(X[:600], prepare(later, 600)[0][:600])
    np.testing.assert_allclose(X[:600].mean(0), 0, atol=1e-5)


def test_gaps_are_filled_forward_only():
    s = pd.DataFrame({"a": [np.nan, 1, 3, np.nan, 9], "b": [np.nan] * 3 + [1, 1], "c": [5.0] * 5})
    X, metrics, dropped = prepare(s, 3)
    assert metrics == ["a", "c"] and dropped == ["b"]
    assert X[:, 0].tolist() == [0, -1, 1, 1, 7] and (X[:, 1] == 0).all()


# ---------- pooled calibration ----------
def shifted(minutes, seed=1):
    """Another entity of the same dataset, its clock moved by `minutes`."""
    e = make_entity(seed=seed)
    d = pd.Timedelta(minutes=minutes)
    e.name, e.series.index = "other", e.series.index + d
    for events in (e.labels, e.changes):
        events[["start", "end"]] += d
    return e


# The main entity streams from minute 800. The other one calibrates at 600-800 and streams from 800, shifted:
@pytest.mark.parametrize("shift, history", [(-500, True), (0, False), (-0.5, False), (60, False), (150, False),
                                            (500, False)])
def test_pool_holds_only_windows_ending_before_the_stream_starts(shift, history):
    a, b = make_entity(), shifted(shift)
    p = Recorder()
    run_stream(a, p, IFOREST, CFG, 0, [b])
    start = a.series.index[800]
    assert all(o.t_end < start for c in p.cal.pool for o in c.obs)
    s = Stream(b, IFOREST, CFG, 0)
    ends = np.array([s.t(i)[1] for i in range(s.n_train, len(s.starts))])
    n_cal = (ends[:s.n_cal] < start).sum()
    # history (C8) only once the whole calibration period is in the past
    expected = 0 if n_cal < CFG.min_clean else (ends < start).sum() if n_cal == s.n_cal else n_cal
    n = sum(len(c.obs) for c in p.cal.pool)
    assert n == expected and (n > s.n_cal) == history
    if n:
        c = p.cal.pool[0]
        assert [o.idx for o in c.obs] == list(range(s.n_train, s.n_train + n))   # contiguous, no training windows
        assert len(c.incident_mask) == len(c.drift_mask) == n


def test_history_is_scored_by_the_first_detector_even_after_a_refit():
    a, b = make_entity(), shifted(-500)
    used = Stream(b, IFOREST, CFG, 0)
    used.run(BASELINES["every_alarm"]({}))
    assert used.version > 0
    pools = []
    for other in (used, Stream(b, IFOREST, CFG, 0)):
        p = Recorder()
        Stream(a, IFOREST, CFG, 0).run(p, [other])
        pools.append([(o.score, o.is_alarm, tuple(o.attribution)) for o in p.cal.pool[0].obs])
    assert pools[0] == pools[1] and len(pools[0]) > used.n_cal


@pytest.mark.parametrize("shift", [-500, 60], ids=["history", "straddling"])
@pytest.mark.parametrize("policy", POLICIES)
def test_pooled_data_after_the_stream_start_never_matters(policy, shift):
    """Covers the pooled history (C8): with shift -500 the other entity's stream runs on past this one's start."""
    a, b, c = make_entity(), shifted(shift), shifted(shift)
    start = a.series.index[800]
    later = c.series.index >= start
    c.series.loc[later] = np.random.default_rng(3).normal(30, 9, size=c.series[later].shape).astype("float32")
    extra = c.labels.iloc[[0]].assign(start=start, end=start + pd.Timedelta("1h"))
    c.labels = pd.concat([c.labels[c.labels.start < start], extra])
    c.changes = pd.concat([c.changes[c.changes.start < start], c.changes.iloc[[0]].assign(start=start, end=start)])
    runs = []
    for other in (b, c):
        p = POLICIES[policy]()
        runs.append((run_stream(a, p, IFOREST, CFG, 0, [other]), json.dumps(getattr(p, "info", dict)(), default=str)))
    assert runs[0][0].info["pool_size"] == 1 and runs[0][1] == runs[1][1]
    assert_same_until(runs[0][0], runs[1][0], a.series.index[-1])


def test_pooled_evidence_before_the_stream_start_does_matter():
    """The test above would be empty if the pool were ignored."""
    a, b = make_entity(), shifted(-500)
    b.labels = b.labels.iloc[:0]
    infos = []
    for other in (shifted(-500), b):
        p = ADIG({})
        run_stream(a, p, IFOREST, CFG, 0, [other])
        infos.append(p.info()["gate"]["calibration_incident_episodes"])
    assert infos[0] > infos[1]


def test_cut_calibration_sets_its_threshold_from_the_cut_alone():
    s = Stream(make_entity(), IFOREST, CFG, 0)
    cal, _ = s.calibration(before=s.t(s.n_train + 30)[1])
    assert len(cal.obs) == 30 == len(cal.incident_mask) == len(cal.drift_mask)
    ok = ~cal.incident_mask
    assert cal.obs[0].threshold == max(o.score for o, k in zip(cal.obs, ok) if k)
    assert s.calibration(before=s.t(s.n_train + 5)[1]) is None
    assert s.calibration()[0].obs[0].is_alarm is not None and len(s.calibration()[0].obs) == s.n_cal


# ---------- refit and threshold ----------
def test_recalibration_moves_only_the_threshold(entity):
    p = Recorder(lambda o: Decision(recalibrate=o.idx == 300, retrain_from=230, exclude={290}))
    r = outputs(entity, p)
    row = r.decisions[r.decisions.event == "recalibrate"].iloc[0]
    assert not p.refits and r.runtime["n_refits"] == 0 and (r.windows.model_version == 0).all()
    assert 290 in row["masked"] and row["n_holdout"] >= CFG.min_holdout
    w = r.windows.set_index("idx")
    hold = [i for i in range(row["holdout_start"], row["idx"] + 1) if i != 290]
    assert len(hold) == row["n_holdout"]
    assert row["new_threshold"] == conformal_threshold(w.loc[hold, "score"].to_numpy(), CFG.threshold_quantile)
    assert w.loc[row["idx"], "threshold"] == row["old_threshold"]
    assert w.loc[row["idx"] + 1, "threshold"] == row["new_threshold"]


def test_recalibration_skips_windows_the_detector_was_fitted_on(entity):
    first = 194                                                # first stream window
    p = Recorder(lambda o: Decision(recalibrate=o.idx == first, retrain_from=0))
    r = outputs(entity, p)
    row = r.decisions[r.decisions.event == "recalibrate"].iloc[0]
    assert row["holdout_start"] >= 147                         # training windows are 0-146


def test_retrain_absorbs_a_waiting_recalibration(entity):
    p = Recorder(lambda o: Decision(recalibrate=o.idx == 300, retrain=o.idx == 302, retrain_from=299))
    r = outputs(entity, p)
    assert list(r.decisions[r.decisions.event != "decision"].event) == ["refit"]


def test_frozen_stream_ignores_requests(entity):
    from dataclasses import replace
    frozen = replace(CFG, frozen=True)
    onsets = []
    for policy in ("every_alarm", "adig_drift", "gate_bench", "no_retrain"):
        r = run_stream(entity, POLICIES[policy](), IFOREST, frozen, 0)
        assert r.runtime["n_refits"] == 0
        onsets.append(r.episodes[["onset", "last_alarm"]].to_numpy().tolist())
    assert all(o == onsets[0] for o in onsets)


def test_conformal_threshold():
    assert conformal_threshold(np.arange(1, 100), 0.99) == 99
    assert conformal_threshold(np.arange(1, 1000), 0.9) == 900
    assert conformal_threshold(np.arange(5), 0.99) == 4


def test_split_buffer_is_masked_causal_and_disjoint():
    starts = np.arange(0, 2000, 4)
    cfg = StreamConfig(window=16, stride=4, min_fit=30, min_holdout=10)
    fit, hold = split_buffer(200, 100, {120, 199}, starts, cfg)
    assert min(fit) == 100 and max(hold) == 200 and not {120, 199} & set(fit + hold)
    assert starts[max(fit)] + 16 <= starts[min(hold)]          # no shared rows
    assert split_buffer(200, 180, set(), starts, cfg) is None  # too small
    assert max(split_buffer(200, None, set(), starts, cfg)[1]) == 200


class FakeDetector:
    fitted, scored = [], []

    def fit(self, W, seed):
        FakeDetector.fitted.append((W.copy(), seed))
        return self

    def score(self, W):
        if len(W) > 1:
            FakeDetector.scored.append(W.copy())
        return W[:, -1, 0].astype(float)

    def attribute(self, W):
        return np.zeros((len(W), W.shape[2]))


def test_refit_threshold_comes_from_held_out_recent_unmasked_windows(entity):
    FakeDetector.fitted, FakeDetector.scored = [], []
    ask = lambda o: Decision(retrain=o.idx == 300, retrain_from=250, exclude={299, 298} if o.idx == 300 else {305})
    p = Recorder(ask)
    cfg = StreamConfig(window=16, stride=4, min_fit=30, min_holdout=20, mem_every=0)
    r = run_stream(entity, p, FakeDetector, cfg, seed=7)
    row = r.decisions[r.decisions.event == "refit"].iloc[0]
    assert len(r.decisions) == 2 and p.refits == [row["idx"]]
    assert row["idx"] > 300                                       # the request waited for enough windows
    assert {298, 299, 305} <= set(row["masked"])                  # masks collected while waiting
    fit, hold = FakeDetector.fitted[-1][0], FakeDetector.scored[-1]
    assert len(hold) == row["n_holdout"] >= 20 and len(fit) == row["n_fit"] >= 30
    rows = lambda W: set(W[:, :, 0].ravel().tolist())
    assert not rows(fit) & rows(hold)
    assert row["new_threshold"] == conformal_threshold(hold[:, -1, 0].astype(float), 0.99)
    w = r.windows.set_index("idx")
    assert w.loc[row["idx"], "threshold"] == row["old_threshold"]   # new model acts from the next window
    assert w.loc[row["idx"] + 1, "threshold"] == row["new_threshold"]
    assert FakeDetector.fitted[-1][1] == row["fit_seed"] != 7


def test_retraining_on_the_future_is_refused(entity):
    with pytest.raises(ValueError, match="future"):
        outputs(entity, Recorder(lambda o: Decision(retrain=True, retrain_from=o.idx + 1)))


def test_masking_never_uses_ground_truth(entity):
    """A policy that masks nothing gets its buffer unmasked although it covers a labelled incident."""
    p = Recorder(lambda o: Decision(retrain=o.idx == 260, retrain_from=180))
    r = outputs(entity, p)
    row = r.decisions[r.decisions.event == "refit"].iloc[0]
    assert len(row["masked"]) == 0 and row["buffer_start"] == 180 and row["buffer_end"] == 260


def test_same_seed_same_run_and_clean_threshold(entity):
    a, b = outputs(entity, ADIG({})), outputs(make_entity(), ADIG({}))
    assert_same_until(a, b, entity.series.index[-1])
    assert a.info["threshold_basis"] == "clean"


def test_every_decision_and_page_is_logged(entity):
    r = outputs(entity, POLICIES["adig_drift"]())
    w = r.windows
    assert w.page[w.verdict == "drift"].sum() == 0
    assert set(r.decisions[r.decisions.event == "decision"].verdict) == {"drift"}
    r = outputs(entity, BASELINES["no_retrain"]({}))
    assert (r.windows.page == r.windows.is_alarm).all() and len(r.alerts) == len(r.episodes)


def test_short_series_is_reported():
    e = make_entity()
    e.series = e.series.iloc[:300]
    with pytest.raises(TooShort):
        outputs(e, Recorder())


def test_permanent_change_counts_as_drift_for_a_limited_time():
    t = pd.Timestamp("2026-01-01")
    h = pd.Timedelta("1h")
    c = pd.DataFrame({"start": [t] * 4, "end": [t, pd.NaT, t + 9 * h, t + h / 2]})
    assert change_effect(c, h)["end"].tolist() == [t + h, t + h, t + h, t + h / 2]


def test_memory_and_timing_are_recorded(entity):
    cfg = StreamConfig(window=16, stride=4, min_fit=30, min_holdout=10, mem_every=50)
    r = outputs(entity, Recorder(), cfg=cfg)
    assert r.runtime["peak_mb_window"] > 0 and r.windows.seconds_score.isna().sum() == r.windows.peak_mb.notna().sum()
    assert all(r.runtime[f"seconds_{k}"] >= 0 for k in ("fit", "score", "attribution", "policy", "refit"))
