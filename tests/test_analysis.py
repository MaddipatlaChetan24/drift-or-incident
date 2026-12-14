"""Metric and interval code of src/metrics.py and analysis/make_all.py, on hand-made numbers."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from analysis import make_all as A
from src import metrics as M


def test_event_f1_and_undefined_without_incidents():
    assert M.event_f1(2, 1, 1)["f1"] == pytest.approx(4 / 6)
    assert np.isnan(M.event_f1(0, 3, 0)["f1"])


def test_auc_ties_half_and_one_class_undefined():
    assert M.auc([0.1, 0.9], [False, True]) == 1.0
    assert M.auc([0.5, 0.5], [False, True]) == 0.5
    assert np.isnan(M.auc([0.1, 0.2], [True, True]))


def test_vus_pr_perfect_score_is_one():
    y = np.zeros(60, bool)
    y[20:25] = True
    assert M.vus_pr(y, y.astype(float) + 0.01 * np.arange(60) / 60, 0) == pytest.approx(1.0)
    assert np.isnan(M.vus_pr(np.zeros(10, bool), np.arange(10.0), 2))


def test_bootstrap_ci_needs_five_entities_and_covers_the_mean():
    v = np.arange(10.0)
    r = M.bootstrap_ci(10, lambda i: v[i].mean(), 500)
    assert r["lo"] <= 4.5 <= r["hi"] and r["estimate"] == 4.5
    assert np.isnan(M.bootstrap_ci(4, lambda i: v[i].mean(), 500)["lo"])


def test_absorbed_counts_only_below_min_incidents():
    few = pd.DataFrame({"entity": ["a"] * 10, "absorbed": [0.0] * 10})
    assert M.absorbed_verdict(few)["verdict"] == "counts only"
    n = M.MIN_INCIDENTS + 8
    many = pd.DataFrame({"entity": np.arange(n) % 8, "absorbed": 0.0})
    assert M.absorbed_verdict(many, 300)["verdict"] == "non-inferior"
    bad = many.assign(absorbed=(np.arange(n) % 5 == 0).astype(float))
    assert M.absorbed_verdict(bad, 300)["verdict"] == "not shown"


def _counts(entity, seed, paged, incidents, false_pages):
    z = dict.fromkeys(A.COUNTS, 0)
    return dict(z, dataset="d", detector="iforest", drift="mixed", variant="main", method="m", entity=entity,
                seed=seed, paged=paged, alarmed=paged, incidents=incidents, false_pages=false_pages,
                vus_pr=0.5, delay_minutes=[1.0], page_delay_minutes=[])


def test_detection_table_pools_entities_and_averages_seeds():
    rows = [_counts(f"e{i}", s, paged=1, incidents=2, false_pages=s) for i in range(6) for s in (0, 1)]
    t = A.detection_table(pd.DataFrame(rows), 200).iloc[0]
    # seed 0: tp 6, fn 6, fp 0 -> 2/3; seed 1: fp 6 -> 12/24; mean of the two
    assert t["event_f1_page"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert t["n_entities"] == 6 and t["n_seeds"] == 2
    assert t["median_delay_minutes"] == 1.0 and np.isnan(t["median_page_delay_minutes"])


def _episodes(method, good):
    rows = []
    for i in range(6):
        for truth, p in (("drift", 0.9 if good else 0.1), ("incident", 0.1 if good else 0.9)):
            rows.append(dict(dataset="d", detector="iforest", drift="mixed", variant="v", method=method,
                             entity=f"e{i}", seed=0, truth=truth, status="scored", p_drift=p,
                             verdict="drift" if p > 0.5 else "incident", counts_only=False))
    return rows


def test_headline_paired_difference():
    e = pd.DataFrame(_episodes("a", True) + _episodes("b", False))
    grid = {"headline": {"variant": "v", "a": "a", "b": "b"}, "datasets": {"d": "lead"}}
    t = A.headline_table(e, grid, 200)
    assert (t["auc_diff"] == 1.0).all() and not t["ci_includes_zero"].iloc[0]
    rq1 = A.rq1_table(e, 200).set_index("method")
    assert rq1.loc["a", "auc"] == 1.0 and rq1.loc["b", "accuracy"] == 0.0


def test_paired_without_common_entities_is_undefined():
    e = pd.DataFrame(_episodes("a", True))
    r = A.paired(e, {"method": "a"}, {"method": "b"}, A._episode_arrays, A._auc, 100)
    assert np.isnan(r["estimate"]) and r["n_entities"] == 0


def test_refuses_final_output_while_runs_are_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(A.rx.DEFAULTS, "results_root", str(tmp_path / "results"))  # never the live results/
    grid = tmp_path / "grid.yaml"
    grid.write_text("base: configs/runs/example.yaml\ndatasets: {nab: secondary}\ndetectors: [iforest]\n"
                    "drift: [none]\nseeds: [0]\nstudies: {main: {variant: main, methods: [no_retrain]}}\n"
                    "required: [main]\nheadline: {variant: main, a: no_retrain, b: no_retrain}\n")
    assert A.main(["--grid", str(grid)]) == 2  # nothing written to analysis/tables
    assert A.main(["--grid", str(grid), "--draft", str(tmp_path / "d")]) == 1  # nothing finished to analyse
    cov = pd.read_csv(tmp_path / "d/tables/coverage.csv")
    assert set(cov["status"]) == {"missing"} and cov["provisional"].notna().all()
    assert A.main(["--grid", str(grid), "--partial", "--draft", str(tmp_path / "p")]) == 1  # no shard complete


# ---------- 2026-12-12 decisions C8, C9, C10, C12, C13 and the IBM bootstrap unit ----------
def test_undecided_counts_as_wrong_and_is_reported_apart():
    r = M.accuracy(["drift", "undecided", "incident", "undecided"], ["drift", "drift", "incident", "incident"])
    assert r["accuracy"] == 0.5 and r["accuracy_decided"] == 1.0 and r["undecided_share"] == 0.5
    assert M.accuracy(["drift"], ["downtime"])["undecided_share"] != 0  # NaN: downtime is not drift or incident


def _windows(n=12):
    t = pd.date_range("2020-01-01", periods=n, freq="10min")
    return pd.DataFrame(dict(idx=np.arange(n), t_start=t, t_end=t + pd.Timedelta(minutes=9), score=1.0, threshold=2.0,
                             is_alarm=False, page=False, verdict="none", p_drift=np.nan, retrained=False,
                             model_version=0))


def _iv(w, a, b):
    return pd.DataFrame({"start": [w["t_start"][a]], "end": [w["t_end"][b]], "label_id": ["x"]})


def test_downtime_is_its_own_truth_class_and_its_own_exposure():
    w = _windows()
    w.loc[5, ["is_alarm", "page"]] = True
    w.loc[5, "verdict"] = "undecided"
    ep = pd.DataFrame(dict(onset=[5], last_alarm=[5], verdict=["undecided"], closed_by=["gap"], start=[w["t_start"][5]],
                           judged_end=[w["t_end"][5]]))
    none = _iv(w, 0, 0).iloc[:0]
    down = _iv(w, 4, 6)
    assert list(M.episode_truth(ep, none, none, down)) == ["downtime"]
    assert list(M.episode_truth(ep, none, _iv(w, 5, 5), down)) == ["downtime"]  # never pooled into drift
    assert list(M.episode_truth(ep, _iv(w, 5, 5), none, down)) == ["incident+downtime"]
    c = M.entity_counts(w, ep, none, none, 1, down)
    assert c["false_pages"] == 1 and c["false_pages_downtime"] == 1 and c["false_pages_change"] == 0
    assert c["days_downtime"] == pytest.approx(3 * 10 / 1440) and c["days_change"] == 0
    # an undecided alert is a page: it catches the incident it overlaps (C9)
    inc = M.incident_table(w, ep, _iv(w, 5, 5), 1)
    assert inc["outcome"].tolist() == ["paged"]
    s = M.episode_scores(w, ep, 1, 1)
    assert s["status"].tolist() == ["undecided"]


def test_pool_flag_from_a_fake_manifest():
    flagged = {"entities": {"e0": {"policy": {"gate_pool_too_small": True}}, "e1": {"policy": {}}}}
    assert A.pool_too_small(flagged, "e0") and not A.pool_too_small(flagged, "e1")
    assert not A.pool_too_small({}, "e0") and not A.pool_too_small({"entities": {"e0": {"policy": None}}}, "e0")


def test_counts_only_entities_leave_the_auc_and_the_headline():
    e = pd.DataFrame(_episodes("a", True) + _episodes("b", False))
    bad = e.assign(entity=e["entity"] + "x", counts_only=True, p_drift=1 - e["p_drift"])
    both = pd.concat([e, bad], ignore_index=True)
    rq1 = A.rq1_table(both, 100)
    scored, counts = rq1[rq1["report"] == "scored"], rq1[rq1["report"] != "scored"]
    assert (scored.set_index("method").loc["a", "auc"] == 1.0) and counts["auc"].isna().all()
    assert (counts["drift_episodes"] == 6).all() and (counts["n_entities"] == 6).all()
    grid = {"headline": {"variant": "v", "a": "a", "b": "b"}, "datasets": {"d": "lead"}}
    h = A.headline_table(both, grid, 100)
    assert (h["auc_diff"] == 1.0).all() and (h["counts_only_entity_seeds"] == 6).all()
    assert (h["counts_only_all_seeds_entities"] == 6).all() and (h["scored_entity_seeds"] == 6).all()


def test_paired_uses_only_units_both_sides_have():
    # seed 1 of e0 exists only for "a" (e.g. counts-only for "b"): it must not enter either side
    e = pd.DataFrame(_episodes("a", True) + _episodes("b", True))
    extra_a = pd.DataFrame(_episodes("a", False)).query("entity == 'e0'").assign(seed=1)
    extra_b = pd.DataFrame(_episodes("b", True)).query("entity == 'e1'").assign(seed=1)
    g = pd.concat([e, extra_a, extra_b], ignore_index=True)
    r = A.paired(g, {"method": "a"}, {"method": "b"}, A._episode_arrays, A._auc, 50)
    assert r["estimate"] == 0.0 and r["n_units"] == 6


def test_undecided_and_downtime_columns_of_rq1():
    e = pd.DataFrame(_episodes("a", True))
    e.loc[0, ["verdict", "status", "p_drift"]] = ["undecided", "undecided", np.nan]  # a drift episode
    e.loc[1, "truth"] = "downtime"  # an incident episode turned downtime, called incident
    r = A.rq1_table(e, 100).iloc[0]
    assert r["undecided_drift"] == 1 and r["downtime_episodes"] == 1 and r["downtime_called_drift"] == 0
    assert r["drift_episodes"] == 6 and r["incident_episodes"] == 5
    assert r["accuracy"] == pytest.approx(10 / 11) and r["accuracy_decided"] == 1.0 and r["auc"] == 1.0


def test_one_bootstrap_unit_datasets_get_no_interval():
    assert "ibmconsole" in A.ONE_UNIT and "exathlon" not in A.ONE_UNIT
    df = pd.DataFrame(dict(dataset=["ibmconsole", "exathlon", A.POOLED], auc=0.7, auc_lo=0.6, auc_hi=0.8,
                           verdict=["non-inferior", "non-inferior", "not shown"], ci_includes_zero=False))
    out = A.one_unit(df, ["exathlon", "ibmconsole"]).set_index("dataset")
    assert np.isnan(out.loc["ibmconsole", "auc_lo"]) and out.loc["ibmconsole", "auc"] == 0.7
    assert np.isnan(out.loc[A.POOLED, "auc_hi"]) and out.loc[A.POOLED, "verdict"].startswith("counts only")
    assert out.loc["exathlon", "auc_lo"] == 0.6 and out.loc["exathlon", "verdict"] == "non-inferior"
    assert out.loc["exathlon", "interval"] == "entity bootstrap 95%"


def test_grid_has_no_ks_baseline_and_threshold_studies_are_sensitivity_only():
    from scripts.run_all import load_grid
    grid = load_grid()
    methods = {m for s in grid["studies"].values() for m in s["methods"]}
    assert not methods & {"ks", "ks_raw"}  # C13
    base = A.rx.yaml.safe_load((A.ROOT / grid["base"]).read_text())
    assert base["stream"]["threshold_quantile"] == 0.99  # C10
    for name, s in grid["studies"].items():
        if "threshold_quantile" in str(s.get("set", {})):
            assert name.startswith("sens_") and name not in grid["required"]


# ---------- partial mode, C10 alarm behaviour, RQ3 on RCAEval ----------
def test_complete_shards_need_every_required_run_current():
    req = pd.DataFrame(dict(dataset=["a", "a", "b", "b"], status=["current", "current", "current", "stale"]))
    assert A.complete_shards(req) == ["a"]


def test_alarm_behaviour_counts_silent_and_flooding_entities():
    rows = [dict(dataset="d", detector="iforest", drift="none", variant="main", method=m, entity=e, seed=s,
                 windows=10, alarms=a)
            for m in ("no_retrain", "adig") for s in (0, 1)
            for e, a in (("quiet", 0), ("half", 5), ("loud", 9), ("once", s))]
    r = A.alarm_behaviour_table(pd.DataFrame(rows)).iloc[0]
    assert r["n_entities"] == 4 and r["n_seeds"] == 2
    assert r["never_alarm"] == 1 and r["never_alarm_some_seed"] == 2 and r["flooding"] == 1  # 50% is not flooding
    assert r["flooding_entities"] == "loud" and r["never_alarm_entities"] == "quiet"


def _cases():
    rows = []
    for i in range(10):
        for seed in (0, 1):
            for det, hit, z in (("iforest", i < 2, i < 8), ("zscore", i < 9, None)):
                if det == "zscore" and seed:
                    continue
                rows.append(dict(case=f"c{i}", system="OB", fault="cpu", detector=det, seed=seed, n_services=10,
                                 true_service=f"s{i // 2}",
                                 true_monitored=True, alarm=True, hit1=hit, hit3=hit, z_hit1=z, z_hit3=z, stride=4,
                                 fault_rows=float(4 if i < 5 else 20) if det == "iforest" else np.nan))
    c = pd.DataFrame(rows)
    return c.assign(z_hit1=c["z_hit1"].astype(float), z_hit3=c["z_hit3"].astype(float))


def test_rcaeval_table_pairs_attribution_with_z_on_the_same_window():
    t = A.rcaeval_table(_cases(), ["system"], 300).set_index(["system", "detector"])
    r = t.loc[("OB", "iforest")]
    assert r["n_cases"] == 10 and r["n_cells"] == 5 and r["n_seeds"] == 2 and r["hit1"] == pytest.approx(0.2)
    assert r["z_hit1"] == pytest.approx(0.8) and r["diff_hit1"] == pytest.approx(-0.6)
    assert r["attribution_vs_z1"] == "worse" and r["chance_hit1"] == pytest.approx(0.1)
    assert r["early_share"] == 0.5 and r["early_hit1"] == pytest.approx(0.4) and r["later_hit1"] == 0.0
    z = t.loc[("OB", "zscore")]
    assert z["hit1"] == pytest.approx(0.9) and np.isnan(z["diff_hit1"]) and z["attribution_vs_z1"] == "n/a"
    assert ("all", "iforest") in t.index
    assert "1 worse" in A.rcaeval_caption(t.reset_index())


# ---------- C17: secondary analysis on "normal" entities ----------
def _alarm_rows():
    return [dict(dataset="d", detector="iforest", drift="none", variant=v, method=m, entity=e, seed=s, windows=10,
                 alarms=a)
            for m, v in (("no_retrain", "main"), ("adig", "main"), ("no_retrain", "frozen")) for s in (0, 1)
            for e, a in (("quiet", 0), ("half", 5), ("loud", 9 if m == "no_retrain" and v == "main" else 0),
                         ("once", s))]


def test_behaviour_is_per_seed_and_judged_by_no_retrain_main():
    b = A.behaviour(pd.DataFrame(_alarm_rows())).set_index(["entity", "seed"])["behaviour"]
    assert b[("quiet", 0)] == "silent" and b[("loud", 1)] == "flooding" and b[("half", 0)] == "normal"
    assert b[("once", 0)] == "silent" and b[("once", 1)] == "normal" and len(b) == 8


def test_normal_only_keeps_normal_units_of_every_method():
    beh = A.behaviour(pd.DataFrame(_alarm_rows()))
    rows = pd.DataFrame([dict(dataset="d", detector="iforest", drift="none", method=m, entity=e, seed=s)
                         for m in ("adig", "no_retrain") for s in (0, 1) for e in ("quiet", "half", "loud", "once")])
    kept = A.normal_only(rows, beh)
    assert set(zip(kept["entity"], kept["seed"])) == {("half", 0), ("half", 1), ("once", 1)}
    assert set(kept["method"]) == {"adig", "no_retrain"} and len(kept) == 6
    assert A.normal_only(rows.iloc[:0], beh).empty
    other = rows.assign(drift="mixed")  # no no_retrain run in that scenario: dropped
    assert A.normal_only(other, beh).empty
    note = A.kept_note(beh)
    assert "d: 3 of 8" in note and "2 of 4 entities" in note


def test_normal_tables_reuse_the_main_statistics():
    e = pd.DataFrame(_episodes("a", True) + _episodes("b", False))
    alarms = pd.DataFrame([dict(dataset="d", detector="iforest", drift="mixed", variant="main", method="no_retrain",
                                entity=f"e{i}", seed=0, windows=10, alarms=9 if i == 0 else 2) for i in range(6)])
    sub = A.normal_only(e, A.behaviour(alarms))
    assert sub["entity"].nunique() == 5
    grid = {"headline": {"variant": "v", "a": "a", "b": "b"}, "datasets": {"d": "lead"}}
    h = A.headline_table(sub, grid, 100)
    assert (h["auc_diff"] == 1.0).all() and (h["n_entities"] == 5).all()


def test_absorbed_per_seed_columns_share_units_with_lost():
    # one incident, paged by no_retrain only in seed 0, absorbed by the method there
    rows = []
    for seed, ref_paged in ((0, True), (1, False)):
        k = dict(dataset="d", detector="iforest", drift="mixed", variant="main", entity="e", seed=seed, label_id="L",
                 already_paging=False)
        rows.append(k | dict(method="no_retrain", paged=ref_paged, alarmed=ref_paged, adapted=False,
                             outcome="paged" if ref_paged else "missed"))
        rows.append(k | dict(method="m", paged=False, alarmed=False, adapted=True, outcome="missed"))
    t = A.absorbed_table(pd.DataFrame(rows), 50).set_index("method").loc["m"]
    assert t["absorbed"] == 1.0 and t["caught_by_no_retrain"] == 1
    assert t["absorbed_per_seed"] == 0.5 == t["lost"] and t["caught_by_no_retrain_per_seed"] == 0.5


def test_rq4_cputime_study_is_one_dataset_seed_and_drift_on_cpu():
    from scripts.run_all import expand, load_grid
    from scripts import run_experiment as rx
    configs, problems = expand(load_grid(), studies=["rq4_cputime", "rq4_cputime_iforest"])
    assert not problems and len(configs) == 24
    assert {(c["dataset"], c["drift"], c["seed"], c["variant"]) for c in configs} == {("exathlon", "mixed", 0, "cputime")}
    assert all(rx.resolve(c)["detector_args"].get("device", "cpu") == "cpu" and c["threads"] == 1 for c in configs)
    assert all("device" not in c.get("detector_args", {}) for c in configs if c["detector"] == "iforest")


def test_compact_table_formats_ci_and_escapes(tmp_path):
    r = {"auc": 0.5, "auc_lo": 0.25, "auc_hi": float("nan")}
    assert A.fmt(r, "auc") == "0.50" and A.fmt({"auc": 0.5, "auc_lo": 0.1, "auc_hi": 0.9}, "auc") == "0.50 [0.10, 0.90]"
    df = pd.DataFrame({"Dataset": ["a_b", "a_b", "c"], "Detector": ["x", "y", "y"], "v": ["1%", "2", "3"]})
    A.write_compact(df, tmp_path / "t", "cap <5", "t", None)
    tex = (tmp_path / "t.tex").read_text()
    assert r"a\_b & x & 1\% \\" in tex and r" & y & 2 \\" in tex and r"c & y & 3 \\" in tex
    assert r"cap $<$5" in tex and "toprule" not in tex


def test_vs_no_retrain_is_a_paired_difference():
    rows = []
    for i in range(6):
        for m, fp in (("no_retrain", 4), ("m", 1)):
            rows.append(dict(dataset="d", detector="iforest", drift="mixed", variant="main", method=m, entity=f"e{i}",
                             seed=0, **(dict.fromkeys(A.COUNTS, 0) | dict(false_pages_change=fp, days_change=2.0,
                                                                          days=2.0, false_pages=fp))))
    t = A.vs_no_retrain_table(pd.DataFrame(rows), 100).iloc[0]
    assert t["method"] == "m" and t["false_pages_per_day_change_diff"] == pytest.approx(-1.5)
    assert t["false_pages_per_day_change_diff_hi"] == pytest.approx(-1.5)


# ---------- round 1 (internal review M1-M4, S8) ----------
def _inc(method, seed, label, paged, already=False, alarmed=None, adapted=False, outcome=None):
    alarmed = paged if alarmed is None else alarmed
    return dict(dataset="d", detector="iforest", drift="mixed", variant="main", method=method, entity="e", seed=seed,
                label_id=label, paged=paged, already_paging=already, alarmed=alarmed, adapted=adapted,
                outcome=outcome or ("paged" if paged else "unpaged" if alarmed else "missed"))


def test_absorbed_on_fresh_incidents_and_suppressed():
    # L1 fresh and absorbed; L2 fresh and suppressed; L3 under a running no_retrain page, absorbed (all-basis only)
    rows = [_inc("no_retrain", 0, "L1", True), _inc("no_retrain", 0, "L2", True),
            _inc("no_retrain", 0, "L3", True, already=True),
            _inc("m", 0, "L1", False, adapted=True), _inc("m", 0, "L2", False, alarmed=True, outcome="suppressed"),
            _inc("m", 0, "L3", False, adapted=True)]
    t = A.absorbed_table(pd.DataFrame(rows), 50).set_index("method").loc["m"]
    assert t["fresh_caught_by_no_retrain_per_seed"] == 2 and t["absorbed_fresh_per_seed"] == 1
    assert t["suppressed_fresh_per_seed"] == 1 and t["lost_fresh_per_seed"] == 2 and t["absorbed_fresh_rate"] == 0.5
    assert t["absorbed_per_seed"] == 2 and t["caught_by_no_retrain_per_seed"] == 3
    assert t["ref_already_paging_share"] == pytest.approx(1 / 3) and np.isnan(t["already_paging_share"])


def test_fresh_page_delay_quantiles_and_refits():
    rows = [_counts(f"e{i}", 0, paged=1, incidents=2, false_pages=0) | dict(page_delay_fresh_minutes=[float(i)],
                                                                           refits=i) for i in range(10)]
    t = A.detection_table(pd.DataFrame(rows), 200).iloc[0]
    assert t["p50_page_delay_fresh_minutes"] == pytest.approx(4.5)
    assert t["p90_page_delay_fresh_minutes"] == pytest.approx(8.1)
    assert t["fresh_paged_incidents"] == 10 and t["refits_per_trace"] == 4.5


def test_incident_under_a_running_page_is_not_fresh():
    w = _windows()
    w.loc[2:8, ["is_alarm", "page"]] = True
    ep = pd.DataFrame(dict(onset=[2], last_alarm=[8], verdict=["incident"], closed_by=["gap"], start=[w["t_start"][2]],
                           judged_end=[w["t_end"][7]]))
    labels = pd.concat([_iv(w, 2, 3), _iv(w, 6, 6).assign(label_id="y")], ignore_index=True)
    inc = M.incident_table(w, ep, labels, 1).set_index("label_id")
    assert not inc.loc["x", "already_paging"] and inc.loc["y", "already_paging"]


def test_power_columns_and_signflip():
    e = pd.DataFrame(_episodes("a", True) + _episodes("b", False))
    e = pd.concat([e, e.assign(seed=1, status="no_score", p_drift=np.nan)], ignore_index=True)
    p = A.power_columns(e, "a", "b")
    assert p["seeds"] == 2 and p["seeds_auc_defined"] == 1 and p["seeds_no_scored_episode"] == 1
    assert p["drift_episodes_scored_per_seed"] == 3 and p["entities_auc_defined"] == 6 and p["entities_a_better"] == 6
    assert p["signflip_p"] == pytest.approx(2 / 64) and p["sign_test_p"] == pytest.approx(2 / 64)
    assert A.signflip_p(np.array([1.0, -1.0])) == 1.0 and np.isnan(A.signflip_p(np.array([])))


def _sig_episodes(method, n=6):
    rows = []
    for i in range(n):
        for k, (breadth, share, sign) in enumerate((("one_metric", 0.02, "up"), ("0.4", 0.4, "same"),
                                                    ("0.9", 0.9, "mixed"))):
            rows.append(dict(dataset="d", detector="iforest", drift="mixed", variant="v", method=method,
                             entity=f"e{i}", seed=0, truth="drift", status="scored", p_drift=0.2 + 0.3 * k,
                             counts_only=False, spread=share, coherence=0.1 if sign == "mixed" else 0.9,
                             persistence=3.0, kswin=np.nan, n_injected=1, inj_share=share, inj_breadth=breadth,
                             inj_sign=sign))
        rows.append(dict(rows[-1], truth="incident", p_drift=0.5, spread=0.5, persistence=6.0, n_injected=0,
                         inj_share=np.nan, inj_breadth=None, inj_sign=None))
    return rows


def test_construct_validity_tracks_injected_breadth_and_sign():
    e = pd.DataFrame(_sig_episodes("a") + _sig_episodes("b"))
    grid = {"headline": {"variant": "v", "a": "a", "b": "b"}}
    t = A.construct_table(e, grid, 100)
    r = t[t["method"] == "a"].set_index(["quantity", "bin"])
    assert r.loc[("spearman(spread, injected share)", "all"), "estimate"] == pytest.approx(1.0)
    assert r.loc[("spearman(coherence, one direction)", "all"), "estimate"] == pytest.approx(1.0)
    assert r.loc[("median spread", "0.9"), "estimate"] == 0.9 and np.isnan(r.loc[("median spread", "0.1"), "estimate"])
    assert r.loc[("median persistence: drift - incident", "class"), "estimate"] == -3.0
    assert r.loc[("median kswin: drift - incident", "class"), "missing_drift"] == 1.0
    assert r.loc[("AUC by breadth bin", "0.9"), "estimate"] == 1.0
    assert r.loc[("AUC by breadth bin", "one_metric"), "estimate"] == 0.0


def test_signature_columns_read_the_injection_log():
    ep = pd.DataFrame(dict(signature=['{"spread": 0.5, "coherence": NaN, "persistence": 2.0, "kswin": 1.0}', None],
                           change_ids=[np.array(["inj0"]), np.array(["inj0", "inj1"])]))
    ch = pd.DataFrame(dict(change_id=["inj0", "inj1"], share=[0.25, 0.5], breadth=[0.1, "one_metric"],
                           sign=["up", "mixed"]))
    s = A.signature_columns(ep, ch)
    assert s.loc[0, "spread"] == 0.5 and np.isnan(s.loc[0, "coherence"]) and s.loc[0, "inj_breadth"] == "0.1"
    assert s.loc[1, "n_injected"] == 2 and np.isnan(s.loc[1, "inj_share"])
    assert A.signature_columns(ep, ch.drop(columns="share"))["n_injected"].eq(0).all()  # no injection log


@pytest.mark.skipif(not (Path(__file__).parents[1] / "data/processed/exathlon/series.parquet").exists(),
                    reason="exathlon not prepared")
def test_cadence_in_minutes_on_exathlon():
    grid = A.load_grid()
    grid = dict(grid, datasets={"exathlon": "lead"})
    r = A.cadence_table(grid).iloc[0]
    assert r["step_minutes"] == pytest.approx(5 / 60) and r["window_minutes"] == pytest.approx(32 * 5 / 60)
    assert r["verdict_wait_minutes"] == pytest.approx(5 * 8 * 5 / 60)
    assert r["post_change_horizon_minutes"] == pytest.approx(50 * 8 * 5 / 60)
    assert r["new_load_ramp_minutes"] == "excluded"


def test_study_kind_and_nonzero_effects():
    assert A.study_kind("thr50", {"variant": "thr50"}) == A.POST_HOC
    assert A.study_kind("x", {"variant": "y", "post_hoc": True}) == A.POST_HOC
    assert A.study_kind("sens_q95", {"variant": "q95"}) == "sensitivity"
    assert A.study_kind("drop_kswin", {"variant": "frozen-nokswin"}) == "ablation"
    base = dict(kind="ablation", study="s", dataset="d", detector="iforest", drift="mixed", method="adig",
                variant="v", reference="main", status="scored")
    abl = pd.DataFrame([base | dict(auc_diff=0.1, auc_diff_lo=0.05, auc_diff_hi=0.2, event_f1_page_diff=0.0,
                                    event_f1_page_diff_lo=-0.1, event_f1_page_diff_hi=0.1),
                        base | dict(study="t", auc_diff=-0.1, auc_diff_lo=-0.2, auc_diff_hi=-0.01,
                                    event_f1_page_diff=0.0, event_f1_page_diff_lo=np.nan,
                                    event_f1_page_diff_hi=np.nan),
                        base | dict(study="u", status="missing runs")])
    eff = A.nonzero_effects(abl)
    assert list(eff["study"]) == ["s", "t"] and set(eff["metric"]) == {"auc"} and A.n_intervals(abl) == 3
    assert "[0.050, 0.200]" in A.c_effects(eff).iloc[0]["Diff [95%]"]


def test_posthoc_table_puts_variant_beside_reference():
    grid = {"studies": {"main": {"variant": "main", "methods": ["adig"]},
                        "thr50": {"variant": "thr50", "methods": ["adig"], "reference": "main"}}}
    k = dict(dataset="d", detector="iforest", drift="mixed", method="adig")
    det = pd.DataFrame([k | dict(variant=v, refits_per_trace=r, false_pages_per_day_change=1.0,
                                 paged_normal_share_change=s, event_f1_page=0.5)
                        for v, r, s in (("main", 0.1, 0.6), ("thr50", 3.0, 0.3))])
    absorbed = pd.DataFrame([k | dict(variant=v, absorbed_fresh_per_seed=a, fresh_caught_by_no_retrain_per_seed=5.0,
                                      suppressed_fresh_per_seed=0.0) for v, a in (("main", 0.0), ("thr50", 2.0))])
    abl = pd.DataFrame([k | dict(study="thr50", variant="thr50", paged_normal_share_change_diff=-0.3,
                                 paged_normal_share_change_diff_lo=-0.4, paged_normal_share_change_diff_hi=-0.2)])
    t = A.posthoc_table(grid, det, absorbed, abl).set_index("role")
    assert t.loc["post hoc", "refits_per_trace"] == 3.0 and t.loc["reference", "absorbed_fresh_per_seed"] == 0.0
    assert t.loc["post hoc", "paged_normal_share_change_diff"] == -0.3
    assert np.isnan(t.loc["reference", "paged_normal_share_change_diff"])
    assert (t["kind"] == A.POST_HOC).all() and "Variant" in A.c_posthoc(t.reset_index())


# ---------- round 2 (internal review round 2 M1-M4, M6, M7) ----------
def test_gained_fresh_ignores_pages_already_running():
    rows = [_inc("no_retrain", 0, "L1", False), _inc("no_retrain", 0, "L2", False),
            _inc("m", 0, "L1", True), _inc("m", 0, "L2", True, already=True)]
    t = A.absorbed_table(pd.DataFrame(rows), 50).set_index("method").loc["m"]
    assert t["gained"] == 2 and t["gained_fresh_per_seed"] == 1 and t["lost_fresh_per_seed"] == 0
    cell = A.c_absorbed(pd.DataFrame([t.to_dict() | dict(method="m", dataset="exathlon", detector="iforest",
                                                         drift="mixed", variant="main")]), ["exathlon"])
    assert cell.iloc[0, 1] == "0.0 / 0.0 (0.0); 0.0; +1.0"


def test_headline_reports_absolute_aucs_and_no_test_on_one_unit_rows():
    e = pd.DataFrame(_episodes("a", True) + _episodes("b", False))
    e = pd.concat([e, e.assign(dataset="ibmconsole")], ignore_index=True)
    grid = {"headline": {"variant": "v", "a": "a", "b": "b"}, "datasets": {"d": "lead", "ibmconsole": "lead"}}
    t = A.headline_table(e, grid, 100).set_index("dataset")
    assert t.loc["d", "auc_a"] == 1.0 and t.loc["d", "auc_b"] == 0.0 and t.loc["d", "auc_a_lo"] == 1.0
    assert t.loc["d", "signflip_p"] == pytest.approx(2 / 64) and t.loc["d", "signflip_min_p"] == pytest.approx(2 / 64)
    for name in ("ibmconsole", A.POOLED):
        assert np.isnan(t.loc[name, "signflip_p"]) and np.isnan(t.loc[name, "sign_test_p"])


def test_paged_before_end_counts_pages_sent_while_the_incident_ran():
    from types import SimpleNamespace
    assert A.COUNT_METRICS["paged_before_end_share"](SimpleNamespace(paged_before_end=1, incidents=4)) == 0.25
    assert "paged_before_end" in A.COUNTS and "paged_normal" in A.COUNTS


def test_incident_durations_count_each_interval_once(tmp_path, monkeypatch):
    d = tmp_path / "data/processed/x"
    d.mkdir(parents=True)
    t = pd.Timestamp("2024-01-01")
    pd.DataFrame(dict(entity=["a", "b", "a", "a"], label_id=["1", "1", "2", "3"],
                      start=[t, t, t + pd.Timedelta(hours=5), t + pd.Timedelta(hours=9)],
                      end=[t + pd.Timedelta(minutes=30), t + pd.Timedelta(minutes=30),
                           t + pd.Timedelta(hours=8), pd.NaT])).to_parquet(d / "labels.parquet")
    monkeypatch.setattr(A, "ROOT", tmp_path)
    r = A.incident_durations("x", 160)
    assert r["incidents_distinct"] == 3 and r["incident_median_minutes"] == 30
    assert r["incident_share_shorter_than_window"] == pytest.approx(2 / 3)


def test_multiplicity_counts_per_family():
    abl = pd.DataFrame(dict(kind=["ablation", "ablation", "sensitivity", A.POST_HOC],
                            x_diff_lo=[0.1, -0.1, np.nan, -0.5], x_diff_hi=[0.2, 0.1, np.nan, -0.1]))
    vs = pd.DataFrame(dict(y_diff_lo=[0.1, -1.0], y_diff_hi=[0.3, 1.0]))
    m = A.multiplicity_table(abl, vs).set_index("family")
    assert (m.loc["ablation", "excluding_zero"], m.loc["ablation", "intervals"]) == (1, 2)
    assert m.loc["sensitivity", "intervals"] == 0 and m.loc[A.POST_HOC, "excluding_zero"] == 1
    assert (m.loc["RQ2 vs no_retrain", "excluding_zero"], m.loc["RQ2 vs no_retrain", "intervals"]) == (1, 2)


def test_kswin_missing_by_truth_class():
    e = pd.DataFrame(_sig_episodes("a")).assign(variant="frozen")
    e.loc[e.index[:3], "kswin"] = 1.0  # e0's three drift episodes have a flag
    r = A.kswin_missing_table(e, ["frozen"]).iloc[0]
    assert r["episodes_drift"] == 18 and r["kswin_missing_drift"] == pytest.approx(15 / 18)
    assert r["kswin_missing_incident"] == 1.0
    assert A.kswin_missing_table(e.assign(kswin=np.nan), ["frozen"]).empty  # a method with no flag at all


def test_drift_none_table_joins_detection_rq2_and_alarm_share():
    k = dict(dataset="exathlon", detector="iforest", variant="main")
    det = pd.DataFrame([k | dict(drift=dr, method=m, page_recall=0.5, event_f1_page=0.4, incidents=3.0,
                                 fresh_paged_incidents=1.0) for dr in ("none", "mixed") for m in ("no_retrain", "adig")])
    absorbed = pd.DataFrame([k | dict(drift=dr, method="adig", lost_fresh_per_seed=1.0,
                                      fresh_caught_by_no_retrain_per_seed=2.0) for dr in ("none", "mixed")])
    alarms = pd.DataFrame([k | dict(drift=dr, method="no_retrain", entity="e", seed=0, windows=10, alarms=a)
                           for dr, a in (("none", 1), ("mixed", 4))])
    t = A.drift_none_table(det, absorbed, alarms, ["exathlon"]).set_index(["method", "drift"])
    assert t.loc[("adig", "none"), "lost_fresh_per_seed"] == 1.0
    assert t.loc[("no_retrain", "mixed"), "no_retrain_median_alarm_share"] == 0.4
    c = A.c_nodrift(t.reset_index())
    assert len(c) == 4 and c.iloc[0]["Fresh lost / caught"] == "1.0 / 2.0"


def test_bar_figure_is_printed_at_page_width(tmp_path):
    df = pd.DataFrame([dict(dataset=d, detector=det, drift="mixed", method=m, auc=0.6, auc_lo=0.5, auc_hi=0.7)
                       for d in ("exathlon", "ibmconsole", "nab") for det in ("iforest", "conv_ae")
                       for m in ("adig", "rawsig")])
    assert A.bar_figure(df, "auc", tmp_path / "f.pdf", "t", None)
    head = (tmp_path / "f.pdf").read_bytes()
    assert b"/MediaBox [ 0 0 496.8" in head  # 6.9 in wide (the text width)
    assert not A.bar_figure(df.assign(auc=np.nan), "auc", tmp_path / "g.pdf", "t", None)


def test_baseline_verdict_holds_through_quiet_windows():
    """Reviewer M1: a baseline that pages every alarm is an 'incident' classifier; a quiet window inside the
    episode at the decision age must not turn its verdict into 'none'."""
    w = pd.DataFrame({"idx": range(6), "retrained": False, "p_drift": np.nan,
                      "verdict": ["incident", "incident", "none", "none", "none", "none"]})
    ep = pd.DataFrame({"onset": [0], "last_alarm": [1], "closed_by": ["gap"]})
    s = M.episode_scores(w, ep, 4, 3)
    assert s["verdict"].tolist() == ["incident"]
    r = M.accuracy(["incident", "incident"], ["drift", "incident"])
    assert r["balanced_accuracy"] == 0.5
