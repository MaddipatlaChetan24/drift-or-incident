"""Paper-sized tables from the saved analysis/tables/*.csv (no recomputation).

Reuses the compact-table functions of analysis/make_all.py, with two changes for the paper: a value or interval
bound that is not zero is never printed as 0.00 (more decimals instead), and captions use plain names.
    .venv/bin/python -I paper/tables/build.py
"""
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis import make_all as A  # noqa: E402

OUT = Path(__file__).parent
NAMES = {"exathlon": "Exathlon", "ibmconsole": "IBM Console", "mscloud": "Microsoft", "nab": "NAB",
         "lead datasets pooled": "Lead, pooled", "iforest": "IF", "conv_ae": "AE"}
HEAD = {"False pages/day after change": "False pages/day", "Median page delay (min)": "Page delay (min)",
        "Event F1 (pages)": "Event F1", "Delta false pages/day after change": "Diff. false pages/day (change)",
        "Delta false pages/day": "Diff. false pages/day (all)", "Delta event F1": "Diff. event F1",
        "Delta AUC": "Diff. AUC", "AUC(ADIG) - AUC(RawSig)": "AUC(ADIG) $-$ AUC(RawSig)",
        "Scored entity-seeds": "Scored units", "Counts-only entity-seeds": "Counts-only units",
        "Undecided ADIG / RawSig": "Undecided (ADIG / RawSig)", "Drift / incident eps. per seed": "Drift / incident eps.",
        "Never alarm (some seed)": "Never (some seed)", "Median alarm share": "Median share",
        "Paged share of normal time after change": "Paged share (change)", "AUC ADIG": "AUC(ADIG)",
        "AUC RawSig": "AUC(RawSig)",
        "Delta paged share after change": "Diff. paged share (change)"}
KEY = "IF: Isolation Forest (TreeSHAP); AE: convolutional autoencoder (reconstruction error)."
CI = ("Brackets: 95\\% entity-bootstrap interval; none for IBM Console (one bootstrap unit), for fewer than five "
      "units, or where undefined.")
CI_SUPP = ("Brackets: 95\\% interval on entity bootstrap; none for IBM Console (single bootstrap unit), fewer than five "
           "units, or where not defined.")


def num(x: float, d: int) -> str:
    """d decimals, but a non-zero value never shows as zero."""
    if x != 0 and round(x, d) == 0:
        d = -math.floor(math.log10(abs(x)))
    return f"{x:.{d}f}"


def fmt(r, col, d=2, scale=1.0):
    v = r.get(col, float("nan"))
    if v is None or not math.isfinite(float(v)):
        return "--"
    out = num(float(v) * scale, d)
    lo, hi = r.get(f"{col}_lo"), r.get(f"{col}_hi")
    if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
        out += f" [{num(float(lo) * scale, d)}, {num(float(hi) * scale, d)}]"
    return out


A.fmt = fmt  # the compact functions look fmt up at call time


def c_rcaeval(df):
    f2 = lambda r, c: "--" if pd.isna(r[c]) else f"{r[c]:.2f}"  # noqa: E731
    return A._rows(df, {"System": "system", "Detector": "detector", "Cases": "n_cases",
                        "hit@1": lambda r: fmt(r, "hit1"), "z hit@1": lambda r: f2(r, "z_hit1"),
                        "Diff @1": lambda r: fmt(r, "diff_hit1"), "hit@3": lambda r: f2(r, "hit3"),
                        "z hit@3": lambda r: f2(r, "z_hit3"), "Diff @3": lambda r: fmt(r, "diff_hit3")})


def c_runtime(df):
    return A._rows(df.sort_values(["detector", "method"]), {
        "Detector": "detector", "Method": "method",
        "ms/window": lambda r: fmt(r, "seconds_per_window", 2, 1e3),
        "Refit ms/window": lambda r: fmt(r, "seconds_refit_per_window", 1, 1e3),
        "Refits per trace": lambda r: fmt(r, "n_refits", 1),
        "Mean peak RSS (MB)": lambda r: fmt(r, "peak_rss_mb_process", 0)})


def c_cadence(df):
    """Lead datasets only: the univariate series differ in sampling step, so one row per dataset would mislead."""
    g = lambda v: f"{float(v):.4g}"  # noqa: E731
    return A._rows(df[df["role"] == "lead"], {
        "Dataset": "dataset", "Step (min)": lambda r: g(r["step_minutes"]),
        "Window (min)": lambda r: g(r["window_minutes"]), "Stride (min)": lambda r: g(r["stride_minutes"]),
        "Verdict wait (min)": lambda r: g(r["verdict_wait_minutes"]),
        "After change (min)": lambda r: g(r["post_change_horizon_minutes"]),
        "Injected ramp (min)": "injected_ramp_minutes", "Injected hold (min)": "injected_hold_minutes",
        "Load ramp (min)": "new_load_ramp_minutes",
        "Incidents": lambda r: f"{r['incidents_distinct']:.0f}",
        "Incident median / p75 (min)": lambda r: f"{g(r['incident_median_minutes'])} / {g(r['incident_p75_minutes'])}",
        "Incidents shorter than a window": lambda r: f"{r['incident_share_shorter_than_window']:.2f}"})


def c_construct(df):
    d = df[df["dataset"].isin(A.LEAD_ONLY) & (df["drift"] == "mixed")]
    q = {"Spearman(spread, injected share)": "spearman(spread, injected share)",
         "Spearman(coherence, one direction)": "spearman(coherence, one direction)",
         "Median spread, drift - incident": "median spread: drift - incident",
         "Median coherence, drift - incident": "median coherence: drift - incident",
         "Median persistence, drift - incident": "median persistence: drift - incident"}
    rows = []
    for (ds, det, m), g in d.groupby(["dataset", "detector", "method"], sort=True):
        r = {"Dataset": ds, "Detector": det, "Method": m}
        for head, name in q.items():
            x = g[g["quantity"] == name]
            r[head] = fmt({"e": x["estimate"].iloc[0], "e_lo": x["lo"].iloc[0], "e_hi": x["hi"].iloc[0]}, "e") \
                if len(x) else "--"
        rows.append(r)
    return pd.DataFrame(rows)


def c_posthoc(df):
    d = df[df["drift"] == "mixed"].sort_values(["study", "dataset", "detector", "role"], ascending=[True, True, True, True])
    return A._rows(d, {
        "Study": lambda r: "threshold 0.5" if r["study"] == "thr50" else "0.5, no masking",
        "Dataset": "dataset", "Detector": "detector", "Variant": "variant",
        "Refits/trace": lambda r: fmt(r, "refits_per_trace", 1),
        "Fresh absorbed / caught (suppr.)": lambda r: f"{r['absorbed_fresh_per_seed']:.1f} / "
                                                      f"{r['fresh_caught_by_no_retrain_per_seed']:.1f} "
                                                      f"({r['suppressed_fresh_per_seed']:.1f})",
        "All absorbed / caught": lambda r: f"{r['absorbed_per_seed']:.1f} / {r['caught_by_no_retrain_per_seed']:.1f}",
        "False pages/day (change)": lambda r: fmt(r, "false_pages_per_day_change"),
        "Paged share (change)": lambda r: fmt(r, "paged_normal_share_change"),
        "Diff. paged share vs ref.": lambda r: fmt(r, "paged_normal_share_change_diff")})


def c_deletion(df):
    rows = []
    for (s, m, k), g in df.groupby(["system", "method", "k"], sort=True):
        a, z = g[g["ranking"] == "attribution"].iloc[0], g[g["ranking"] == "zscore"].iloc[0]
        rows.append({"System": s, "Detector": m, "k": k, "Alarms": int(a["n"]),
                     "Cleared: attribution": f"{a['cleared']:.2f}", "Cleared: same-window z": f"{z['cleared']:.2f}",
                     "Cleared: random": f"{a['cleared_random']:.2f}",
                     "Share beating random: attribution / z": f"{a['share_beaten']:.2f} / {z['share_beaten']:.2f}",
                     "Same top-k set": f"{a['same_top_set']:.2f}"})
    return pd.DataFrame(rows)


def c_multiplicity(df):
    return A._rows(df, {"Family": "family", "Intervals excluding zero": "excluding_zero",
                        "Intervals computed": "intervals", "Source": "source"})


lead = lambda d: d[d["dataset"].isin(A.LEAD_ONLY)]  # noqa: E731
second = lambda d: d[d["dataset"].isin(A.SECONDARY)]  # noqa: E731
# Reviewer M19: name each contrast (variant minus reference) instead of the bare method.
abl = lambda d, kind: A.c_ablations(d.assign(method=d["method"] + " " + d["variant"] + " minus " + d["method"] + " "  # noqa: E731
                                             + d["reference"]), kind)


def c_headline(df):
    """A.c_headline with the reviewer's denominators (M3, M4): the mean of per-entity AUC differences with the
    entities it rests on, and seeds with an AUC / seeds with a fitted gate / seeds run."""
    if "truth_basis" not in df:
        df = df.assign(truth_basis=A.TRUTH_PRIMARY)
    n = lambda r, c, f="{:.1f}": f.format(r[c]) if c in r and pd.notna(r[c]) else "--"  # noqa: E731
    runs = len(A.load_grid(A.GRID)["seeds"])
    return A._rows(df.sort_values(["drift", "detector", "dataset", "truth_basis"]), {
        "Detector": "detector", "Dataset": "dataset", "Drift": "drift", "Truth": "truth_basis",
        "AUC(ADIG) - AUC(RawSig)": lambda r: fmt(r, "auc_diff"),
        "AUC ADIG": lambda r: fmt(r, "auc_adig"), "AUC RawSig": lambda r: fmt(r, "auc_rawsig"),
        "Entity mean diff (n)": lambda r: f"{fmt(r, 'entity_auc_diff_mean')} ({n(r, 'entities_auc_defined', '{:.0f}')})",
        "Entities": "n_entities", "Scored units": "scored_entity_seeds",
        "Drift / incident eps. per seed": lambda r: f"{n(r, 'drift_episodes_scored_per_seed')} / "
                                                    f"{n(r, 'incident_episodes_scored_per_seed')}",
        "Seeds: AUC / fitted / run": lambda r: f"{n(r, 'seeds_auc_defined', '{:.0f}')} / {n(r, 'seeds', '{:.0f}')} / {runs}",
        "Sign-flip p": lambda r: n(r, "signflip_p", "{:.2f}"),
        "Undecided ADIG / RawSig": lambda r: f"{r['undecided_share_adig']:.2f} / {r['undecided_share_rawsig']:.2f}"})

one = lambda r, c: "--" if pd.isna(r[c]) else f"{r[c]:.1f}"  # noqa: E731
FRESH = lambda r: "--" if pd.isna(r["lost"]) else (f"{r['absorbed']:.1f} / {r['suppressed']:.1f} / {r['lost']:.1f} "  # noqa: E731
                                                  f"of {r['fresh_caught']:.1f}")
GATE_NAMES = {"5 (paper)": "5 (main setting)", "2, threshold 0.5": "2, gate threshold 0.5", "5, threshold 0.5": "5, gate threshold 0.5",
              "5, coordinated": "5, coordinated drift", "2, coordinated": "2, coordinated drift"}
COND_NAMES = {"margin 0 (paper)": "margin 0 (main setting)", "paper": "main setting", "minimum 3": "minimum 3 episodes",
              "minimum 2": "minimum 2 episodes", "coordinated": "coordinated drift"}


def cond_name(v: str) -> str:
    return COND_NAMES.get(v, v.replace("coordinated, ", "coordinated drift, "))


def c_gate(df, keep=None):
    df = df[df["minimum"].isin(keep)] if keep else df
    order = list(dict.fromkeys(df["minimum"]))
    df = df.sort_values(["dataset", "detector", "minimum"], key=lambda c: c.map(order.index) if c.name == "minimum" else c)
    return A._rows(df, {
        "Dataset": "dataset", "Detector": "detector", "Minimum episodes per class": lambda r: GATE_NAMES.get(r["minimum"], r["minimum"]),
        "Units without a fitted gate": lambda r: f"{r['units_unfitted']} of {r['units']}",
        "Undecided episodes": lambda r: one(r, "undecided"), "Refits per unit": lambda r: one(r, "refits_per_unit"),
        "Drift judged drift": lambda r: f"{r['drift_judged_drift']:.1f} of {r['drift_fitted']:.1f}",
        "Incidents judged drift": lambda r: f"{r['incident_judged_drift']:.1f} of {r['incident_fitted']:.1f}",
        "Fresh incidents absorbed / suppressed / lost": FRESH})


def c_conditions(df, methods=("adig",)):
    fit = pd.read_csv(ROOT / "analysis/tables/revision2_auc.csv").set_index(["condition", "dataset", "detector"])["units_fitted"]
    auc = {"margin 0 (paper)": "paper", "coordinated, margin 0": "coordinated"}
    ref = df[df["method"] == "no_retrain"].set_index(["condition", "dataset", "detector"])["false_pages_per_day_change"]
    key = lambda r: (r["condition"], r["dataset"], r["detector"])  # noqa: E731
    order = list(dict.fromkeys(df["condition"]))
    d = df[df["method"].isin(methods)].sort_values(["dataset", "detector", "condition", "method"],
                                                   key=lambda c: c.map(order.index) if c.name == "condition" else c)
    cols = {"Dataset": "dataset", "Detector": "detector", "Condition": lambda r: cond_name(r["condition"])}
    if len(methods) > 1:
        cols["Method"] = "method"
    else:
        cols |= {"Units flooding / silent": lambda r: f"{r['units_flooding']} / {r['units_silent']} of {r['units']}",
                 "Units with a fitted gate": lambda r: f"{fit[(auc.get(r['condition'], r['condition']), r['dataset'], r['detector'])]}"}
    return A._rows(d, cols | {
        "False pages/day, no retraining": lambda r: f"{ref[key(r)]:.2f}",
        "Diff. false pages/day": lambda r: fmt(r, "false_pages_per_day_change_diff"),
        "Diff. paged share": lambda r: fmt(r, "paged_normal_share_change_diff"),
        "Fresh incidents absorbed / suppressed / lost": FRESH})


def c_auc(df):
    n = lambda r, c, d=2: "--" if pd.isna(r[c]) else f"{r[c]:.{d}f}"  # noqa: E731
    order = list(dict.fromkeys(df["condition"]))
    df = df.sort_values(["dataset", "detector", "condition"], key=lambda c: c.map(order.index) if c.name == "condition" else c)
    return A._rows(df, {
        "Dataset": "dataset", "Detector": "detector", "Condition": lambda r: cond_name(r["condition"]),
        "Fitted units": lambda r: f"{r['units_fitted']} of {r['units']}",
        "Drift / incident eps., all seeds": lambda r: f"{n(r, 'drift_total', 0)} / {n(r, 'incident_total', 0)}",
        "Chance SD": lambda r: n(r, "chance_sd"), "AUC(ADIG)": lambda r: n(r, "auc_adig"), "AUC(RawSig)": lambda r: n(r, "auc_rawsig"),
        "Difference": lambda r: fmt(r, "auc_diff"),
        "Sign-flip p (lowest possible)": lambda r: "--" if pd.isna(r["signflip_p"]) else f"{n(r, 'signflip_p')} ({n(r, 'signflip_min_p')})",
        "Holm p": lambda r: n(r, "signflip_p_holm")})


def c_fitted(df):
    return A._rows(df.sort_values(["dataset", "detector"], kind="stable"), {
        "Dataset": "dataset", "Detector": "detector", "Minimum episodes per class": lambda r: GATE_NAMES.get(r["minimum"], r["minimum"]),
        "Gate": "gate", "Units": "units", "False pages/day, no retraining": lambda r: f"{r['no_retrain_false_pages_per_day_change']:.2f}",
        "Diff. false pages/day": lambda r: fmt(r, "false_pages_per_day_change_diff"),
        "Diff. paged share": lambda r: fmt(r, "paged_normal_share_change_diff"),
        "Fresh incidents absorbed / suppressed / lost": FRESH})


COUNTS = ("Fresh incidents: those that no retraining under the same detector threshold paged while no page was running; "
          "absorbed, suppressed and lost for any reason, of all fresh ones. Counts are means per seed, summed over units.")
MARGIN = ("Margin k: every alarm threshold is raised to t + k(t - median), with t the 0.99 order statistic of the calibration "
          "scores and the median of the same scores.")
# (output name, source csv, function, caption)
TABLES = [
    ("detection", "detection", lambda d: A.c_detection(d, A.LEAD_ONLY),
     "Detection on the lead datasets (injected drift, mixed scenario; all methods adapt as they choose). A page is one "
     "run of paged windows. Event F1 is computed on pages. False pages per day and the paged share of normal (incident-"
     "free) windows are counted in the period after an injected change. Fresh page delay: incident start to first "
     "page, over incidents that began while no page was running; mean over seeds of the median pooled over entities, each method over its own incidents (unpaired)."),
    ("detection_secondary", "detection", lambda d: A.c_detection(d, A.SECONDARY),
     "Detection on the univariate secondary datasets (mixed drift scenario)."),
    ("detection_normal", "detection_normal", lambda d: A.c_detection(d, A.LEAD_ONLY),
     "Detection on lead-dataset units where no retraining neither floods nor stays silent (secondary analysis)."),
    ("rq2_vs_no_retrain", "rq2_vs_no_retrain", lambda d: A.c_vs_no_retrain(lead(d)),
     "Each method minus no retraining, paired over entities, lead datasets, mixed drift scenario. Negative false-page "
     "differences mean fewer false pages than no retraining."),
    ("rq2_vs_no_retrain_secondary", "rq2_vs_no_retrain", lambda d: A.c_vs_no_retrain(second(d)),
     "Each method minus no retraining, paired over entities, univariate secondary datasets."),
    ("rq2_absorbed", "rq2_absorbed", lambda d: A.c_absorbed(d, A.LEAD_ONLY),
     "Absorbed incidents, lead datasets, mixed drift scenario, among fresh incidents: those that no retraining paged "
     "while no page was already running. Cell: fresh absorbed / fresh caught by no retraining (fresh suppressed); "
     "fresh lost; +fresh gained, mean counts per seed, summed over entities. Absorbed: no alarm from the method, "
     "which had adapted by then. Suppressed: alarmed, judged drift, never paged. Lost: paged by no retraining and not "
     "by the method, for any reason (absorbed + suppressed + other). Gained: paged fresh by the method only. Counts "
     "only, no test."),
    ("rq2_absorbed_secondary", "rq2_absorbed", lambda d: A.c_absorbed(d, A.SECONDARY),
     "Absorbed incidents, univariate secondary datasets. Cell as in the lead-dataset table."),
    ("rq2_absorbed_all", "rq2_absorbed", lambda d: A.c_absorbed_all(d, A.LEAD_ONLY),
     "Absorbed incidents on the secondary basis, lead datasets: every incident no retraining paged, including those "
     "that began under a running page. Cell: absorbed / caught by no retraining (lost: paged by no retraining but not "
     "by the method, for any reason), mean counts per seed."),
    ("rq2_absorbed_normal", "rq2_absorbed_normal", lambda d: A.c_absorbed(d, A.LEAD_ONLY),
     "Absorbed incidents on units where no retraining neither floods nor stays silent (secondary analysis). Cell as "
     "in the lead-dataset table."),
    ("rq1_headline", "rq1_headline", c_headline,
     "Headline test: AUC of ADIG without change alignment minus AUC of RawSig, on the same episodes of a frozen "
     "detector. Only entity-seed units whose gate pool held five episodes of each class are scored; the others are "
     "counted. Truth: episode class at the verdict (primary) or over the whole episode (sensitivity). "
     "AUC ADIG, AUC RawSig: each gate alone on the same units. Seeds with AUC: of the seeds with a scored unit; the "
     "seed mean averages only these. Sign-flip p-value: exact permutation test of the difference in AUCs for each entity, not the main test; "
     "with n entities, it cannot be less than 2/2^n; not computed for IBM Console and for the combined rows "
     "since their samples are not independent. Undecided: share of episodes without a verdict."),
    ("rq1_headline_normal", "rq1_headline_normal", c_headline,
     "Headline test on units where no retraining neither floods nor stays silent (secondary analysis)."),
    ("rq1_drift_vs_incident", "rq1_drift_vs_incident", lambda d: A.c_rq1(lead(d)),
     "Drift (positive class) against incident episodes, frozen detector, mixed drift scenario, lead datasets. ADIG "
     "includes change alignment and is scored only on units with a fitted gate, so its episodes are a subset of those "
     "of the other methods. ADWIN and no retraining have no continuous score."),
    ("rq3_rcaeval", "rq3_rcaeval", c_rcaeval,
     "Root-cause service on RCAEval RE1: hit@k of the attribution ranking, of a z-score ranking of "
     "the same alarm window (z), and their paired difference. The zscore rows rank the first window wholly after "
     "the labeled fault start without any detector (oracle-timed). Brackets: 95% bootstrap over the 25 (service, "
     "fault type) cells per system, 75 in all; seeds are averaged within a case."),
    ("rq3_rcaeval_fault", "rq3_rcaeval_fault", None,
     "Root-cause service on RCAEval RE1 by fault type (secondary). Brackets: 95% bootstrap over the (service, "
     "fault type) cells, five repeated cases each."),
    ("rq3_faithfulness", "rq3_faithfulness", A.c_faith,
     "Deletion test on the first window of each ADIG alarm episode (mixed drift scenario): score drop when the top-k "
     "attributed metrics are replaced, minus the mean drop for random k-subsets, relative to the window score; and the "
     "share of random k-subsets whose drop the top-k deletion exceeded, averaged over episodes. For the autoencoder "
     "this is an implementation sanity check, not evidence of faithfulness."),
    ("rq4_runtime", "rq4_runtime", c_runtime,
     "Cost per stream window on an idle laptop CPU (one thread; Exathlon, 10 traces, seed 0, mixed drift scenario). "
     "ms/window: scoring, attribution and policy; refit time is spread over the stream windows. Memory: peak resident "
     "set size of the whole process, mean over traces. Brackets: 95% bootstrap over traces."),
    ("ablations", "ablations", lambda d: abl(lead(d), "ablation"),
     "Ablations minus their reference, lead datasets, mixed drift scenario. nomask: ADIG without masking against "
     "ADIG; frozen-no*: ADIG on a frozen detector without one gate input against ADIG with all inputs."),
    ("ablations_secondary", "ablations", lambda d: abl(second(d), "ablation"),
     "Ablations minus their reference, univariate secondary datasets. Since spread and coherence lack definition "
     "with respect to one metric, their omission changes nothing."),
    ("sensitivity", "ablations", lambda d: abl(d, "sensitivity"),
     "Threshold quantile (0.95, 0.995) and decision age (3, 12 windows) minus the main setting (0.99, 6 windows), "
     "mixed drift scenario."),
    ("cadence", "cadence", c_cadence,
     "Time scale of the lead datasets, in minutes. Verdict wait: from the end of an episode's first alarmed window to "
     "the window at which every verdict is read. After change: the period counted as after an injected change (50 "
     "windows). Injected ramp and hold: mixed scenario, test stream. Load ramps are not injected into Exathlon."),
    ("construct_validity", "construct_validity", c_construct,
     "Signature characteristics: Do they trace the injection? Headline variant (frozen detector, no change alignment), "
     "lead datasets, mixed scenario. Spearman correlation of spread with the injected share of metrics, and of "
     "coherence with a one-direction change (up, down or same, against mixed), over drift episodes caused by one "
     "injection; and the difference of class medians, drift minus incident. The hypothesis expects all of them to "
     "be positive. Brackets: 95% entity-bootstrap interval (episodes pooled over seeds within an entity); none for "
     "IBM Console."),
    ("posthoc_thr50", "posthoc_thr50", c_posthoc,
     "Post hoc, exploratory: ADIG with the gate threshold set to 0.5, decided after all main results were seen, with "
     "its reference (main: the default rule; for the no-masking study, the 0.5 variant with masking). "
     "Absorbed counts are per seed; the all-incident basis includes incidents under a running page."),
    ("effects_nonzero", "effects_nonzero", A.c_effects,
     "Every ablation, sensitivity and post-hoc difference whose 95% entity-bootstrap interval excludes zero (none "
     "selected). Exploratory: more than 100 intervals were computed in total."),
    ("rcaeval_deletion", ROOT / "results/rcaeval/deletion_summary.csv", c_deletion,
     "Deletion test on RCAEval RE1 at the explained alarm window (case-seed pairs). Cleared: share of alarms whose "
     "score falls to or below the threshold after the k top metrics are replaced, for the attribution ranking, the "
     "same-window z-score ranking and the mean over random k-subsets. Share beating random: mean share of random "
     "k-subsets whose score drop the ranking exceeded. Same top-k set: share of alarms where both rankings pick the "
     "same k metrics. For the autoencoder the test is a sanity check, not evidence of faithfulness."),
    ("drift_none_vs_mixed", "drift_none_vs_mixed", A.c_nodrift,
     "Lead datasets without injected drift (none, the only condition with no simulation) and with it (mixed), "
     "variant main. Paged share: share of normal time paged. Paged before end: share of incidents first paged while "
     "they still ran. Fresh lost / caught: as in the absorbed-incident table. Median alarm share: no retraining, "
     "median over entities."),
    ("multiplicity", "multiplicity", c_multiplicity,
     "Number of 95% intervals computed per family and how many exclude zero. None is adjusted for multiplicity; "
     "all but the headline are exploratory."),
    ("kswin_missing", "kswin_missing", None,
     "Share of drift and incident episodes (frozen detector) whose KSWIN flag was missing, lead datasets."),
    ("alarm_behaviour", "alarm_behaviour", A.c_behaviour,
     "Alarm behavior of the base detectors without retraining at the 0.99 quantile. Never alarm: no alarm in any "
     "seed (or in at least one seed). Flooding: more than half of the stream windows alarm (mean over seeds). "
     "Median alarm share: median over entities of the share of stream windows in alarm."),
    ("revision_gate", "revision2_gate", lambda d: c_gate(d, ["5 (paper)", "3", "2", "2, threshold 0.5", "5, coordinated"]),
     "What the gate did, by the minimum number of pooled episodes per class that it needs before it is fitted (ADIG, five "
     "seeds; a unit is one entity in one seed). Units without a fitted gate never adapt. Undecided: episodes with fewer "
     "than two defined signature features. Drift and incidents judged drift: episodes on units with a fitted gate. "
     "Gate threshold 0.5: drift is called above 0.5 instead of above every pooled incident. Coordinated drift: "
     "coordinated scenario instead of the mixed one. " + COUNTS),
    ("revision_conditions", "revision2_conditions", c_conditions,
     "Operating conditions: ADIG minus no retraining at stricter detector thresholds and under coordinated drift. " + MARGIN +
     " Flooding: more than half of the stream windows in alarm without retraining; silent: no alarm. False pages and paged "
     "share: in the period after an injected change. " + COUNTS),
    ("revision_auc", "revision2_auc", lambda d: c_auc(d[d["dataset"] == "exathlon"]),
     "Robustness of the headline AUC comparison on Exathlon to tuning, sample size and operating condition (frozen "
     "detector, no change alignment). Each row changes one part of the main setting unless two are named. Chance SD: "
     "standard deviation of the AUC of a score that carries no information, at the pooled episode counts and with "
     "independent episodes. Sign-flip p: exact test over entities, with the lowest value it can take at that number of "
     "entities. Holm p: adjusted over all rows with a p-value. " + MARGIN),
    ("revision_auc_all", "revision2_auc", lambda d: c_auc(d[d["dataset"] == "ibmconsole"]),
     "Robustness of the headline AUC comparison on IBM Console (frozen detector, no change alignment), as in the Exathlon "
     "table of the main text. No interval or p-value is given, because the data centers share their incidents."),
    ("revision_gate_all", "revision2_gate", lambda d: c_gate(d, ["5, threshold 0.5", "2, coordinated"]),
     "What the gate did under the two settings that the main-text table leaves out. Columns as there. " + COUNTS),
    ("revision_fitted", "revision2_fitted", c_fitted,
     "ADIG minus no retraining on the same units, split by whether ADIG's gate was fitted. False pages and paged share: in "
     "the period after an injected change. " + COUNTS),
    ("revision_policies", "revision2_conditions",
     lambda d: c_conditions(d[d["condition"].isin(["margin 1", "coordinated, margin 0"])],
                            ("adig", "every_alarm", "k_window_page", "kswin_raw", "periodic")),
     "All policies run under the additional conditions, minus no retraining. " + MARGIN + " " + COUNTS),
]


# Reviewer round: caption corrections, applied to the assembled captions.
CAPTION_FIX = {
    "rq1_headline": ("AUC ADIG, AUC RawSig: each gate alone on the same units. Seeds with AUC: of the seeds with a scored unit; the seed mean averages only these.",
                     "AUC ADIG, AUC RawSig: each gate alone on the same units, pooled over entities whose gates have different scales. Entity mean diff (n): mean of per-entity AUC differences, each entity weighted equally with its episodes pooled over the seeds both gates scored, and the number of entities with both classes. Scored units: entity-seed units with a fitted gate. Seeds: seeds with a defined AUC / seeds with a fitted gate in at least one entity / seeds run; the seed mean averages only the first. Bootstrap replications with undefined AUCs are excluded."),
    "rq3_rcaeval": ("The zscore rows rank the first window wholly after the labeled fault start without any detector (oracle-timed).",
                    "Cases: case-seed pairs are averaged within a case; a case with no alarm counts as a miss for both the attribution and the same-window z ranking (the Isolation Forest alarmed in 0.96 of the case-seed pairs, the autoencoder in all). The zscore rows rank the first window wholly after the labeled fault start without any detector (oracle-timed): a timing reference, not an upper bound."),
    "ablations": ("Ablations minus their reference, lead datasets, mixed drift scenario. nomask: ADIG without masking against ADIG; frozen-no*: ADIG on a frozen detector without one gate input against ADIG with all inputs.",
                  "Ablations, lead datasets, mixed drift scenario. Each row is a contrast, variant minus reference: adig nomask minus adig main is ADIG without masking against ADIG, both adapting; adig frozen-no* minus adig frozen is ADIG on a frozen detector (no refits; F1 from its frozen paging decisions) without one gate input against the same with all inputs. Change alignment has no row: it is never defined on Exathlon, and on IBM Console its effect is the comparison of ADIG with and without it on the frozen detector, given in the Results (an AUC change of about 0.01)."),
    "rq1_drift_vs_incident": ("Drift (positive class) against incident episodes, frozen detector, mixed drift scenario, lead datasets.",
                              "Drift (positive class) against incident episodes, frozen detector, mixed drift scenario, lead datasets. Each method's verdict is read at the decision age; a baseline that pages every alarm keeps the verdict of its last alarmed window, so no retraining is an always-incident classifier, with balanced accuracy 0.5 wherever both classes occur. An episode cut off by the end of the stream before its verdict was due has no verdict and counts as wrong for every method (3 incident episodes on Exathlon with the Isolation Forest over five seeds, hence 0.47 there). Accuracy pools episodes over entities within a seed and averages over seeds."),
}
TABLES = [(n, src, f, cap.replace(*CAPTION_FIX[n]) if n in CAPTION_FIX else cap) for n, src, f, cap in TABLES]
for _n, (_old, _new) in CAPTION_FIX.items():
    assert any(n == _n and _new in cap for n, _, _, cap in TABLES), _n


def kswin_missing(df):
    return A.COMPACT["kswin_missing"][0][1](df[df["drift"] == "mixed"])


def rcaeval_fault(df):
    return A._rows(df.sort_values(["system", "detector", "fault"]), {
        "System": "system", "Detector": "detector", "Fault": "fault", "Cases": "n_cases",
        "hit@1": lambda r: fmt(r, "hit1"), "Diff @1 vs z": lambda r: fmt(r, "diff_hit1"),
        "hit@3": lambda r: fmt(r, "hit3")})


# Layout as in the author's earlier Frontiers article: caption above, booktabs rules, footnotesize (scriptsize only where
# a table is otherwise wider than the text, found with paper/tables/measure.py), no shrinking. Interval bounds go on a
# second line, detectors sit side by side, and dataset (or study) names become section rows instead of a column.
ONELINE = {"detection", "rq2_vs_no_retrain", "rq4_runtime", "revision_conditions", "revision_auc", "revision_fitted",
           "revision_policies"}  # interval beside the value: the journal allows no table over several pages
SCRIPTSIZE = {"detection", "rq2_vs_no_retrain", "revision_conditions", "revision_auc"}
MAX_LINES = 64
CONT = "(continued)"  # body lines per float; longer tables continue in a second float with the same number
KEYS = ("Kind", "Study", "System", "Dataset", "Detector", "Minimum episodes per class", "Condition", "Gate", "Method", "Variant",
        "Truth", "Drift", "Metric", "Fault", "k")
OPTS = {  # pivot: column whose values go side by side; sections: columns shown as section rows
    "detection": dict(sections=["Dataset"], drop=["Fresh page delay p50 / p90 (min)"],
                      add={"Fresh page delay p50 (min)": lambda r: r["Fresh page delay p50 / p90 (min)"].split(" / ")[0]},
                      order=["Dataset", "Detector", "Method", "Event F1", "False pages/day", "Paged share (change)",
                             "Fresh page delay p50 (min)", "VUS-PR"]),
    "rq2_vs_no_retrain": dict(sections=["Dataset"]),
    "rq1_drift_vs_incident": dict(sections=["Dataset"]),
    "rq4_runtime": dict(sections=["Detector"]),
    "ablations": dict(sections=["Study"]),
    "sensitivity": dict(sections=["Study"]),
    "rq1_headline": dict(sections=["Detector"], drop=["Entities"], values={"Truth": {"at decision (primary)": "decision",
                                                                    "whole episode (sensitivity)": "whole episode"}}),
    "posthoc_thr50": dict(sections=["Study", "Dataset"]),
    "construct_validity": dict(sections=["Dataset"]),
    "drift_none_vs_mixed": dict(sections=["Dataset", "Detector"], colsplit=[
        ["Page recall", "Event F1", "False pages/day", "Paged share", "Paged before end"],
        ["Fresh page delay p50 (min)", "Fresh lost / caught", "Median alarm share (no retrain)"]]),
    "effects_nonzero": dict(sections=["Kind", "Study"]),
    "rq3_rcaeval_fault": dict(sections=["System"]),
    "alarm_behaviour": dict(sections=["Dataset"]),
    "kswin_missing": dict(sections=["Dataset"]),
    "cadence": dict(transpose=True),
    **{k: dict(sections=["Dataset", "Detector"]) for k in ("revision_gate", "revision_conditions", "revision_auc", "revision_auc_all",
                                                          "revision_gate_all", "revision_fitted", "revision_policies")},
}
for _n in ("detection_secondary", "detection_normal"):
    OPTS[_n] = OPTS["detection"]
OPTS["rq2_vs_no_retrain_secondary"] = OPTS["rq2_vs_no_retrain"]
OPTS["ablations_secondary"] = OPTS["ablations"]
OPTS["rq1_headline_normal"] = OPTS["rq1_headline"]
MAIN = {"cadence", "detection", "rq2_absorbed", "rq1_headline", "construct_validity", "rq1_drift_vs_incident",
        "rq3_rcaeval", "revision_gate", "revision_conditions", "revision_auc"}  # floats; supplement tables run on over the pages instead
STACK = {"rq2_absorbed", "rq2_absorbed_secondary", "rq2_absorbed_normal"}  # cells "a / b (c); d; +e" on two lines


def esc(v) -> str:
    return A._esc(str(v)).replace("\\$-\\$", "$-$")


def lines_of(parts: list[str], align: str = "l") -> str:
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return parts[0] if parts else ""
    return "\\begin{tabular}[t]{@{}" + align + "@{}}" + " \\\\ ".join("{" + p + "}" for p in parts) + "\\end{tabular}"


def cell(v: str, stack_semi: bool, oneline: bool = False) -> str:
    v = re.sub(r"(?<![\w.])-(?=\d)", "$-$", esc(v))  # a typeset minus, as in the text
    if stack_semi and "; " in v:
        a, b = v.split("; ", 1)
        return lines_of([a + ";", b])
    m = re.match(r"^(.*?) (\[[^\]]+\])$", v)
    return lines_of([m.group(1), m.group(2)]) if m and not oneline else v


def head(c: str, width: int = 12) -> str:
    words, out = str(c).split(" "), [""]
    for w in words:
        if out[-1] and len(out[-1]) + 1 + len(w) > width:
            out.append(w)
        else:
            out[-1] = f"{out[-1]} {w}".strip()
    return lines_of([esc(x) for x in out]).replace("[t]", "[b]")


def running(name: str, caption: str, ncol: int, hdr: list[str], body: list[str]) -> str:
    """Supplement table in the text flow: breaks between rows, with the header repeated on each page."""
    cont = "{\\normalsize\\hfil\\textbf{Table~\\thetable.} (continued)\\hfil\\par}"
    title = cont if caption == CONT else f"\\textbf{{Table~\\thetable.}}\\enskip {caption}\\strut\\par"
    label = "" if caption == CONT else f"\\label{{tab:{name}}}"
    step = "\\addtocounter{table}{-1}" if caption == CONT else ""  # a continuation keeps its number
    if ncol >= 10 or len(body) <= 6:  # short: kept on one page; wide ones are scaled to the text width
        top, bot = (("\\resizebox{\\textwidth}{!}{\\begin{tabular}{" + "l" * ncol + "}", "\\end{tabular}}") if ncol >= 10 else
                    ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + "l" * ncol + "@{}}", "\\end{tabular*}"))
        return "\n".join(["\\par\\bigskip\\noindent\\begin{minipage}{\\textwidth}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
                          f"{step}\\refstepcounter{{table}}{label}{title}\\medskip",
                          top, "\\toprule", *hdr, "\\midrule", *body, "\\bottomrule", bot, "\\end{minipage}\\par\\bigskip"]) + "\n"
    # zero-width box: the caption must not widen the last column
    row = lambda x: f"\\multicolumn{{{ncol}}}{{@{{}}l@{{}}}}{{\\makebox[0pt][l]{{\\parbox[b]{{\\textwidth}}{{{x}}}}}}} \\\\[6pt]"  # noqa: E731
    top = ["\\toprule", *hdr, "\\midrule"]
    return "\n".join(["{\\footnotesize\\setlength{\\tabcolsep}{4pt}" + step,
                      "\\begin{longtable}{@{\\extracolsep{\\fill}}" + "l" * ncol + "@{}}",
                      row(title + label), *top, "\\endfirsthead", row(cont), *top, "\\endhead",
                      "\\bottomrule", "\\endfoot", *body, "\\end{longtable}}"]) + "\n"


def render(t: pd.DataFrame, name: str, caption: str, part: int = 0) -> str:
    o = OPTS.get(name, {})
    if "colsplit" in o and part == 0:
        keys = [c for c in t.columns if c in KEYS]
        out = []
        for i, cols in enumerate(o["colsplit"]):
            out.append(render(t[keys + cols], name, caption if i == 0 else CONT, part=i + 1))
        return "".join(out)
    t = t.astype(str).copy()
    for col, f in o.get("add", {}).items():
        t[col] = t.apply(f, axis=1)
    t = t.drop(columns=[c for c in o.get("drop", []) if c in t])
    if "order" in o:
        t = t[o["order"]]
    for col, m in o.get("values", {}).items():
        t[col] = t[col].map(lambda v: m.get(v, v))
    if o.get("transpose"):
        first = t.columns[0]
        t = t.set_index(first).T.reset_index().rename(columns={"index": "Quantity"})
    sections = [c for c in o.get("sections", []) if c in t]
    keys = [c for c in t.columns if c in KEYS or c == "Quantity"] or [t.columns[0]]
    vals = [c for c in t.columns if c not in keys]
    pivot = o.get("pivot") if o.get("pivot") in t else None
    groups = list(dict.fromkeys(t[pivot])) if pivot else [None]
    rowkeys = [c for c in keys if c not in sections and c != pivot]
    order = list(dict.fromkeys(tuple(r) for r in t[sections + rowkeys].to_numpy().tolist()))
    ncol = len(rowkeys) + len(vals) * len(groups)
    stack_semi = name in STACK
    body, last_sec, prev = [], None, None
    for key in order:
        sec, rk = key[:len(sections)], key[len(sections):]
        if sections and sec != last_sec:
            if body:
                body.append("\\addlinespace")
            body.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{esc(' -- '.join(sec))}}}}} \\\\*")
            last_sec, prev = sec, None
        sub = t[[tuple(r) == tuple(key) for r in t[sections + rowkeys].to_numpy().tolist()]]
        shown = [("" if prev is not None and rk[:i + 1] == prev[:i + 1] and i < len(rk) - 1 else esc(x))
                 for i, x in enumerate(rk)]
        prev = rk
        cells = []
        for g in groups:
            r = sub[sub[pivot] == g] if pivot else sub
            cells += [cell(r.iloc[0][c], stack_semi, name in ONELINE) if len(r) else "--" for c in vals]
        body.append(" & ".join(shown + cells) + " \\\\")
    hdr = []
    if pivot:
        top, rules, col = ["" for _ in rowkeys], [], len(rowkeys) + 1
        for g in groups:
            top.append(f"\\multicolumn{{{len(vals)}}}{{c}}{{{esc(g)}}}")
            rules.append(f"\\cmidrule(lr){{{col}-{col + len(vals) - 1}}}")
            col += len(vals)
        hdr += [" & ".join(top) + " \\\\", " ".join(rules)]
    hdr.append(" & ".join([head(c) for c in rowkeys] + [head(c) for _ in groups for c in vals]) + " \\\\")
    if name not in MAIN:
        return running(name, caption, ncol, hdr, body)
    # split by estimated height
    chunks, cur, n = [], [], 0
    for line in body:
        h = 2 if "\\begin{tabular}[t]" in line else 1
        if n + h > MAX_LINES and cur and not line.startswith("\\addlinespace"):
            chunks.append(cur)
            cur, n = [], 0
        if not (line.startswith("\\addlinespace") and not cur):
            cur.append(line)
            n += h
    chunks.append(cur)
    size = "\\scriptsize" if name in SCRIPTSIZE else "\\footnotesize"
    out = []
    for i, ch in enumerate(chunks):
        cap = caption if i == 0 else CONT
        out += ["\\begin{table}[!htp]", "\\centering", size, "\\setlength{\\tabcolsep}{4pt}"]
        if i or cap == CONT:  # a continuation keeps the number of the table before it
            out.append("{\\normalsize\\noindent\\textbf{Table~\\thetable.} (continued)\\par\\medskip}")
        else:
            out += [f"\\caption{{{cap}}}", f"\\label{{tab:{name}}}"]
        if ncol >= 10 or name in SCRIPTSIZE:  # too wide for the page at natural width: scale it to the text width
            top, bot = "\\resizebox{\\textwidth}{!}{\\begin{tabular}{" + "l" * ncol + "}", "\\end{tabular}}"
        else:
            top, bot = "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + "l" * ncol + "@{}}", "\\end{tabular*}"
        out += [top, "\\toprule", *hdr, "\\midrule", *ch, "\\bottomrule", bot, "\\end{table}"]
    return "\n".join(out) + "\n"


def main():
    for name, src, fn, caption in TABLES:
        csv = src if isinstance(src, Path) else ROOT / "analysis/tables" / f"{src}.csv"
        df = pd.read_csv(csv)
        if name == "multiplicity":
            df = pd.concat([df, pd.read_csv(ROOT / "analysis/tables/revision2_multiplicity.csv")])
        src = csv.relative_to(ROOT).with_suffix("").as_posix().removeprefix("analysis/tables/")
        t = (fn or (kswin_missing if name == "kswin_missing" else rcaeval_fault))(df)
        for c in ("Dataset", "Detector", "System"):
            if c in t:
                t[c] = t[c].map(lambda v: NAMES.get(v, v))
        t = t.drop(columns=[c for c in ("Drift",) if c in t and name.startswith("rq1_headline")])
        t = t.rename(columns=HEAD).rename(columns=lambda c: " ".join(NAMES.get(w, w) for w in str(c).split()))
        has_ci = t.astype(str).apply(lambda c: c.str.contains(r"\[", regex=True)).to_numpy().any()
        cap = (f"{esc(caption)} {KEY} {(CI if name in MAIN else CI_SUPP) + ' ' if has_ci and 'Brackets' not in caption else ''}Source: "
               f"{'' if '/' in src else 'analysis/tables/'}{A._esc(src)}.csv.")
        (OUT / f"{name}.tex").write_text(render(t, name, cap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
