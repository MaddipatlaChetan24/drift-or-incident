"""Dataset check -> results/datasets.csv.

Counts marked "counted" are recomputed here from files under data/raw/; everything else was read at the
primary source on 2026-12-11 and says so ("stated"). Missing files give "unknown", never a guess.

    .venv/bin/python -I scripts/check_datasets.py
"""
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
COLUMNS = ("dataset source_url reachable licence redistribution_ok download_size n_entities n_metrics_per_entity "
           "sampling_interval duration_per_entity anomaly_label_type n_labelled_incidents documented_change_events "
           "root_cause_labels services_defined incidents_in_first_40pct usable_for_detection usable_for_drift "
           "usable_for_rca notes").split()


def unknown_if_missing(f):
    def g():
        try:
            return f()
        except FileNotFoundError:
            return {}
    return g


@unknown_if_missing
def microsoft():
    files = sorted((RAW / "mscloud/x/data").glob("*/*.csv"))
    if not files:
        return {}
    n = early = with_early = none = short = dup = 0
    for f in files:
        d = pd.read_csv(f)
        dup += d.iloc[:, 0].duplicated().sum()
        lab = d.iloc[:, 2].astype(int)
        starts = [i for i in range(len(lab)) if lab[i] and (i == 0 or not lab[i - 1])]
        e = sum(s < 0.4 * len(lab) for s in starts)
        n, early, with_early = n + len(starts), early + e, with_early + (e > 0)
        none, short = none + (not starts), short + (len(d) < 1000)
    return dict(n_entities=f"{len(files)} (counted; the README and arXiv 2602.13288 say 67)",
                n_labelled_incidents=f"{n} contiguous label runs (counted); {none} series have none",
                incidents_in_first_40pct=f"{early} in {with_early} of {len(files)} series (counted)",
                notes=f"{short} of {len(files)} series have under 1000 points; {dup} duplicate timestamps (counted)")


@unknown_if_missing
def nab():
    windows = json.loads((RAW / "nab/x/labels/combined_windows.json").read_text())
    n = early = with_early = 0
    files = sorted((RAW / "nab/x/data/realKnownCause").glob("*.csv"))
    for f in files:
        d = pd.read_csv(f, parse_dates=["timestamp"])
        cut = d.timestamp.iloc[int(0.4 * len(d))]
        w = windows[f"realKnownCause/{f.name}"]
        e = sum(pd.Timestamp(a) < cut for a, _ in w)
        n, early, with_early = n + len(w), early + e, with_early + (e > 0)
    return dict(n_entities=f"{len(files)} (counted)", n_labelled_incidents=f"{n} windows (counted)",
                incidents_in_first_40pct=f"{early} in {with_early} of {len(files)} series (counted)")


@unknown_if_missing
def ibm():
    a = pd.read_csv(RAW / "ibmconsole/anomaly_windows.csv")
    a["s"], a["e"] = (pd.to_datetime(a[c], utc=True) for c in ("anomaly_start", "anomaly_end"))
    d = pd.read_csv(RAW / "ibmconsole/location_downtime.csv", parse_dates=["downtime_start", "downtime_end"])
    out = dict(n_labelled_incidents=f"{len(a)} windows (counted); 3 of them are the same event of 2024-02-12 and 1 has zero length",
               documented_change_events=f"yes: location_downtime.csv lists {len(d)} planned AND unplanned data-centre downtimes "
                                        f"with start and end ({d.location.nunique()} data centres, median {(d.downtime_end - d.downtime_start).median()}; "
                                        "counted). Planned and unplanned are not told apart")
    foot = RAW / "ibmconsole/pivoted_footer.bin"
    if foot.exists():
        st = pq.read_metadata(io.BytesIO(b"PAR1" + foot.read_bytes())).row_group(0).column(0).statistics
        t0, t1 = (pd.Timestamp(x, unit="s", tz="UTC") for x in (st.min, st.max))
        cut, tr = t0 + 0.4 * (t1 - t0), t0 + 0.3 * (t1 - t0)
        out["incidents_in_first_40pct"] = (f"{(a.s < cut).sum()} of {len(a)} windows ({((a.s >= tr) & (a.s < cut)).sum()} in the calibration "
                                           f"10%); {((d.downtime_start >= tr) & (d.downtime_start < cut)).sum()} downtimes also start in the "
                                           "calibration 10% (counted; cut by time)")
        out["duration_per_entity"] = f"{(t1 - t0).days} days, {t0:%Y-%m-%d} to {t1:%Y-%m-%d} (from the parquet footer)"
    return out


@unknown_if_missing
def exathlon():
    g = pd.read_csv(RAW / "exathlon/x/data/raw/ground_truth.csv")
    c = g.anomaly_type.value_counts()
    out = dict(n_labelled_incidents=f"{len(g) - c['unknown']} typed + {c['unknown']} 'unknown' (counted): "
                                    + ", ".join(f"{k} {v}" for k, v in c.items()))
    est = RAW / "exathlon/trace_estimates.csv"
    if est.exists():
        r = pd.read_csv(est)
        out["incidents_in_first_40pct"] = (f"about {r.e40.sum()} of {len(g)}, in {(r.e40 > 0).sum()} of {len(r)} disturbed traces (start times "
                                           "read from the data; trace length ESTIMATED from file size); about "
                                           f"{r.e40.sum() - r.e30.sum()} in the calibration 10%")
    return out


@unknown_if_missing
def rcaeval():
    parts = []
    for name in ("RE1-OB", "RE1-SS", "RE1-TT"):
        try:
            z = zipfile.ZipFile(RAW / f"rcaeval/{name}.zip")
        except (FileNotFoundError, zipfile.BadZipFile):
            continue
        n = [m for m in z.namelist() if m.endswith("/data.csv") and "__MACOSX" not in m]
        width = len(z.open(n[0]).readline().split(b",")) - 1
        parts.append(f"{name} {len(n)} cases, {width} columns in its first file")
    return dict(_counted="counted: " + "; ".join(parts) if parts else "not counted")


def rows():
    ms, nb, ib, ex, rc = microsoft(), nab(), ibm(), exathlon(), rcaeval()
    return [
        dict(dataset="Exathlon", source_url="https://github.com/exathlonbenchmark/exathlon",
             reachable="yes: files downloaded without sign-in. The link in arXiv 2602.13288 (Exathlon/ExathlonBenchmark) returns 404",
             licence="DATA: CC BY-NC-SA 4.0 (README, section Data License). Code: Apache-2.0",
             redistribution_ok="only non-commercially, with credit and under the same licence; keep raw values out of our repo",
             download_size="3.2 GB zipped (sum of file sizes in the repository tree)",
             n_entities="93 traces of 10 Spark jobs: 59 undisturbed, 34 disturbed (stated)",
             n_metrics_per_entity="MULTIVARIATE: 2283 (counted in 34 disturbed traces)", sampling_interval="1 s (stated)",
             duration_per_entity="disturbed traces: about 0.7 to 36 h (estimated from file sizes); average 7 h (stated)",
             anomaly_label_type="injected fault intervals: cause interval plus extended effect (manually ended)",
             documented_change_events="no: none in the wiki, paper or ground-truth table",
             root_cause_labels="anomaly type only (6 types); no metric or service named",
             services_defined="no services; metric prefixes give 11 groups: driver, executors 1-5, nodes 5-8 (counted)",
             usable_for_detection="yes", usable_for_drift="only with injected drift, and NOT load rises (see notes)",
             usable_for_rca="no (type-level at best)",
             notes="LOAD BURSTS ARE ANOMALIES here: 36 of 97 typed incidents are raised input rate (29 bursty input, 7 bursty until crash). "
                   "Confirmed in the paper and wiki. Injecting load rises as benign would contradict these labels, so leave those traces out or "
                   "never inject load there. Standard use trains on undisturbed traces, not on the first 30% of a disturbed one.", **ex),
        dict(dataset="Microsoft Cloud Monitoring", source_url="https://github.com/microsoft/cloud-monitoring-dataset",
             reachable="yes: whole repository downloaded (archived, read-only since 2022)",
             licence="MIT (LICENSE in the repository; no separate data licence stated)", redistribution_ok="yes, with the MIT notice",
             download_size="1.5 MB", n_metrics_per_entity="UNIVARIATE: 1", sampling_interval="1 min or 1 h (counted)",
             duration_per_entity="7 to 258 days (counted)", anomaly_label_type="points marked by experts",
             documented_change_events="no", root_cause_labels="no", services_defined="no",
             usable_for_detection="yes, secondary (one metric)", usable_for_drift="weak: one metric, so spread and coherence mean nothing",
             usable_for_rca="no", **ms),
        dict(dataset="IBM Console", source_url="https://doi.org/10.5281/zenodo.14062900",
             reachable="yes: small files and part of the main file downloaded (Zenodo v1.0, the version arXiv 2602.13288 cites)",
             licence="CC-BY-4.0 (Zenodo record)", redistribution_ok="yes, with credit", download_size="5.45 GB; 2.7 GB if one of the two equivalent tables is enough",
             n_entities="7 data centres, or 1 if pooled", n_metrics_per_entity="MULTIVARIATE: 117448 in all (counted from the file footer); we group them by component",
             sampling_interval="5 min (stated)", anomaly_label_type="real incidents, from the issue tracker, operations chat and test logs",
             root_cause_labels="no: the labels name no data centre, component or metric",
             services_defined="yes: the component is in every metric name (counted); names are anonymised",
             usable_for_detection="yes, best of the five: real incidents, multivariate", usable_for_drift="yes, the only one with documented changes",
             usable_for_rca="no", notes="Incident labels apply to the whole platform, so the 7 data centres share them and are NOT 7 independent "
             "samples. Downtimes may include unplanned outages, which are not benign; one incident (a14) overlaps three of them.", **ib),
        dict(dataset="NAB realKnownCause", source_url="https://github.com/numenta/NAB", reachable="yes: whole repository downloaded",
             licence="MIT (LICENSE.txt; no separate data licence stated)", redistribution_ok="yes, with the MIT notice", download_size="48 MB (whole NAB)",
             n_metrics_per_entity="UNIVARIATE: 1", sampling_interval="5 min to 1 h (counted)", duration_per_entity="14 to 329 days (counted)",
             anomaly_label_type="known events, as time windows", documented_change_events="no",
             root_cause_labels="a sentence per file in data/README.md, not a metric or service", services_defined="no",
             usable_for_detection="yes, secondary (one metric, 2 or 3 of 7 series are cloud data)",
             usable_for_drift="weak: one metric, and calibration has almost no incidents", usable_for_rca="no",
             notes="An AWS configuration change is labelled an INCIDENT (cpu_utilization_asg_misconfiguration), and nyc_taxi holidays too; both clash with "
                   "'config change / new load = benign'. Taxi, temperature and keystroke series are not cloud data.", **nb),
        dict(dataset="RCAEval", source_url="https://doi.org/10.5281/zenodo.14590730", reachable="yes: RE1-OB, RE1-SS and RE1-TT downloaded in full (MD5 as on Zenodo); of RE2 and RE3, the file lists of RE2-OB, RE2-SS and RE3-SS read",
             licence="data: CC-BY-4.0 on Zenodo, MIT on GitHub and Hugging Face (the two disagree; both permit our use)",
             redistribution_ok="yes, with credit", download_size="5.2 GB; RE1 alone 0.39 GB",
             n_entities="735 failure cases in 3 systems (stated); " + rc.pop("_counted", "not counted"),
             n_metrics_per_entity="MULTIVARIATE: 49 to 376 (stated); prepared (counted): RE1-OB 34-59, RE1-SS 57-63, RE1-TT 196-238; RE1-SS/TT raw data.csv files are wider", sampling_interval="1 s (counted, RE1-OB, RE1-SS, RE1-TT)",
             duration_per_entity="raw rows (counted): RE1-OB 12 min in 75 cases (delay, disk, loss), 70 min in 49 and 47 min in 1 (cpu, mem); RE1-SS 12 min; RE1-TT 16 min in 100, 12 min in 25 (disk); fault halfway", anomaly_label_type="one injected fault per case",
             n_labelled_incidents="735 (stated)", documented_change_events="no", root_cause_labels="yes: service and fault type in the folder name; metric follows from the fault type",
             services_defined="yes: service prefix in metric names", incidents_in_first_40pct="0 per case: the single fault starts halfway (counted, RE1-OB, RE1-SS, RE1-TT)",
             usable_for_detection="no: too short to stream", usable_for_drift="no: too short", usable_for_rca="yes, the only one that is",
             notes="Score each case on its own: train before the fault, explain after it."),
        dict(dataset="LO2 (optional)", source_url="https://doi.org/10.5281/zenodo.18937117", reachable="record read; nothing downloaded",
             licence="CC-BY-4.0 (Zenodo record)", redistribution_ok="yes, with credit", download_size="70 GB; metrics only 1.3 GB",
             n_entities="115 runs of 54 tests (stated)", n_metrics_per_entity="MULTIVARIATE; number unknown", sampling_interval="unknown",
             duration_per_entity="20 to 180 s per test (stated)", anomaly_label_type="test name: correct or one of 53 API errors", n_labelled_incidents="unknown",
             documented_change_events="unknown", root_cause_labels="error type only", services_defined="yes, containers (stated)", incidents_in_first_40pct="unknown",
             usable_for_detection="no", usable_for_drift="no", usable_for_rca="unknown", notes="v2 replaces v1 (14938118). Tests are far too short for 30/10/60 streaming."),
        dict(dataset="ChronoGraph (optional)", source_url="https://github.com/bit-ml/ChronoGraph", reachable="yes: partly downloaded, not parsed",
             licence="Apache-2.0 (repository; no separate data licence stated)", redistribution_ok="yes, as far as the repository licence covers data",
             download_size="1.8 GB nodes + 3.3 GB edges", n_entities="708 services (stated)", n_metrics_per_entity="MULTIVARIATE: 5 (stated)",
             sampling_interval="30 min (stated)", duration_per_entity="8005 steps, about 167 days (stated)",
             anomaly_label_type="real incidents, as fixed-length windows around the reported time", n_labelled_incidents="17 (stated)",
             documented_change_events="no: none in the paper or README", root_cause_labels="affected services only", services_defined="yes, with a call graph",
             incidents_in_first_40pct="unknown", usable_for_detection="possibly: real and multivariate, but 17 labels with stated partial coverage",
             usable_for_drift="possibly, injected only", usable_for_rca="service level at best", notes="Good reserve if IBM Console proves too noisy."),
    ]


if __name__ == "__main__":
    df = pd.DataFrame(rows()).reindex(columns=COLUMNS).fillna("unknown")
    out = ROOT / "results/datasets.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["dataset", "n_entities", "n_labelled_incidents", "incidents_in_first_40pct", "documented_change_events"]].to_string())
