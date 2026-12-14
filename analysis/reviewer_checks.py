"""Extra figures asked for in the external review (2026-12-14), read from saved results only.

    .venv/bin/python -I -m analysis.reviewer_checks

Writes analysis/tables/reviewer_checks.csv (one row per figure: topic, key, value) and prints it.
  rcaeval    alarm share, hit@k over all case-seed pairs and over alarmed ones, attribution and same-window z,
             split by whether preparation dropped the root-cause service's own error metric (20 cases)
  deletion   RCAEval Isolation Forest, k=3: quantiles of the per-alarm score drop of the top-3 attribution set
             minus the mean random drop, relative to the score
  refit      single-refit wall-clock seconds in the idle-CPU timing runs (Exathlon, seed 0)
  requests   ADIG refit requests, completed refits and requests still pending at the end, main variant, mixed drift
  calib      calibration windows per entity (min, median, max), main variant
  labels     Exathlon trace-level incident labels and distinct (start, end) events
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
rows = []
add = lambda topic, key, value: rows.append(dict(topic=topic, key=key, value=value))  # noqa: E731


def read(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(R / pattern)))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# RCAEval
report = pd.read_csv(ROOT / "data/processed/rcaeval/prepare_report.csv").set_index("entity")["root_error_dropped"]
for det in ("iforest", "conv_ae"):
    c = read(f"rcaeval/{det}/seed*/cases.parquet")
    c["root_error_dropped"] = c["case"].map(report).astype(bool)
    add("rcaeval", f"{det} case-seed pairs", len(c))
    add("rcaeval", f"{det} alarm share", c["alarm"].mean())
    for col in ("hit1", "hit3", "z_hit1", "z_hit3"):
        add("rcaeval", f"{det} {col} all", c[col].mean())
        add("rcaeval", f"{det} {col} alarmed", c.loc[c["alarm"], col].mean())
        for flag, g in c.groupby("root_error_dropped"):
            add("rcaeval", f"{det} {col} root_error_dropped={flag} (cases {g['case'].nunique()})", g[col].mean())

d = read("rcaeval/iforest/seed*/deletion.parquet")
d = d[(d["ranking"] == "attribution") & (d["k"] == 3)]
excess = (d["drop_top"] - d["drop_random"]) / d["score"]
for q in (0.1, 0.25, 0.5, 0.75, 0.9):
    add("deletion", f"iforest k3 relative excess drop q{q}", float(excess.quantile(q)))
add("deletion", "iforest k3 alarms", len(d))

# Refit latency, idle-CPU timing runs
for det in ("iforest", "conv_ae"):
    for f in sorted(glob.glob(str(R / f"exathlon/*/{det}/mixed-cputime/seed0/decisions.parquet"))):
        x = pd.read_parquet(f)
        r = x[x["event"] == "refit"]
        if len(r):
            m = Path(f).parts[-5]
            add("refit", f"{det} {m} refits", len(r))
            add("refit", f"{det} {m} median s", float(r["seconds"].median()))
            add("refit", f"{det} {m} max s", float(r["seconds"].max()))

# ADIG refit requests, main variant, mixed drift
for ds in ("exathlon", "ibmconsole", "mscloud", "nab"):
    for det in ("iforest", "conv_ae"):
        req = done = pend = 0
        for f in sorted(glob.glob(str(R / f"{ds}/adig/{det}/mixed-main/seed*/decisions.parquet"))):
            x = pd.read_parquet(f)
            req += int((x["event"].eq("decision") & x["retrain"].fillna(False).astype(bool)).sum())
            done += int(x["event"].eq("refit").sum())
            m = json.loads((Path(f).parent / "manifest.json").read_text())
            pend += sum(bool(v.get("retrain_pending_at_end")) for v in m["entities"].values())
        add("requests", f"{ds} {det} requested / refitted / pending at end", f"{req} / {done} / {pend}")

# Calibration windows
for ds in ("exathlon", "ibmconsole", "mscloud", "nab"):
    n = [v["calibration_windows"] for f in glob.glob(str(R / f"{ds}/no_retrain/iforest/mixed-main/seed*/manifest.json"))
         for v in json.loads(Path(f).read_text())["entities"].values()]
    add("calib", f"{ds} calibration windows min / median / max", f"{min(n)} / {int(np.median(n))} / {max(n)}")

# Truth classes of the headline episodes (frozen detector, mixed drift), per seed: what RQ1 keeps and leaves out
for ds in ("exathlon", "ibmconsole"):
    for det in ("iforest", "conv_ae"):
        e = read(f"{ds}/rawsig/{det}/mixed-frozen-noalign/seed*/episodes.parquet")
        n_seeds = len(glob.glob(str(R / f"{ds}/rawsig/{det}/mixed-frozen-noalign/seed*/episodes.parquet")))
        counts = e["truth_at_decision"].value_counts() / n_seeds
        add("truth", f"{ds} {det} episodes per seed by truth at decision",
            ", ".join(f"{k} {v:.1f}" for k, v in counts.items()))

lab = pd.read_parquet(ROOT / "data/processed/exathlon/labels.parquet")
add("labels", "exathlon trace-level labels", len(lab))
add("labels", "exathlon distinct (start, end) events",
    len(lab.assign(end=lab["end"].fillna(lab["start"]))[["start", "end"]].drop_duplicates()))

out = pd.DataFrame(rows)
out.to_csv(ROOT / "analysis/tables/reviewer_checks.csv", index=False)
print(out.to_string())
