"""Exathlon -> data/processed/exathlon/. Uses the traces of configs/datasets.yaml already in data/raw/.

    .venv/bin/python -I scripts/prepare_exathlon.py
"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _univariate import split_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/exathlon"
OUT = ROOT / "data/processed/exathlon"
CFG = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())["exathlon"]
URL = "https://raw.githubusercontent.com/exathlonbenchmark/exathlon/" + CFG["commit"] + "/"

# (pattern on the raw column, service, short name, kind). Chosen by hand before looking at any detection result.
# kind: gauge = mean per bin; counter = increase per bin.
_S = r"driver_.*StreamingMetrics_streaming_"
RULES = [
    (_S + r"lastCompletedBatch_processingDelay_value", "driver", "processing_delay", "gauge"),
    (_S + r"lastCompletedBatch_schedulingDelay_value", "driver", "scheduling_delay", "gauge"),
    (_S + r"lastReceivedBatch_records_value", "driver", "received_records", "gauge"),
    (_S + r"waitingBatches_value", "driver", "waiting_batches", "gauge"),
    (_S + r"totalProcessedRecords_value", "driver", "processed_records", "counter"),
    (r"driver_jvm_heap_used_value", "driver", "heap_used", "gauge"),
]
for i in range(1, 6):
    for col, short, kind in [("executor_cpuTime_count", "cpu_time", "counter"), ("executor_runTime_count", "run_time", "counter"),
                             ("executor_shuffleBytesWritten_count", "shuffle_written", "counter"),
                             ("executor_filesystem_hdfs_write_bytes_value", "hdfs_written", "counter"),
                             ("executor_threadpool_completeTasks_value", "completed_tasks", "counter"),
                             ("jvm_heap_used_value", "heap_used", "gauge")]:
        RULES.append((f"{i}_{col}", f"executor{i}", short, kind))
for i in range(5, 9):
    for col, short in [("CPU_ALL_User%", "cpu_user_pct"), ("CPU_ALL_Sys%", "cpu_sys_pct"), ("CPU_ALL_Wait%", "cpu_wait_pct"),
                       ("PROC_Runnable", "runnable"), ("NET_ib0-read-KB/s", "net_read"), ("NET_ib0-write-KB/s", "net_write")]:
        RULES.append((re.escape(f"node{i}_{col}"), f"node{i}", short, "gauge"))


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(raw: pd.DataFrame, seconds: int) -> tuple[pd.DataFrame, list[dict]]:
    """Raw 1 s trace -> regular grid of the selected metrics."""
    raw = raw.dropna(subset="t").drop_duplicates("t").sort_values("t")
    time = pd.to_datetime(raw["t"].astype("int64"), unit="s").astype("datetime64[ns]")
    out, meta = {}, []
    for pattern, service, short, kind in RULES:
        cols = [c for c in raw.columns if re.fullmatch(pattern, c)]
        if len(cols) > 1:
            raise ValueError(f"{pattern} matches {cols}")
        if not cols:
            continue
        x = pd.Series(raw[cols[0]].to_numpy("float64"), index=pd.DatetimeIndex(time))
        x = x.mask(x < 0)  # negative readings mark missing values; none of these metrics can be negative
        bins = x.resample(f"{seconds}s")
        if kind == "counter":  # a fall means the process restarted: count from zero
            last = bins.last().ffill()
            y = last.diff()
            y = y.where(y >= 0, last)
            y[last.notna() & bins.count().eq(0)] = 0.0
        else:
            y = bins.mean()
            y = y.mask(y.isna() & y.ffill().notna(), 0.0) if service.startswith("executor") else y.ffill()
        if y.notna().sum() < 0.1 * len(y):
            continue
        name = f"{service}.{short}"
        out[name] = y.astype("float32")
        meta.append(dict(metric=name, service=service, raw_column=cols[0], kind=kind, lower=0.0,
                         upper=100.0 if short.endswith("_pct") else np.nan))
    df = pd.DataFrame(out)
    df.index.name = "timestamp"
    return df.iloc[1:].reset_index(), meta


def main():
    gt = pd.read_csv(RAW / "x/data/raw/ground_truth.csv")
    (OUT / "series.parquet").mkdir(parents=True, exist_ok=True)
    labels, metrics, sources, rows = [], [], [], []
    for trace in CFG["traces"]:
        f = RAW / f"zips/{trace}.zip"
        try:
            z = zipfile.ZipFile(f)
            raw = pd.read_csv(z.open(f"{trace}.csv"), usecols=lambda c: c == "t" or any(re.fullmatch(p, c) for p, *_ in RULES))
        except (FileNotFoundError, zipfile.BadZipFile) as e:  # also raised when the checksum of a damaged file fails
            print(f"not available yet: {trace} ({type(e).__name__})")
            continue
        df, meta = build(raw, CFG["resample_seconds"])
        name = f"trace_{trace}"
        df.to_parquet(OUT / f"series.parquet/{name}.parquet", index=False)
        for i, r in enumerate(gt[gt.trace_name == trace].sort_values("root_cause_start").itertuples()):
            end = r.extended_effect_end if pd.notna(r.extended_effect_end) else r.root_cause_end
            start, end = (pd.Timestamp(int(x), unit="s").as_unit("ns") for x in (r.root_cause_start, end))
            labels.append(dict(entity=name, label_id=f"{trace}:{i}", start=start, end=end, kind=r.anomaly_type))
        metrics += [dict(entity=name, **m) for m in meta]
        app = trace.split("_")[0]
        sources.append(dict(file=f.name, url=f"{URL}data/raw/app{app}/{f.name}", sha256=sha256(f), bytes=f.stat().st_size))
        lab = pd.DataFrame(labels[len(labels) - (gt.trace_name == trace).sum():]).astype({"start": "datetime64[ns]"})
        rows.append(dict(entity=name, rows=len(df), metrics=len(meta), incidents=len(lab),
                         **split_counts(lab, pd.DatetimeIndex(df["timestamp"]))))
        print(rows[-1])
    gz = RAW / "ground_truth.zip"
    sources.append(dict(file=gz.name, url=URL + "data/raw/ground_truth.zip", sha256=sha256(gz), bytes=gz.stat().st_size))
    ts = {c: "datetime64[ns]" for c in ("start", "end")}
    pd.DataFrame(labels, columns=["entity", "label_id", "start", "end", "kind"]).astype(ts).to_parquet(OUT / "labels.parquet", index=False)
    cols = ["entity", "change_id", "start", "end", "change_type", "source"]
    pd.DataFrame(columns=cols).astype({**ts, **{c: "str" for c in cols if c not in ts}}).to_parquet(OUT / "changes.parquet", index=False)
    cols = ["entity", "label_id", "level", "target"]
    pd.DataFrame(columns=cols).astype("str").to_parquet(OUT / "rootcause.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(OUT / "metrics.parquet", index=False)
    pd.DataFrame(rows).to_csv(OUT / "prepare_report.csv", index=False)
    (OUT / "SOURCES.json").write_text(json.dumps(dict(
        dataset="Exathlon", version=CFG["commit"], version_meaning="git commit",
        data_licence=CFG["data_licence"], retrieved="2026-12-11", files=sources), indent=1) + "\n")


if __name__ == "__main__":
    main()
