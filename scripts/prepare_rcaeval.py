"""RCAEval RE1 (OB, SS, TT) -> data/processed/rcaeval/. One entity per failure case; scored case by case (C2).

    .venv/bin/python -I scripts/prepare_rcaeval.py

Entity `{system}_{service}_{fault}_{rep}` from the zip path RE1-{system}/{service}_{fault}/{rep}/. Root cause: the
service in the folder name; it is matched to metrics by exact equality with the metric-name prefix (text before
the only `_`), so `carts` never matches `carts-db`.
"""
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rcaeval"
OUT = ROOT / "data/processed/rcaeval"
ZENODO = "https://zenodo.org/records/14590730/files/"
# md5 from the Zenodo record (api/records/14590730)
MD5 = {"OB": "47cce26ed24140e8974e68f9db2a5e9c", "SS": "d2b15cbd3bb3cf6ec5f3cc65f7fac225",
       "TT": "48a26925ce47fd4bcfbedbae4f31475b"}
# OB ships only data.csv (already the 5 families); SS and TT data.csv hold raw cumulative counters, simple_data.csv
# the authors' rates in the same families as OB, so every system uses the same kind of metrics.
FILE = {"OB": "data.csv", "SS": "simple_data.csv", "TT": "simple_data.csv"}
MIN_PRE_ROWS = 240  # C2 minimum length: pre-fault rows the detector is fitted and calibrated on
MIN_SEEN = 0.10     # metrics with values in fewer PRE-FAULT rows are dropped (as for exathlon; no look-ahead)


def digest(p, algo):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def read_case(raw: pd.DataFrame, fault_start: int) -> pd.DataFrame:
    """Raw case table -> timestamp + float32 metrics. Steps in data/processed/README.md."""
    cols = list(raw.columns)
    if "time.1" in cols:  # OB: error metrics appended after a second time column
        tail = cols[cols.index("time.1") + 1:]
        if (raw["time.1"] - raw["time"]).abs().gt(0).any():  # misaligned (one case): drop them
            raw = raw.drop(columns=tail)
        raw = raw.drop(columns="time.1")
    raw = raw.dropna(subset="time").drop_duplicates("time", keep="first").sort_values("time")
    s = raw.drop(columns="time")
    s = s.loc[:, s[raw["time"] < fault_start].notna().mean() >= MIN_SEEN].astype("float32")
    t = pd.Series(pd.to_datetime(raw["time"].to_numpy(), unit="s"), index=s.index, name="timestamp")
    return pd.concat([t, s], axis=1).reset_index(drop=True)


def service_of(metric: str) -> str:
    return metric.split("_", 1)[0]


def main():
    (OUT / "series.parquet").mkdir(parents=True, exist_ok=True)
    report, labels, roots, metrics, sources = [], [], [], [], []
    for system, fname in FILE.items():
        f = RAW / f"RE1-{system}.zip"
        if digest(f, "md5") != MD5[system]:
            raise SystemExit(f"{f} is incomplete or damaged (md5 differs from the Zenodo record)")
        sources.append(dict(file=f.name, url=ZENODO + f.name, md5=MD5[system], sha256=digest(f, "sha256"),
                            bytes=f.stat().st_size, table=fname))
        z = zipfile.ZipFile(f)
        for n in sorted(x for x in z.namelist() if x.endswith("/" + fname)):
            _, case, rep, _ = n.split("/")
            service, fault = case.rsplit("_", 1)
            name = f"{system}_{case}_{rep}"
            raw = pd.read_csv(z.open(n))
            inject = int(z.read(n.rsplit("/", 1)[0] + "/inject_time.txt").decode().strip())
            s, start = read_case(raw, inject), pd.to_datetime(inject, unit="s")
            ms = list(s.columns[1:])
            pre, post = int((s.timestamp < start).sum()), int((s.timestamp >= start).sum())
            matched = [m for m in ms if service_of(m) == service]
            keep = pre >= MIN_PRE_ROWS and post > 0 and bool(matched)
            report.append(dict(entity=name, system=system, service=service, fault=fault, rep=int(rep),
                               fault_start=start, raw_rows=len(raw), no_time_rows=int(raw["time"].isna().sum()), rows=len(s),
                               dropped_metrics=" ".join(dropped := sorted(set(raw.columns) - set(s.columns) - {"time", "time.1"})),
                               root_error_dropped=f"{service}_error" in dropped, pre_rows=pre, post_rows=post,
                               metrics=len(ms), services=len({service_of(m) for m in ms}),
                               root_metrics=len(matched), kept=keep))
            if not keep:
                continue
            s.to_parquet(OUT / "series.parquet" / f"{name}.parquet", index=False)
            labels.append(dict(entity=name, label_id=name, start=start, end=s.timestamp.iloc[-1], kind=fault))
            roots.append(dict(entity=name, label_id=name, level="service", target=service))
            metrics += [dict(entity=name, metric=m, service=service_of(m), kind=m.split("_", 1)[1],
                             lower=float("nan"), upper=float("nan")) for m in ms]
    pd.DataFrame(report).to_csv(OUT / "prepare_report.csv", index=False)
    pd.DataFrame(labels).to_parquet(OUT / "labels.parquet", index=False)
    pd.DataFrame(roots).to_parquet(OUT / "rootcause.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(OUT / "metrics.parquet", index=False)
    pd.DataFrame(columns=["entity", "change_id", "start", "end", "change_type", "source"]).astype(
        {"start": "datetime64[ns]", "end": "datetime64[ns]"}).to_parquet(OUT / "changes.parquet", index=False)
    (OUT / "SOURCES.json").write_text(json.dumps(dict(
        dataset="RCAEval", version="Zenodo 14590730", data_licence="CC-BY-4.0 (Zenodo); MIT (GitHub)",
        retrieved="2026-12-11 (OB, SS); 2026-12-12 (TT)", files=sources), indent=1))
    r = pd.DataFrame(report)
    print(r.groupby("system").agg(cases=("entity", "size"), kept=("kept", "sum"), rows_min=("rows", "min"),
                                  rows_max=("rows", "max"), metrics_min=("metrics", "min"),
                                  metrics_max=("metrics", "max")).to_string())


if __name__ == "__main__":
    main()
