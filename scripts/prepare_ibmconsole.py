"""IBM Console -> data/processed/ibmconsole/. One entity per data centre; services are components.

    .venv/bin/python -I scripts/prepare_ibmconsole.py
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ibmconsole"
OUT = ROOT / "data/processed/ibmconsole"
CFG = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())["ibmconsole"]
ZENODO = "https://zenodo.org/records/14062900/files/"
STEP = pd.Timedelta("5min")
COL = re.compile(r"(datacenter\d+)_(CLIENT|SERVER)_(component\d+)_([A-Z]+)_(-?\d+)_(endpoint\d+)_(count|avg)")


def digest(p, algo):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def utc(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert(None).astype("datetime64[ns]")


def build(raw: pd.DataFrame, cols: list[tuple]) -> tuple[pd.DataFrame, list[dict]]:
    """Per component side: requests, count-weighted mean latency, share of 5xx and of status -1 (no status)."""
    out, meta = {}, []
    groups = {}
    for name, side, comp, method, status, ep, stat in cols:
        groups.setdefault((side.lower(), comp), {}).setdefault((status, ep, method), {})[stat] = name
    for (side, comp), eps in sorted(groups.items()):
        cnt = {k: raw[v["count"]].fillna(0.0) for k, v in eps.items() if "count" in v}  # no row for an endpoint = no request
        req = sum(cnt.values())
        lat_w = sum(raw[v["avg"]].fillna(0.0) * cnt[k] for k, v in eps.items() if "avg" in v and k in cnt)
        served = req > 0
        sums = {"5xx": sum((c for (s, *_), c in cnt.items() if s.startswith("5")), 0.0),
                "nostatus": sum((c for (s, *_), c in cnt.items() if s == "-1"), 0.0)}
        prefix = f"{comp}.{side}"
        out[f"{prefix}.requests"] = req
        out[f"{prefix}.latency_avg"] = (lat_w / req).where(served)   # no request: unknown, filled forward by the harness
        meta += [dict(service=comp, metric=f"{prefix}.requests", kind="count", lower=0.0, upper=np.nan),
                 dict(service=comp, metric=f"{prefix}.latency_avg", kind="gauge", lower=0.0, upper=np.nan)]
        for k, v in sums.items():
            if isinstance(v, pd.Series):  # this side has endpoints with that status
                out[f"{prefix}.{k}_share"] = (v / req).where(served, 0.0)
                meta.append(dict(service=comp, metric=f"{prefix}.{k}_share", kind="ratio", lower=0.0, upper=1.0))
    return pd.DataFrame(out), meta


def split_of(t, index):
    n = len(index)
    cuts = index[[int(0.3 * n), int(0.3 * n) + int(0.1 * n)]]
    return np.where(t < cuts[0], "train", np.where(t < cuts[1], "calibration", "stream"))


def main():
    f = RAW / CFG["file"]
    if digest(f, "md5") != CFG["md5"]:
        raise SystemExit(f"{f} is incomplete or damaged (md5 differs from the Zenodo record)")
    pf = pq.ParquetFile(f)
    names = [n for n in pf.schema_arrow.names if COL.fullmatch(n)]
    t_all = pd.to_datetime(pf.read(columns=["interval_start"])["interval_start"].to_numpy().astype("int64"), unit="s")
    grid = pd.date_range(t_all.min(), t_all.max(), freq=STEP)
    assert t_all.is_unique and t_all.isin(grid).all(), "interval_start is not on a 5-minute grid"

    a = pd.read_csv(RAW / "anomaly_windows.csv")
    a["start"], a["end"] = utc(a.anomaly_start), utc(a.anomaly_end)
    a = a.sort_values("start")
    a["event"] = (a.start > a.end.cummax().shift()).cumsum()  # overlapping windows describe one event
    events = a.groupby("event").agg(label_id=("number", "+".join), start=("start", "min"), end=("end", "max"),
                                    kind=("anomaly_source", lambda s: "+".join(f"source{x}" for x in sorted(set(s)))))
    d = pd.read_csv(RAW / "location_downtime.csv")
    d["start"], d["end"] = utc(d.downtime_start), utc(d.downtime_end)

    (OUT / "series.parquet").mkdir(parents=True, exist_ok=True)
    labels, changes, metrics, report = [], [], [], []
    for dc in sorted({COL.fullmatch(n)[1] for n in names}, key=lambda s: int(s[10:])):
        cols = [(n, *COL.fullmatch(n).groups()[1:]) for n in names if n.startswith(dc + "_")]
        raw = pf.read(columns=[c[0] for c in cols]).to_pandas()
        raw.index = t_all
        raw = raw.reindex(grid)  # absent row = no record for the whole platform (gap), unlike an absent endpoint
        missing = raw.isna().all(axis=1)
        df, meta = build(raw, cols)
        df.loc[missing.to_numpy()] = np.nan  # a platform-wide gap is unknown, not zero traffic
        busy = df.filter(like=".requests").sum(axis=1) > 0
        df = df.loc[busy.idxmax(): busy[::-1].idxmax()]
        days = (df.index[-1] - df.index[0]) / pd.Timedelta("1D")
        if days < CFG["min_days"]:
            print(f"{dc}: {days:.1f} days < min_days {CFG['min_days']}, left out")
            continue
        n_train = int(0.3 * len(df))
        req = df.filter(like=".requests").iloc[:n_train]
        keep_sides = {c.rsplit(".", 1)[0] for c in req if (req[c] > 0).mean() >= CFG["min_train_traffic"]}
        meta = [m for m in meta if m["metric"].rsplit(".", 1)[0] in keep_sides]
        df = df[[m["metric"] for m in meta]].astype("float32")
        df.index.name = "timestamp"
        df.reset_index().to_parquet(OUT / f"series.parquet/{dc}.parquet", index=False)
        t0, t1 = df.index[0], df.index[-1]
        for e in events.itertuples():
            if e.start <= t1 and e.end >= t0:
                labels.append(dict(entity=dc, label_id=e.label_id, start=e.start, end=e.end, kind=e.kind))
        for i, r in enumerate(d[d.location == dc].sort_values("start").itertuples()):
            if r.start <= t1 and r.end >= t0:
                changes.append(dict(entity=dc, change_id=f"{dc}:downtime{i}", start=r.start, end=r.end,
                                    change_type=CFG["documented_change_type"], source="documented"))
        metrics += [dict(entity=dc, **m) for m in meta]
        report.append(dict(entity=dc, rows=len(df), days=round(days, 1), metrics=len(meta), services=len({m["service"] for m in meta}),
                           platform_gap_rows=int(missing.loc[t0:t1].sum()),
                           **{f"incidents_{s}": int((split_of(pd.DatetimeIndex([l["start"] for l in labels if l["entity"] == dc]), df.index) == s).sum())
                              for s in ("train", "calibration", "stream")},
                           **{f"changes_{s}": int((split_of(pd.DatetimeIndex([c["start"] for c in changes if c["entity"] == dc]), df.index) == s).sum())
                              for s in ("train", "calibration", "stream")}))
        print(report[-1])

    ts = {c: "datetime64[ns]" for c in ("start", "end")}
    pd.DataFrame(labels, columns=["entity", "label_id", "start", "end", "kind"]).astype(ts).to_parquet(OUT / "labels.parquet", index=False)
    pd.DataFrame(changes, columns=["entity", "change_id", "start", "end", "change_type", "source"]).astype(ts).to_parquet(OUT / "changes.parquet", index=False)
    pd.DataFrame(columns=["entity", "label_id", "level", "target"]).astype("str").to_parquet(OUT / "rootcause.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(OUT / "metrics.parquet", index=False)
    pd.DataFrame(report).to_csv(OUT / "prepare_report.csv", index=False)
    files = [dict(file=p.name, url=ZENODO + p.name, sha256=digest(p, "sha256"), bytes=p.stat().st_size)
             for p in (f, RAW / "anomaly_windows.csv", RAW / "location_downtime.csv", RAW / "demo.ipynb")]
    (OUT / "SOURCES.json").write_text(json.dumps(dict(
        dataset="IBM Console", version=CFG["version"], data_licence=CFG["data_licence"], retrieved="2026-12-12",
        bootstrap_unit=CFG["bootstrap_unit"],
        bootstrap_note="incident labels are platform-wide; the data centres share them and form ONE bootstrap unit",
        files=files), indent=1) + "\n")


if __name__ == "__main__":
    main()
