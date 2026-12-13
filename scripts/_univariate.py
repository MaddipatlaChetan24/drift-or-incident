"""Shared steps of scripts/prepare_nab.py and scripts/prepare_mscloud.py (univariate datasets, one metric = `value`)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TS = {"start": "datetime64[ns]", "end": "datetime64[ns]"}


def check_source(raw: Path, out: Path):
    """The tarball must match a SHA-256 in SOURCES.json: the one recorded at download (`url`, branch head) or the one
    of the same commit's tarball (`pinned_url`; same files, other top folder name, so other bytes)."""
    for f in json.loads((out / "SOURCES.json").read_text())["files"]:
        with open(raw / f["file"], "rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() not in (f["sha256"], f.get("pinned_sha256")):
                raise SystemExit(f"{raw / f['file']} differs from SOURCES.json")


def collapse(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Rows sharing a timestamp -> one row: mean value, label 1 if any copy is labelled.

    Returns the table, the number of rows removed and how many repeated timestamps had differing values."""
    g = df.groupby("timestamp", sort=True)
    differing = int((g["value"].nunique() > 1).sum())
    out = g.agg(value=("value", "mean"), label=("label", "max")).reset_index()
    return out, len(df) - len(out), differing


def keep(df: pd.DataFrame, min_rows: int) -> dict:
    """Length rule, and a training part (first 30%) that varies: a constant one has no scale (same test as src/drift_inject.py)."""
    x = df["value"].iloc[: int(0.3 * len(df))]
    sd, mean = x.std(ddof=0), abs(x.mean())
    return dict(long_enough=len(df) >= min_rows, train_varies=bool(sd > 1e-6 * max(1.0, mean)))


def split_of(t, index: pd.DatetimeIndex):
    """train / calibration / stream by rows, as src/stream.py cuts them."""
    n = len(index)
    cuts = index[[int(0.3 * n), int(0.3 * n) + int(0.1 * n)]]
    return np.where(t < cuts[0], "train", np.where(t < cuts[1], "calibration", "stream"))


def split_counts(labels: pd.DataFrame, index: pd.DatetimeIndex) -> dict:
    """Incidents by the split their start falls in, plus those running into calibration from training."""
    out = {f"incidents_{s}": int((split_of(labels["start"], index) == s).sum()) for s in ("train", "calibration", "stream")}
    n = len(index)
    cal0 = index[int(0.3 * n)]
    out["incidents_running_into_calibration"] = int(((labels["start"] < cal0) & (labels["end"] >= cal0)).sum())
    return out


def write(out: Path, series: dict[str, pd.DataFrame], labels: list[dict], metrics: list[dict], report: list[dict]):
    (out / "series.parquet").mkdir(parents=True, exist_ok=True)
    for old in (out / "series.parquet").glob("*.parquet"):  # an entity dropped by a rule must not linger
        old.unlink()
    for name, df in series.items():
        df.to_parquet(out / f"series.parquet/{name}.parquet", index=False)
    pd.DataFrame(labels, columns=["entity", "label_id", "start", "end", "kind"]).astype(TS).to_parquet(out / "labels.parquet", index=False)
    cols = ["entity", "change_id", "start", "end", "change_type", "source"]
    pd.DataFrame(columns=cols).astype({**TS, **{c: "str" for c in cols if c not in TS}}).to_parquet(out / "changes.parquet", index=False)
    pd.DataFrame(columns=["entity", "label_id", "level", "target"]).astype("str").to_parquet(out / "rootcause.parquet", index=False)
    pd.DataFrame(metrics).astype({"service": "str"}).to_parquet(out / "metrics.parquet", index=False)
    pd.DataFrame(report).to_csv(out / "prepare_report.csv", index=False)
