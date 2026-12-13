"""Microsoft Cloud Monitoring -> data/processed/mscloud/ (cleaning steps: data/processed/README.md).

    .venv/bin/python -I scripts/prepare_mscloud.py
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _univariate import ROOT, check_source, collapse, keep, split_counts, write  # noqa: E402

RAW = ROOT / "data/raw/mscloud"
OUT = ROOT / "data/processed/mscloud"
CFG = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())["mscloud"]


def main():
    check_source(RAW, OUT)
    series, labels, metrics, report = {}, [], [], []
    for f in sorted((RAW / "x/data").glob("*/*.csv")):
        name, domain = f.stem, f.parent.name
        raw = pd.read_csv(f)
        # one file (api-01) has a trailing Z; the others carry no zone. Stored as naive UTC / as given.
        t = pd.to_datetime(raw["TimeStamp"], format="ISO8601", utc=True).dt.tz_localize(None).astype("datetime64[ns]")
        df, removed, differing = collapse(pd.DataFrame({"timestamp": t, "value": raw["Value"].astype("float64"),
                                                        "label": raw["Label"].astype(int)}))
        run = (df["label"] != df["label"].shift(fill_value=0)).cumsum()[df["label"] == 1]  # contiguous labelled rows
        lab = pd.DataFrame([dict(entity=name, label_id=f"{name}:{i}", start=g["timestamp"].iloc[0], end=g["timestamp"].iloc[-1],
                                 kind="expert_points") for i, (_, g) in enumerate(df.loc[run.index].groupby(run))],
                           columns=["entity", "label_id", "start", "end", "kind"])
        step = df["timestamp"].diff().mode()[0]
        row = dict(entity=name, domain=domain, raw_rows=len(raw), rows=len(df), duplicate_rows_removed=removed,
                   duplicate_timestamps_with_differing_values=differing, missing_values=int(df["value"].isna().sum()),
                   gaps=int((df["timestamp"].diff() > step).sum()), incidents=len(lab), **keep(df, CFG["min_rows"]))
        row["kept"] = row["long_enough"] and row["train_varies"]
        if row["kept"]:
            row |= split_counts(lab, pd.DatetimeIndex(df["timestamp"]))
            series[name] = df[["timestamp", "value"]].astype({"value": "float32"})
            labels += lab.to_dict("records")
            metrics.append(dict(entity=name, metric="value", service=None, kind="gauge", lower=0.0, upper=float("nan"),
                                domain=domain, cloud_data=True))
        report.append(row)
        print(row)
    write(OUT, series, labels, metrics, report)


if __name__ == "__main__":
    main()
