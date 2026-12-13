"""NAB realKnownCause -> data/processed/nab/ (cleaning steps: data/processed/README.md).

    .venv/bin/python -I scripts/prepare_nab.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _univariate import ROOT, check_source, collapse, keep, split_counts, write  # noqa: E402

RAW = ROOT / "data/raw/nab"
OUT = ROOT / "data/processed/nab"
CFG = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())["nab"]

# Per file, from NAB data/README.md: (cloud data?, lower, upper bound of the value). Temperatures may be negative.
FILES = {
    "cpu_utilization_asg_misconfiguration": (True, 0.0, 100.0),   # AWS cluster CPU %
    "ec2_request_latency_system_failure": (True, 0.0, 100.0),     # README: "CPU usage data from a server" (AWS)
    "ambient_temperature_system_failure": (False, np.nan, np.nan),
    "machine_temperature_system_failure": (False, np.nan, np.nan),
    "nyc_taxi": (False, 0.0, np.nan),
    "rogue_agent_key_hold": (False, 0.0, np.nan),
    "rogue_agent_key_updown": (False, 0.0, np.nan),
}


def main():
    check_source(RAW, OUT)
    windows = json.loads((RAW / "x/labels/combined_windows.json").read_text())
    series, labels, metrics, report = {}, [], [], []
    for name, (cloud, lower, upper) in FILES.items():
        raw = pd.read_csv(RAW / f"x/data/realKnownCause/{name}.csv")
        df = pd.DataFrame({"timestamp": pd.to_datetime(raw["timestamp"]).astype("datetime64[ns]"),
                           "value": raw["value"].astype("float64"), "label": 0})
        df, removed, differing = collapse(df)
        lab = pd.DataFrame([dict(entity=name, label_id=f"{name}:{i}", start=pd.Timestamp(a), end=pd.Timestamp(b), kind="nab_window")
                            for i, (a, b) in enumerate(windows[f"realKnownCause/{name}.csv"])])
        row = dict(entity=name, cloud_data=cloud, raw_rows=len(raw), rows=len(df), duplicate_rows_removed=removed,
                   duplicate_timestamps_with_differing_values=differing, **keep(df, CFG["min_rows"]))
        row["kept"] = row["long_enough"] and row["train_varies"]
        if row["kept"]:
            row |= split_counts(lab, pd.DatetimeIndex(df["timestamp"]))
            series[name] = df[["timestamp", "value"]].astype({"value": "float32"})
            labels += lab.to_dict("records")
            metrics.append(dict(entity=name, metric="value", service=None, kind="gauge", lower=lower, upper=upper, cloud_data=cloud))
        report.append(row)
        print(row)
    write(OUT, series, labels, metrics, report)


if __name__ == "__main__":
    main()
