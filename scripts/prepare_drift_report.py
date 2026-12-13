"""How many requested drift events fit, per entity, scenario and seed -> data/processed/{dataset}/drift_placement.csv

    .venv/bin/python scripts/prepare_drift_report.py exathlon
"""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src.loaders import PROCESSED, list_entities, load_entity

logging.disable(logging.WARNING)  # the same counts go into the table
rows = []
for scenario, cfg in yaml.safe_load((ROOT / "configs/drift.yaml").read_text())["scenarios"].items():
    for name in list_entities(sys.argv[1]):
        for seed in range(5):
            c = load_entity(sys.argv[1], name, cfg, seed).changes
            p = c.attrs["drift_placement"]
            s = c[c["part"] == "streaming"]
            rows.append(dict(entity=name, scenario=scenario, seed=seed, **{f"{k}_{v}": p[k][v] for k in p for v in p[k]},
                             streaming_permanent=(s["persistence"] == "permanent").sum()))
df = pd.DataFrame(rows)
df.to_csv(PROCESSED / sys.argv[1] / "drift_placement.csv", index=False)
print(df.groupby(["scenario", "entity"]).sum(numeric_only=True).drop(columns="seed").to_string())
