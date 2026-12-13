"""Load prepared entities from data/processed/ (file layout: src/interfaces.py)."""
from pathlib import Path

import pandas as pd
import yaml

from src.drift_inject import inject
from src.interfaces import Entity

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
CONFIG = ROOT / "configs/datasets.yaml"


def _dir(dataset: str) -> Path:
    d = PROCESSED / dataset
    if not (d / "series.parquet").is_dir():
        raise FileNotFoundError(f"dataset {dataset!r} is not prepared: {d}")
    return d


def list_entities(dataset: str) -> list[str]:
    return sorted(p.stem for p in (_dir(dataset) / "series.parquet").glob("*.parquet"))


def load_entity(dataset: str, name: str, drift: dict | None = None, seed: int = 0) -> Entity:
    """`drift` is one scenario of configs/drift.yaml; every injected event is logged in Entity.changes."""
    d = _dir(dataset)
    series = pd.read_parquet(d / "series.parquet" / f"{name}.parquet").set_index("timestamp")

    def table(kind: str) -> pd.DataFrame:
        t = pd.read_parquet(d / f"{kind}.parquet")
        return t[t["entity"] == name].reset_index(drop=True)

    metrics = table("metrics")
    entity = Entity(dataset, name, series, table("labels"), table("changes"), table("rootcause"),
                    dict(metrics.dropna(subset="service")[["metric", "service"]].itertuples(index=False)))
    if drift:
        settings = yaml.safe_load(CONFIG.read_text())[dataset]  # unknown dataset: stop, its drift rules are unset
        entity = inject(entity, drift, seed, exclude_types=settings.get("drift_exclude_types", ()),
                        frozen_metrics=settings.get("drift_frozen_metrics", ()),
                        bounds=metrics.set_index("metric")[["lower", "upper"]])
    return entity
