"""Contract checks on whatever has been prepared under data/processed/ (skipped when nothing is)."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

import src.loaders as loaders

SCENARIOS = yaml.safe_load((loaders.ROOT / "configs/drift.yaml").read_text())["scenarios"]
READY = sorted(p.parent.name for p in loaders.PROCESSED.glob("*/series.parquet"))
PAIRS = [(d, e) for d in READY for e in loaders.list_entities(d)]
NO_DRIFT = ("rcaeval",)  # root-cause cases, scored one by one (C2); never drift-injected


@pytest.mark.parametrize("dataset,name", PAIRS)
def test_entity(dataset, name):
    e = loaders.load_entity(dataset, name)
    assert e.series.index.is_monotonic_increasing and e.series.index.is_unique
    assert (e.series.dtypes == "float32").all() and not np.isinf(e.series.to_numpy()).any()
    assert e.series.notna().any().all()
    assert list(e.labels.columns) == ["entity", "label_id", "start", "end", "kind"]
    assert list(e.changes.columns) == ["entity", "change_id", "start", "end", "change_type", "source"]
    assert set(e.changes["source"]) <= {"documented"}
    assert set(e.services) <= set(e.series.columns)
    for t in (e.labels, e.changes):
        assert (t["end"] >= t["start"]).all()
        assert (t["start"] <= e.series.index[-1]).all() and (t["end"] >= e.series.index[0]).all()


@pytest.mark.parametrize("dataset,name", [p for p in PAIRS if p[0] not in NO_DRIFT])
def test_injection(dataset, name):
    rules = yaml.safe_load(loaders.CONFIG.read_text())[dataset]
    excluded, frozen = rules.get("drift_exclude_types", []), rules.get("drift_frozen_metrics", [])
    assert set(frozen) <= set(pd.read_parquet(loaders.PROCESSED / dataset / "metrics.parquet")["metric"])
    out = loaders.load_entity(dataset, name, drift=SCENARIOS["mixed"], seed=0)
    new = out.changes[out.changes["source"] == "injected"]
    assert {"calibration", "streaming"} == set(new["part"])
    assert not set(new["change_type"]) & set(excluded)
    frozen = [m for m in frozen if m in out.series]
    assert out.series[frozen].equals(loaders.load_entity(dataset, name).series[frozen])
    for r in new.itertuples():
        end = r.end if pd.notna(r.end) else r.start
        assert not ((out.labels["start"] <= end) & (out.labels["end"] >= r.start)).any()


@pytest.mark.parametrize("dataset", READY)
def test_sources(dataset):
    s = json.loads((loaders.PROCESSED / dataset / "SOURCES.json").read_text())
    assert s["data_licence"] and s["version"]
    assert all(len(f["sha256"]) == 64 and f["url"].startswith("https://") for f in s["files"])


NO_LOAD = ("exathlon", "nab", "mscloud")  # load rises are labelled anomalies (Exathlon) or excluded by C11


def test_no_new_load_rule():
    rules = yaml.safe_load(loaders.CONFIG.read_text())
    assert all("new_load" in rules[d]["drift_exclude_types"] for d in NO_LOAD)


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("dataset,name", [p for p in PAIRS if p[0] in NO_LOAD])
def test_no_new_load(dataset, name, scenario):
    for seed in range(5):
        assert "new_load" not in set(loaders.load_entity(dataset, name, SCENARIOS[scenario], seed).changes["change_type"])
