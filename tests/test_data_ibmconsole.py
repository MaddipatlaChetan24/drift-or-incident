"""IBM Console prepared data (skipped until scripts/prepare_ibmconsole.py has run)."""
import json

import pandas as pd
import pytest
import yaml

import src.loaders as loaders

D = loaders.PROCESSED / "ibmconsole"
pytestmark = pytest.mark.skipif(not (D / "series.parquet").is_dir(), reason="ibmconsole not prepared")
RULES = yaml.safe_load(loaders.CONFIG.read_text())["ibmconsole"]


def entities():
    return [loaders.load_entity("ibmconsole", n) for n in loaders.list_entities("ibmconsole")]


def test_entities_are_long_regular_and_grouped_by_component():
    for e in entities():
        idx = e.series.index
        assert idx[-1] - idx[0] >= pd.Timedelta(days=RULES["min_days"])
        assert (idx.to_series().diff().dropna() == pd.Timedelta("5min")).all()
        assert set(e.services) == set(e.series.columns)
        assert all(v.startswith("component") and m.startswith(v + ".") for m, v in e.services.items())
        shares = e.series.filter(like="_share")
        assert ((shares >= 0) & (shares <= 1) | shares.isna()).all().all()
        assert (e.series.filter(like=".requests").fillna(0) >= 0).all().all()


def test_downtimes_are_never_called_benign():
    c = pd.read_parquet(D / "changes.parquet")
    assert len(c) and set(c["change_type"]) == {"downtime_planned_or_unplanned"} and set(c["source"]) == {"documented"}
    assert c["change_id"].is_unique


def test_labels_are_platform_wide_and_one_bootstrap_unit():
    lab = pd.read_parquet(D / "labels.parquet")
    ids = lab.drop_duplicates("label_id").set_index("label_id")[["start", "end"]]
    assert (lab.set_index("label_id")[["start", "end"]] == ids.loc[lab["label_id"]].to_numpy()).all().all()
    parts = "+".join(ids.index).split("+")  # overlapping raw windows are merged, never split or reused
    assert len(parts) == len(set(parts))
    s = json.loads((D / "SOURCES.json").read_text())
    assert s["bootstrap_unit"] == "dataset" == RULES["bootstrap_unit"]
