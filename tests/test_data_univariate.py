"""NAB and Microsoft Cloud Monitoring prepared data (skipped until scripts/prepare_{nab,mscloud}.py have run)."""
import sys

import pandas as pd
import pytest
import yaml

import src.loaders as loaders

sys.path.insert(0, str(loaders.ROOT / "scripts"))
from _univariate import collapse  # noqa: E402

READY = [d for d in ("nab", "mscloud") if (loaders.PROCESSED / d / "series.parquet").is_dir()]


def test_collapse_repeated_timestamps():
    t = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 01:00", "2020-01-01 02:00"])
    out, removed, differing = collapse(pd.DataFrame({"timestamp": t, "value": [1.0, 2.0, 4.0, 5.0], "label": [0, 1, 0, 0]}))
    assert removed == 1 and differing == 1
    assert out["value"].tolist() == [1.0, 3.0, 5.0] and out["label"].tolist() == [0, 1, 0]


@pytest.mark.parametrize("dataset", READY)
def test_rules_and_report(dataset):
    rules = yaml.safe_load(loaders.CONFIG.read_text())[dataset]
    rep = pd.read_csv(loaders.PROCESSED / dataset / "prepare_report.csv")
    assert sorted(rep.loc[rep["kept"], "entity"]) == loaders.list_entities(dataset)
    assert (rep["kept"] == ((rep["rows"] >= rules["min_rows"]) & rep["train_varies"])).all()
    labels = pd.read_parquet(loaders.PROCESSED / dataset / "labels.parquet")
    for name in loaders.list_entities(dataset):
        e = loaders.load_entity(dataset, name)
        assert list(e.series.columns) == ["value"] and not e.services and e.changes.empty and e.rootcause.empty
        assert len(e.series) == rep.set_index("entity").loc[name, "rows"] >= rules["min_rows"]
    kept = rep[rep["kept"]]
    assert kept[["incidents_train", "incidents_calibration", "incidents_stream"]].to_numpy().sum() == len(labels)


@pytest.mark.skipif("nab" not in READY, reason="nab not prepared")
def test_nab_labels_kept_as_incidents():
    lab = pd.read_parquet(loaders.PROCESSED / "nab/labels.parquet")
    n = lab.groupby("entity").size()
    assert n["cpu_utilization_asg_misconfiguration"] == 1 and n["nyc_taxi"] == 5  # the clashing labels stay incidents
    m = pd.read_parquet(loaders.PROCESSED / "nab/metrics.parquet").set_index("entity")["cloud_data"]
    assert set(m[m].index) == {"cpu_utilization_asg_misconfiguration", "ec2_request_latency_system_failure"}


@pytest.mark.skipif("mscloud" not in READY, reason="mscloud not prepared")
def test_mscloud_all_duplicates_counted():
    rep = pd.read_csv(loaders.PROCESSED / "mscloud/prepare_report.csv")
    assert rep["duplicate_rows_removed"].sum() == 241 and len(rep) == 60  # as counted in results/datasets.csv
