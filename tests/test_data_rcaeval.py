"""RCAEval preparation and RQ3 scoring without look-ahead (prepared-data checks skip until prepare_rcaeval.py ran)."""
import sys

import numpy as np
import pandas as pd
import pytest

import src.loaders as loaders

sys.path.insert(0, str(loaders.ROOT / "scripts"))
from prepare_rcaeval import read_case, service_of  # noqa: E402
from run_rcaeval import score_case, windows  # noqa: E402

READY = (loaders.PROCESSED / "rcaeval/series.parquet").is_dir()
RUN = dict(window=16, stride=4, holdout_frac=0.3, threshold_quantile=0.99)


def test_read_case_dedup_and_misaligned_errors():
    raw = pd.DataFrame({"time": [3, 1, 2, 2, np.nan, np.nan], "a_cpu": [3.0, 1.0, 2.0, 9.0, 5.0, 6.0],
                        "b_mem": [np.nan] * 3 + [1.0] * 3,
                        "time.1": [3, 1, 2, 2, np.nan, np.nan], "a_error": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]})
    s = read_case(raw, fault_start=3)
    assert list(s.columns) == ["timestamp", "a_cpu", "a_error"]  # never seen before the fault: gone; aligned error kept
    assert s["a_cpu"].tolist() == [1.0, 2.0, 3.0]  # no-time rows gone, sorted, first of a repeated timestamp kept
    assert s["timestamp"].notna().all()
    raw["time.1"] = raw["time"] + 582
    assert list(read_case(raw, 3).columns) == ["timestamp", "a_cpu"]   # misaligned error block dropped
    assert service_of("carts-db_cpu") == "carts-db" and service_of("ts-auth-service_latency-90") == "ts-auth-service"


def test_windows_split_before_fault():
    fit, hold, post = windows(400, 200, 16, 4, 0.3)
    assert (hold + 16 <= 200).all() and (fit + 16 <= hold[0]).all() and (post + 16 > 200).all()
    assert len(fit) + len(hold) + len(post) == len(range(0, 400 - 16 + 1, 4)) - len(range(fit[-1] + 4, hold[0], 4))


def toy(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=400, freq="s")
    X = rng.normal(size=(400, 6)).astype("float32")
    X[200:, 2:4] += 6  # fault in service b from row 200
    m = ["a_cpu", "a_mem", "b_cpu", "b_mem", "c_cpu", "c_mem"]
    return pd.DataFrame(X, idx, m), {k: k[0] for k in m}, idx[200]


@pytest.mark.parametrize("detector,cfg", [("iforest", {}),
                                          ("conv_ae", {"epochs": 3, "device": "cpu"}), (None, {})])
def test_no_look_ahead(detector, cfg):
    """Rows after the scored window cannot change the result: replace them with garbage, get the same answer."""
    series, services, start = toy()
    r = score_case(series, services, start, detector, cfg, seed=0, run=RUN)
    assert r["alarm"]
    later = series.index > r["window_end"]
    assert later.any()
    series.loc[later] = np.random.default_rng(1).normal(50, 30, size=(later.sum(), 6)).astype("float32")
    r2 = score_case(series, services, start, detector, cfg, seed=0, run=RUN)
    assert r2["ranked"] == r["ranked"] and r2["window_end"] == r["window_end"]
    assert r2.get("threshold") == r.get("threshold") and r2.get("z_ranked") == r.get("z_ranked")
    if detector == "iforest":
        assert r["ranked"][0] == "b"


@pytest.mark.skipif(not READY, reason="run scripts/prepare_rcaeval.py first")
def test_prepared_cases():
    rep = pd.read_csv(loaders.PROCESSED / "rcaeval/prepare_report.csv", parse_dates=["fault_start"])
    assert sorted(rep.loc[rep.kept, "entity"]) == loaders.list_entities("rcaeval")
    labels = pd.read_parquet(loaders.PROCESSED / "rcaeval/labels.parquet").set_index("entity")
    roots = pd.read_parquet(loaders.PROCESSED / "rcaeval/rootcause.parquet").set_index("entity")
    metrics = pd.read_parquet(loaders.PROCESSED / "rcaeval/metrics.parquet")
    svc = metrics.groupby("entity")["service"].agg(set)
    for c in rep[rep.kept].itertuples():
        assert c.entity == f"{c.system}_{c.service}_{c.fault}_{c.rep}"
        assert roots.loc[c.entity, "target"] == c.service and c.service in svc[c.entity]
        assert labels.loc[c.entity, "start"] == c.fault_start and labels.loc[c.entity, "kind"] == c.fault
    e = loaders.load_entity("rcaeval", rep.loc[rep.kept, "entity"].iloc[0])
    assert e.series.index.is_monotonic_increasing and e.series.index.is_unique and e.changes.empty
