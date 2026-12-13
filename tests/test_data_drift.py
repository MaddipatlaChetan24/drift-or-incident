"""Drift injection and loaders, on synthetic data."""
import numpy as np
import pandas as pd
import pytest
import yaml

import src.loaders as loaders
from src.drift_inject import inject
from src.interfaces import Entity

SCENARIOS = yaml.safe_load((loaders.ROOT / "configs/drift.yaml").read_text())["scenarios"]
N = 8000


def make(labels=((4500, 4700), (6000, 6200)), n_metrics=12):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-01-01", periods=N, freq="5s", name="timestamp", unit="ns")
    cols = [f"s{i % 4}.m{i}" for i in range(n_metrics)]
    X = pd.DataFrame(50 + rng.normal(size=(N, n_metrics)), idx, cols, dtype="float32")
    lab = pd.DataFrame([dict(entity="e", label_id=str(i), start=idx[a], end=idx[b], kind="x") for i, (a, b) in enumerate(labels)],
                       columns=["entity", "label_id", "start", "end", "kind"])
    chg = pd.DataFrame(columns=["entity", "change_id", "start", "end", "change_type", "source"])
    return Entity("toy", "e", X, lab, chg, pd.DataFrame(), {c: c.split(".")[0] for c in cols})


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_scenario(name):
    for seed in range(8):
        e = make()
        out = inject(e, SCENARIOS[name], seed)
        ch, X = out.changes, out.series
        assert len(ch) and (ch["source"] == "injected").all() and ch["change_id"].is_unique
        assert X.index.equals(e.series.index) and np.isfinite(X.to_numpy()).all()
        moved = np.flatnonzero((X != e.series).any(axis=1))
        assert moved.min() >= int(0.3 * N)  # training is untouched
        cal = ch[ch["part"] == "calibration"]
        assert len(cal) and (cal["persistence"] == "temporary").all() and (cal["row"] < 0.4 * N).all()
        assert cal["end"].notna().all() and (cal["end"] < X.index[int(0.4 * N)]).all()
        assert (ch.loc[ch["part"] == "streaming", "row"] >= 0.4 * N).any()
        assert ch["end"].isna().eq(ch["persistence"] == "permanent").all()
        for r in ch.itertuples():  # logged interval, with its guard, is clear of incidents
            tail = (r.ramp_rows + SCENARIOS[name]["guard_after"]) * pd.Timedelta("5s")
            end = r.end if pd.notna(r.end) else r.start + tail
            assert not ((e.labels["start"] <= end) & (e.labels["end"] >= r.start)).any()


def test_deterministic_and_seeded():
    a, b, c = (inject(make(), SCENARIOS["mixed"], s) for s in (1, 1, 2))
    pd.testing.assert_frame_equal(a.series, b.series)
    pd.testing.assert_frame_equal(a.changes, b.changes)
    assert not a.changes["row"].equals(c.changes["row"])


def test_only_logged_metrics_and_rows_move():
    e = make()
    out = inject(e, SCENARIOS["temporary"], 3)
    expected = pd.DataFrame(False, e.series.index, e.series.columns)
    for r in out.changes.itertuples():
        expected.loc[r.start:r.end, yaml.safe_load(r.metrics)] = True
    assert not ((out.series != e.series) & ~expected).to_numpy().any()


def test_variety():
    ch = pd.concat([inject(make(), SCENARIOS["mixed"], s).changes for s in range(10)])
    assert ch["share"].min() < 0.1 and ch["share"].max() > 0.8
    assert set(ch["change_type"]) == {"level_shift", "scaling", "new_load"}
    assert {"up", "down", "mixed"} <= set(ch["sign"]) and ch["ramp_rows"].nunique() > 10


def test_excluded_type_and_bounds():
    e = make()
    bounds = pd.DataFrame({"lower": 45.0, "upper": 56.0}, index=e.series.columns)
    for s in range(5):
        out = inject(e, SCENARIOS["mixed"], s, exclude_types=["new_load"], bounds=bounds)
        assert "new_load" not in set(out.changes["change_type"])
        assert out.series.to_numpy().max() <= 56.001 and out.series.to_numpy().min() >= 44.999


def test_documented_changes_are_kept_and_avoided():
    e = make()
    e.changes = pd.DataFrame([dict(entity="e", change_id="d0", start=e.series.index[5000], end=e.series.index[5400],
                                   change_type="downtime", source="documented")])
    out = inject(e, SCENARIOS["mixed"], 0)
    assert out.changes.iloc[0]["source"] == "documented"
    new = out.changes.iloc[1:]
    assert not ((new["row"] > 4968) & (new["row"] <= 5432)).any()


def test_univariate_and_full_of_incidents():
    assert len(inject(make(n_metrics=1), SCENARIOS["mixed"], 0).changes)
    crowded = make(labels=((2400, N - 1),))
    out = inject(crowded, SCENARIOS["mixed"], 0)
    assert out.changes.empty
    assert out.changes.attrs["drift_placement"] == {"calibration": {"requested": 4, "placed": 0},
                                                    "streaming": {"requested": 6, "placed": 0}}
    pd.testing.assert_frame_equal(out.series, crowded.series)


def test_loader_round_trip(tmp_path, monkeypatch):
    e = make()
    d = tmp_path / "toy"
    (d / "series.parquet").mkdir(parents=True)
    e.series.reset_index().to_parquet(d / "series.parquet/e.parquet", index=False)
    e.labels.to_parquet(d / "labels.parquet")
    e.changes.to_parquet(d / "changes.parquet")
    pd.DataFrame(columns=["entity", "label_id", "level", "target"]).to_parquet(d / "rootcause.parquet")
    pd.DataFrame([dict(entity="e", metric=m, service=s, lower=0.0, upper=np.nan) for m, s in e.services.items()]).to_parquet(d / "metrics.parquet")
    monkeypatch.setattr(loaders, "PROCESSED", tmp_path)
    (tmp_path / "datasets.yaml").write_text("toy: {}")
    monkeypatch.setattr(loaders, "CONFIG", tmp_path / "datasets.yaml")
    assert loaders.list_entities("toy") == ["e"]
    got = loaders.load_entity("toy", "e")
    pd.testing.assert_frame_equal(got.series, e.series, check_freq=False)
    assert got.services == e.services and len(got.labels) == 2
    assert len(loaders.load_entity("toy", "e", drift=SCENARIOS["mixed"], seed=1).changes)
    with pytest.raises(FileNotFoundError):
        loaders.list_entities("absent")


@pytest.mark.parametrize("name", SCENARIOS)
def test_exathlon_rules(name):
    """No raised load, in either part: no new_load event, and the load metrics are never moved."""
    rules = yaml.safe_load(loaders.CONFIG.read_text())["exathlon"]
    assert "new_load" in rules["drift_exclude_types"]
    frozen = rules["drift_frozen_metrics"]
    e = make()
    e.series.columns = frozen + list(e.series.columns[len(frozen):])
    e.services.update({m: "driver" for m in frozen})
    for s in range(30):
        out = inject(e, SCENARIOS[name], s, exclude_types=rules["drift_exclude_types"], frozen_metrics=frozen)
        assert "new_load" not in set(out.changes["change_type"])
        assert out.series[frozen].equals(e.series[frozen])
