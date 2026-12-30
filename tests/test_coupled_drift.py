"""Coordinated drift: moves metrics together, in stages, never touches the training part or a labelled incident."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import coupled_drift
from src import loaders

coupled_drift.install()
ROOT = Path(__file__).resolve().parents[1]
CASES = [(d, n) for d in ("exathlon", "ibmconsole") if (ROOT / f"data/processed/{d}/series.parquet").exists()
         for n in loaders.list_entities(d)[:2]]  # empty, so skipped, until the data are prepared


@pytest.mark.parametrize("dataset,name", CASES)
def test_coupled(dataset, name):
    cfg = coupled_drift.SCENARIOS["coupled"]
    a, b = loaders.load_entity(dataset, name), loaders.load_entity(dataset, name, drift=cfg, seed=0)
    again = loaders.load_entity(dataset, name, drift=cfg, seed=0)
    assert np.array_equal(b.series.to_numpy(), again.series.to_numpy(), equal_nan=True)
    n = len(a.series)
    D = (b.series - a.series.astype("float32")).fillna(0).to_numpy()
    assert not D[: int(0.3 * n)].any()
    inj = b.changes[b.changes["source"] == "injected"]
    assert set(inj["change_type"]) == {"coupled_shift", "rollout"}
    step = a.series.index.to_series().diff().median()
    for r in inj.itertuples():
        end = r.end if r.persistence == "temporary" else r.start
        assert not ((a.labels["start"] <= end) & (a.labels["end"] >= r.start - 8 * step)).any()
    r = inj[inj["change_type"] == "rollout"].iloc[0]
    first = np.array([np.argmax(D[int(r.row):, j] != D[int(r.row) - 1, j]) for j in range(D.shape[1])])
    moved = [a.series.columns.get_loc(m) for m in json.loads(r.metrics)]
    assert len(set(np.round(first[moved] / 8))) >= 2  # staged, not simultaneous
