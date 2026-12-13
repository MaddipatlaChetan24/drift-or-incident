"""Synthetic toy entity. Toy data lives in tests only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.interfaces import Calibration, Entity, WindowObs  # noqa: E402

METRICS = ["cpu_a", "mem_a", "cpu_b", "mem_b", "cpu_c", "mem_c"]
SERVICES = {m: m[-1] for m in METRICS}


def make_entity(rows: int = 2000, seed: int = 0, n_metrics: int = 6) -> Entity:
    """Rows 0-600 train, 600-800 calibrate (incident at 700-720), then one incident (1000-1030, one metric)
    and one permanent benign shift of every metric from row 1300."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=rows, freq="min", name="timestamp")
    X = rng.normal(size=(rows, n_metrics)) + np.sin(np.arange(rows) / 20)[:, None]
    X[700:720, 0] += 8
    X[1000:1030, 0] += 8
    X[1300:] += 4
    m = METRICS[:n_metrics]
    labels = pd.DataFrame({"entity": "toy", "label_id": ["cal", "inc"], "start": idx[[700, 1000]],
                           "end": idx[[719, 1029]], "kind": "incident"})
    changes = pd.DataFrame({"entity": "toy", "change_id": ["doc", "inj"], "start": idx[[1300, 1310]],
                            "end": idx[[1500, 1310]], "change_type": ["deploy", "level_shift"],
                            "source": ["documented", "injected"]})
    root = pd.DataFrame({"entity": "toy", "label_id": ["inc"], "level": "metric", "target": m[0]})
    return Entity("toy", "toy", pd.DataFrame(X.astype("float32"), idx, m), labels, changes, root,
                  {k: SERVICES[k] for k in m})


@pytest.fixture
def entity() -> Entity:
    return make_entity()


NO_CHANGES = pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])})


def make_obs(idx: int, attribution, x=None, alarm: bool = False, changes=None, stride_min: int = 4,
             window: int = 8) -> WindowObs:
    attribution = np.asarray(attribution, dtype=float)
    t0 = pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=idx * stride_min)
    x = np.zeros((window, len(attribution))) if x is None else np.broadcast_to(x, (window, len(attribution)))
    return WindowObs(idx, t0, t0 + pd.Timedelta(minutes=window - 1), np.array(x, dtype=np.float32), 0.0, 0.0,
                     alarm, attribution, NO_CHANGES if changes is None else changes)


def make_calibration(n: int = 80, m: int = 4, services=None, first: int = 100, seed: int = 0,
                     alarms=(), incident=(), drift=()) -> Calibration:
    rng = np.random.default_rng(seed)
    obs = [make_obs(first + i, rng.normal(size=m), rng.normal(size=(8, m)) * 0.1, i in alarms) for i in range(n)]
    mask = lambda s: np.array([i in s for i in range(n)], dtype=bool)
    return Calibration(obs, mask(set(incident)), mask(set(drift)), [f"m{j}" for j in range(m)], services or {}, seed)
