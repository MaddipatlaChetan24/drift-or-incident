"""Shared contract between data, method and baseline code. Owned by the orchestrator; do not edit."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import pandas as pd


# ---------- data (src/loaders.py) ----------
@dataclass
class Entity:
    """One independently monitored multivariate (or univariate) series.

    Files in data/processed/{dataset}/:
      series.parquet/{entity}.parquet  wide: `timestamp` (datetime64, sorted, unique) + float32 metric columns
      labels.parquet     entity, label_id, start, end, kind          (incidents only, from the dataset)
      changes.parquet    entity, change_id, start, end, change_type, source: documented | injected
      rootcause.parquet  entity, label_id, level: metric | service, target
      metrics.parquet    entity, metric, service                     (service is null when undefined)
    """
    dataset: str
    name: str
    series: pd.DataFrame      # index = timestamp, columns = metrics
    labels: pd.DataFrame
    changes: pd.DataFrame
    rootcause: pd.DataFrame
    services: dict[str, str]  # metric -> service; empty when undefined

# src/loaders.py must expose:
#   list_entities(dataset: str) -> list[str]
#   load_entity(dataset: str, name: str, drift: dict | None = None, seed: int = 0) -> Entity
#     drift = one entry of configs/drift.yaml; applied by src/drift_inject.py, logged in Entity.changes


# ---------- detectors (src/detectors.py) ----------
class Detector(Protocol):
    name: str  # "iforest" | "conv_ae"
    def fit(self, W: np.ndarray, seed: int) -> "Detector": ...   # W: (n_windows, window_len, n_metrics)
    def score(self, W: np.ndarray) -> np.ndarray: ...            # (n,), higher = more anomalous
    def attribute(self, W: np.ndarray) -> np.ndarray: ...        # (n, n_metrics), higher = pushes score up


# ---------- streaming / adaptation ----------
@dataclass
class WindowObs:
    """Everything a policy may know at time t_end. Never contains labels or future data."""
    idx: int                          # counts all windows of the entity from 0 at the start of training
    t_start: pd.Timestamp
    t_end: pd.Timestamp
    x: np.ndarray                     # (window_len, n_metrics), scaled with training statistics
    score: float
    threshold: float
    is_alarm: bool
    attribution: np.ndarray           # (n_metrics,)
    changes: pd.DataFrame             # DOCUMENTED events only (injected ones are never shown), start <= t_end;
                                      # `end` is NaT while end > t_end; `source` removed


@dataclass
class Calibration:
    """Observations from the calibration period, for setting thresholds and fitting the gate.

    incident_mask and drift_mask are the ONLY labels visible to a policy, and only for the calibration period.
    drift_mask may include injected drift, because the gate needs examples; WindowObs.changes never does.
    """
    obs: list[WindowObs]
    incident_mask: np.ndarray
    drift_mask: np.ndarray            # calibration windows overlapping a change event
    metrics: list[str]
    services: dict[str, str]
    seed: int
    pool: list["Calibration"] = field(default_factory=list)  # calibration periods of the dataset's other entities,
                                      # cut to windows ending before this entity's stream starts


@dataclass
class Decision:
    retrain: bool = False
    recalibrate: bool = False                  # reset the threshold on recent windows without refitting
    retrain_from: int | None = None            # first window idx of the retraining buffer (<= current idx);
                                               # None = the harness's default most-recent buffer
    exclude: set[int] = field(default_factory=set)  # window idxs masked out (policy's own verdicts, never labels)
    verdict: Literal["none", "drift", "incident"] = "none"
    top_metrics: list[str] = field(default_factory=list)
    top_services: list[str] = field(default_factory=list)  # empty when services are undefined
    signature: dict[str, float] = field(default_factory=dict)
    page: bool | None = None                   # is the on-call engineer paged? None = same as is_alarm
    p_drift: float | None = None               # drift score for ROC-AUC; None if the method has none


class Policy(Protocol):
    """An adaptation method. src/stream.py calls calibrate() once, then on_window() in time order."""
    name: str
    def __init__(self, cfg: dict): ...
    def calibrate(self, cal: Calibration) -> None: ...
    def on_window(self, obs: WindowObs) -> Decision: ...
    def on_retrained(self, idx: int) -> None: ...   # called after the harness has refitted the detector

# src/stream.py owns detector fitting, scaling, refitting and threshold recalibration, identically for every
# policy, so methods differ only in WHEN they retrain and WHICH windows they mask.
# src/baselines/__init__.py exposes BASELINES: dict[str, type[Policy]] with keys
#   no_retrain, periodic, adwin_raw, kswin_raw, shap_drift, every_alarm
# src/adapt.py exposes class ADIG(Policy), name "adig".
