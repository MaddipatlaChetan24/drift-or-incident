"""Shared retraining bookkeeping. See NOTES.md for every choice made here."""
from __future__ import annotations

import numpy as np

from src.interfaces import Calibration, Decision, WindowObs


class Baseline:
    name = "base"
    defaults: dict = {}
    # buffer: sliding training-buffer length in windows; None = length of the initial training period
    # min_gap: minimum number of windows between two retrains (0 = no limit)
    common = {"buffer": None, "min_gap": 0}

    def __init__(self, cfg: dict | None = None):
        known = {**self.common, **self.defaults}
        if unknown := set(cfg or {}) - set(known):
            raise ValueError(f"unknown {self.name} settings: {sorted(unknown)}")
        self.cfg = {**known, **(cfg or {})}
        self.metrics: list[str] = []
        self.last_retrain: int | None = None

    def calibrate(self, cal: Calibration) -> None:
        self.metrics = list(cal.metrics)
        # idx counts from the start of training, so the first calibration idx is the training length.
        self.buffer = int(self.cfg["buffer"] or max(cal.obs[0].idx, 1))

    def on_retrained(self, idx: int) -> None:
        self.last_retrain = idx

    def gap_ok(self, idx: int) -> bool:
        return self.last_retrain is None or idx - self.last_retrain >= self.cfg["min_gap"]

    def sliding_start(self, idx: int) -> int:
        return max(0, idx - self.buffer + 1)

    def alarm_decision(self, obs: WindowObs, verdict: str = "incident") -> Decision:
        """Report the detector's own top-3 metrics on an alarm.

        `page` stays None: every alarm of a baseline pages, whatever the verdict.
        """
        if not obs.is_alarm:
            return Decision()
        order = np.argsort(-np.nan_to_num(obs.attribution), kind="stable")[:3]
        return Decision(verdict=verdict, top_metrics=[self.metrics[i] for i in order])
