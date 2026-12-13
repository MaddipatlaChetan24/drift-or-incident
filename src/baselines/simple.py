"""Policies without a drift test."""
from __future__ import annotations

import pandas as pd

from src.adapt import DEFAULTS as ADIG
from src.interfaces import Calibration, Decision, WindowObs

from .base import Baseline


class NoRetrain(Baseline):
    name = "no_retrain"

    def on_window(self, obs: WindowObs) -> Decision:
        return self.alarm_decision(obs)


class Periodic(Baseline):
    """Blind sliding-window retraining every `period` of wall-clock time."""
    name = "periodic"
    defaults = {"period": "1D"}

    def calibrate(self, cal: Calibration) -> None:
        super().calibrate(cal)
        self.period = pd.Timedelta(self.cfg["period"])
        # A stream much shorter than the period would never retrain.
        self.period = min(self.period, cal.obs[-1].t_end - cal.obs[0].t_start)
        self.anchor = cal.obs[-1].t_end

    def on_window(self, obs: WindowObs) -> Decision:
        d = self.alarm_decision(obs)
        if obs.t_end - self.anchor >= self.period and self.gap_ok(obs.idx):
            self.anchor = obs.t_end
            self.act(d, obs)
        return d

    def act(self, d: Decision, obs: WindowObs) -> None:
        d.retrain, d.retrain_from = True, self.sliding_start(obs.idx)


class RecalibrateOnly(Periodic):
    """Same schedule as `periodic`, but only the threshold is reset; the detector is never refitted."""
    name = "recalibrate_only"

    def act(self, d: Decision, obs: WindowObs) -> None:
        # Same buffer as `periodic`, so the harness resets both thresholds on the same windows.
        d.recalibrate, d.retrain_from = True, self.sliding_start(obs.idx)


class EveryAlarm(Baseline):
    """Treats each alarming window as drift and retrains at once."""
    name = "every_alarm"

    def on_window(self, obs: WindowObs) -> Decision:
        d = self.alarm_decision(obs, verdict="drift")
        if obs.is_alarm and self.gap_ok(obs.idx):
            d.retrain, d.retrain_from = True, self.sliding_start(obs.idx)
        return d


class AlarmRun(Baseline):
    """Counts consecutive alarming windows. The default length is ADIG's decision delay."""
    defaults = {"decision_delay": ADIG["decision_delay"]}

    def calibrate(self, cal: Calibration) -> None:
        super().calibrate(cal)
        self.run = 0
        self.waiting = False

    def count(self, obs: WindowObs) -> int:
        self.run = self.run + 1 if obs.is_alarm else 0
        return self.run

    def on_retrained(self, idx: int) -> None:
        super().on_retrained(idx)
        self.run = 0          # later alarms come from another detector
        self.waiting = False


class KAlarms(AlarmRun):
    """k consecutive alarms mean drift: retrain from the first of them."""
    name = "k_alarms"

    def on_window(self, obs: WindowObs) -> Decision:
        k = self.cfg["decision_delay"]
        n = self.count(obs)
        d = self.alarm_decision(obs, "drift" if n >= k or self.waiting else "incident")
        if n >= k and not self.waiting and self.gap_ok(obs.idx):
            self.waiting = True
            d.retrain, d.retrain_from = True, max(0, obs.idx - n + 1)
        return d


class KWindowPage(AlarmRun):
    """Never retrains; pages only from the k-th consecutive alarm on."""
    name = "k_window_page"

    def on_window(self, obs: WindowObs) -> Decision:
        due = self.count(obs) >= self.cfg["decision_delay"]
        d = self.alarm_decision(obs) if due else Decision()
        d.page = due
        return d
