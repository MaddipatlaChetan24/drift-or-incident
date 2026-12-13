"""Masked variants of two baselines. The masking rule (see NOTES.md) sees only the detector's own alarms."""
from __future__ import annotations

from collections import deque

from src.adapt import DEFAULTS as ADIG
from src.interfaces import Calibration, Decision, WindowObs

from .drift import KswinRaw
from .simple import Periodic


class ShortRunMask:
    """Mask alarm runs shorter than `decision_delay`, and the windows sharing rows with them.

    A run that reaches `decision_delay` is taken for the new normal and is unmasked again.
    """

    def calibrate(self, cal: Calibration) -> None:
        super().calibrate(cal)
        self.settled: set[int] = set()        # masked for good: runs that ended short
        self.undecided: set[int] = set()      # masked for now: the current run is still short
        self.settled_until = self.run_end = None
        self.run = 0
        self.recent: deque = deque(maxlen=1000)
        self.request: int | None = None       # start of the retraining buffer asked for and not yet refitted
        for obs in cal.obs:
            self._track(obs)

    @property
    def masked(self) -> set[int]:
        return self.settled | self.undecided

    def _track(self, obs: WindowObs) -> None:
        if not obs.is_alarm:
            self._end_run()
        else:
            self.run += 1
            if self.run < self.cfg["decision_delay"]:
                self.undecided |= {obs.idx} | {i for i, end in self.recent if end >= obs.t_start}
                self.run_end = obs.t_end
            else:
                self.undecided = set()
        if self.settled_until is not None and obs.t_start <= self.settled_until:
            self.settled.add(obs.idx)
        self.recent.append((obs.idx, obs.t_end))

    def _end_run(self) -> None:
        if self.undecided:
            self.settled |= self.undecided
            self.settled_until = self.run_end
        self.run, self.undecided = 0, set()

    def on_window(self, obs: WindowObs) -> Decision:
        self._track(obs)
        d = super().on_window(obs)
        if d.retrain:
            self.request = d.retrain_from if self.request is None else min(self.request, d.retrain_from)
        if self.request is not None:
            d.exclude = {i for i in self.masked if i >= self.request}
        return d

    def on_retrained(self, idx: int) -> None:
        super().on_retrained(idx)
        self.request = None
        self._end_run()     # later alarms come from another detector


class KswinMasked(ShortRunMask, KswinRaw):
    name = "kswin_masked"
    defaults = {**KswinRaw.defaults, "decision_delay": ADIG["decision_delay"]}


class PeriodicMasked(ShortRunMask, Periodic):
    name = "periodic_masked"
    defaults = {**Periodic.defaults, "decision_delay": ADIG["decision_delay"]}
