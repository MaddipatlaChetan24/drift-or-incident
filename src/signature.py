"""Alarm episodes and their drift signature. Everything here is causal: it uses only windows seen so far.

Undefined values are NaN, never a stand-in number:
  spread            fewer than two groups (e.g. univariate series)
  coherence         fewer than two shifted groups
  both              just after a refit, until the reference levels have been re-estimated
  change_alignment  no documented change has been seen so far
  kswin             KSWIN's window is not full yet

`signature_input` decides what is measured per metric: "attribution", or "raw" (the RawSig control): the
absolute z-score of the metric's window mean against the reference windows. Everything else is identical.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from river.drift import KSWIN

from src.attributions import Groups
from src.interfaces import Calibration, WindowObs

FEATURES = ["spread", "coherence", "persistence", "change_alignment", "kswin"]


# ---------- episodes ----------
@dataclass
class Episode:
    onset: int                      # idx of the first alarmed window
    last_alarm: int
    n_alarms: int = 0
    obs: list[WindowObs] = field(default_factory=list)  # first `keep` alarmed windows
    closed: bool = False
    verdict: str = "none"


class EpisodeTracker:
    """Groups alarmed windows; `gap` consecutive non-alarm windows close an episode."""

    def __init__(self, gap: int, keep: int = 64):
        self.gap, self.keep, self.current = gap, keep, None

    def update(self, obs: WindowObs) -> Episode | None:
        """Return the open episode, or the one that closes at this window, or None."""
        ep = self.current
        if obs.is_alarm:
            if ep is None:
                ep = self.current = Episode(obs.idx, obs.idx)
            ep.last_alarm = obs.idx
            ep.n_alarms += 1
            if len(ep.obs) < self.keep:
                ep.obs.append(obs)
        elif ep is not None and obs.idx - ep.last_alarm >= self.gap:
            ep.closed = True
            self.current = None
        return ep

    def reset(self) -> None:
        self.current = None


# ---------- signature ----------
def pairwise_agreement(d: np.ndarray) -> float:
    """Mean product over pairs of directions in [-1, 1]: 1 = all agree, about 0 = unrelated (unbiased in n)."""
    n = len(d)
    if n < 2:
        return np.nan
    return float((d.sum() ** 2 - (d ** 2).sum()) / (n * (n - 1)))


class SignatureExtractor:
    """Reference levels come from calibration windows free of incidents and changes. A refit makes them
    stale (another detector, another normal), so they are re-estimated from the first `refresh_windows`
    windows after it that are not alarmed: the policy's own view, no labels."""

    def __init__(self, cal: Calibration, cfg: dict):
        self.cfg, self.seed = cfg, cal.seed
        self.q = cfg["shift_quantile"]
        self.groups = Groups(cal.metrics, cal.services)
        clean = ~cal.incident_mask & ~cal.drift_mask
        self.reference = "clean"
        if clean.sum() < cfg["min_clean"]:
            clean, self.reference = ~cal.incident_mask, "non_incident"
        if clean.sum() < cfg["min_clean"]:
            clean, self.reference = np.ones(len(cal.obs), bool), "all"
        self.clean = [o for o, c in zip(cal.obs, clean) if c]
        self._set_reference(self.clean)
        self.fresh: list[WindowObs] | None = None  # windows collected for new levels; None when not needed
        self.normal = deque(maxlen=cfg["reference_windows"])  # mean metric levels of recent normal windows
        self._new_kswin()

    def _set_reference(self, obs: list[WindowObs]) -> None:
        def stats(V):
            sd = V.std(0)
            return V.mean(0), np.where(sd > 1e-9, sd, 1.0)
        self.x_centre, self.x_scale = stats(np.array([o.x.mean(0) for o in obs]))
        self.ref = np.array([self.groups.sum(self.value(o)) for o in obs])
        self.centre, self.scale = stats(self.ref)
        self.levels: dict[float, np.ndarray] = {}

    def _new_kswin(self) -> None:
        c = self.cfg
        self.kswin = KSWIN(alpha=c["kswin_alpha"], window_size=c["kswin_window"], stat_size=c["kswin_stat"],
                           seed=self.seed)
        self.last_kswin = -1

    def value(self, obs: WindowObs) -> np.ndarray:
        """The per-metric quantity the signature is made of."""
        if self.cfg["signature_input"] == "raw":
            return np.abs(obs.x.mean(0) - self.x_centre) / self.x_scale
        return obs.attribution

    def observe(self, obs: WindowObs, episode: Episode | None) -> None:
        """Feed one window, in time order, before asking for a signature."""
        if episode is None:
            self.normal.append(obs.x.mean(0))
        if self.fresh is None:
            self._feed_kswin(obs)
        elif episode is None:
            self.fresh.append(obs)
            if len(self.fresh) >= self.cfg["refresh_windows"]:
                self._set_reference(self.fresh)
                fresh, self.fresh = self.fresh, None
                for o in fresh:
                    self._feed_kswin(o)

    def _feed_kswin(self, obs: WindowObs) -> None:
        v = self.groups.sum(self.value(obs))
        self.kswin.update(float(np.log1p(np.mean(np.abs(v - self.centre) / self.scale))))
        if self.kswin.drift_detected:
            self.last_kswin = obs.idx

    def retrained(self, new_normal: list[WindowObs]) -> None:
        """The detector was refitted: attribution history and levels restart; the drifted values are the new normal."""
        self._new_kswin()
        self.fresh = []
        self.normal.clear()
        self.normal.extend(o.x.mean(0) for o in new_normal)

    def spread_coherence(self, obs: list[WindowObs], q: float | None = None) -> tuple[float, float]:
        if len(self.groups) < 2 or self.fresh is not None:
            return np.nan, np.nan
        q = self.q if q is None else q
        if q not in self.levels:
            self.levels[q] = np.quantile(self.ref, q, axis=0)
        a = np.mean([self.value(o) for o in obs], axis=0)
        shifted = self.groups.sum(a) > self.levels[q]
        coherence = np.nan
        if self.normal and shifted.sum() >= 2:
            # The value says how much, not which way; the direction comes from the metric levels.
            sign = np.sign(np.mean([o.x.mean(0) for o in obs], axis=0) - np.mean(self.normal, axis=0))
            w = np.maximum(a, 0) + 1e-12
            coherence = pairwise_agreement((self.groups.sum(w * sign) / self.groups.sum(w))[shifted])
        return float(shifted.mean()), coherence

    def change_alignment(self, ep: Episode, now: WindowObs) -> float:
        """1 if a change STARTED shortly before or during the episode. `end` (may be NaT) is not used."""
        if now.changes.empty:
            return np.nan
        first = ep.obs[0]
        earliest = first.t_start - self.cfg["change_lookback"] * (first.t_end - first.t_start)
        return float((now.changes["start"] >= earliest).any())

    def __call__(self, ep: Episode, now: WindowObs, q: float | None = None) -> dict[str, float]:
        spread, coherence = self.spread_coherence(ep.obs, q)
        full = len(self.kswin.window) >= self.cfg["kswin_window"]
        kswin = 1.0 if self.last_kswin >= ep.onset else (0.0 if full else np.nan)
        return {"spread": spread, "coherence": coherence, "persistence": float(ep.n_alarms),
                "change_alignment": self.change_alignment(ep, now), "kswin": kswin}
