"""Retraining triggered by a drift detector: ADWIN or KSWIN on raw data, or drift in attributions."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import ceil, comb

import numpy as np
from river.drift import ADWIN

from src.interfaces import Calibration, Decision, WindowObs

from .base import Baseline


# ---------- detectors ----------
# update(v) -> (drift?, continuous score or None, windows since the estimated change)
class AdwinBank:
    """One ADWIN per metric at delta/m. Fires when enough metrics cut within the last `horizon` updates."""

    def __init__(self, m: int, cfg: dict, seed: int):
        self.m, self.cfg = m, cfg
        self.need = votes_needed(m, cfg["vote"])
        self.reset()

    def reset(self) -> None:
        self.bank = [ADWIN(delta=self.cfg["delta"] / self.m, clock=1) for _ in range(self.m)]
        self.warm: list[np.ndarray] = []
        self.lo = None
        self.t = 0
        self.cut = np.full(self.m, -np.inf)

    def update(self, v: np.ndarray):
        if self.lo is None:
            self.warm.append(v)
            if len(self.warm) < self.cfg["warmup"]:
                return False, None, 0
            W = np.stack(self.warm)
            rng = np.maximum(W.max(0) - W.min(0), 1e-2)
            self.lo, self.width = W.min(0) - rng, 3 * rng
            for w in self.warm[:-1]:
                self._feed(w)
        self._feed(v)
        recent = self.cut >= self.t - self.cfg["horizon"]
        fired = int(recent.sum()) >= self.need
        # ADWIN's surviving window still holds pre-change data when it fires: date the change at now.
        return fired, None, 1   # ADWIN has no continuous score

    def _feed(self, v: np.ndarray) -> None:
        self.t += 1
        u = np.clip((v - self.lo) / self.width, 0.0, 1.0)  # ADWIN's bound assumes values in [0, 1]
        for j, a in enumerate(self.bank):
            a.update(float(u[j]))
            if a.drift_detected:
                self.cut[j] = self.t


class KswinBank:
    """KSWIN on every metric at alpha/m. Fires when enough metrics reject in the same window."""

    def __init__(self, m: int, cfg: dict, seed: int):
        self.m, self.cfg, self.seed = m, cfg, seed
        self.need = votes_needed(m, cfg["vote"])
        # One independent stream per metric, all derived from Calibration.seed.
        self.rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(m)]
        self.reset()

    def reset(self) -> None:
        self.buf: list[np.ndarray] = []

    def update(self, v: np.ndarray):
        n, r = self.cfg["window_size"], self.cfg["stat_size"]
        self.buf = (self.buf + [v])[-n:]
        if len(self.buf) < 2 * r:    # testing starts as soon as the older part can supply r samples
            return False, None, 0
        n = len(self.buf)
        A = np.stack(self.buf)
        pick = np.stack([g.choice(n - r, size=r, replace=False) for g in self.rngs], axis=1)
        D = ks_stat(np.take_along_axis(A, pick, 0), A[-r:])
        p = ks_pvalues(r)[np.rint(D * r).astype(int)]
        reject = (p <= self.cfg["alpha"] / self.m) & (D > 0.1)
        # The need-th smallest p-value is the one that decides the vote.
        score = -np.log10(min(1.0, np.sort(p)[self.need - 1] * self.m))
        return int(reject.sum()) >= self.need, float(score), r


class ShapBank:
    """Histogram divergence of per-metric attribution shares, recent windows vs a reference."""

    def __init__(self, m: int, cfg: dict, seed: int):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.ref: list[np.ndarray] = []
        self.recent: list[np.ndarray] = []
        self.limit = None
        self.run = 0

    def update(self, a: np.ndarray):
        w, n_ref = self.cfg["w"], self.cfg["n_ref"]
        if self.limit is None:
            self.ref.append(a)
            if len(self.ref) == n_ref:
                self._fit()
            return False, None, 0
        self.recent = (self.recent + [a])[-w:]
        if len(self.recent) < w:
            return False, None, 0
        z = (self._stat(self.R, np.stack(self.recent)) - self.mu) / self.sd
        self.run = self.run + 1 if z > self.cfg["k"] else 0
        return self.run >= self.cfg["patience"], float(z), w

    def _fit(self) -> None:
        """Null distribution: every contiguous block of w reference windows against the other ones."""
        self.R, w = np.stack(self.ref), self.cfg["w"]
        self.edges = np.quantile(self.R, np.linspace(0, 1, self.cfg["bins"] + 1)[1:-1], axis=0)
        n = len(self.R)
        null = [self._stat(np.delete(self.R, range(s, s + w), axis=0), self.R[s:s + w])
                for s in range(0, n - w + 1, max(1, (n - w) // 50))]
        self.mu, self.sd = float(np.mean(null)), max(float(np.std(null)), 1e-6)
        self.limit = self.mu + self.cfg["k"] * self.sd

    def _stat(self, P: np.ndarray, Q: np.ndarray) -> float:
        return float(js_divergence(self._hist(P), self._hist(Q)).mean())

    def _hist(self, X: np.ndarray) -> np.ndarray:
        b = (X[:, None, :] > self.edges[None]).sum(1)                        # (n, m) bin index
        H = np.stack([(b == i).sum(0) for i in range(len(self.edges) + 1)])  # (bins, m)
        return H / len(X)


def votes_needed(m: int, frac: float) -> int:
    return min(m, max(1, ceil(frac * m)))


def ks_stat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Two-sample KS statistic of each column, equal sample sizes."""
    r = len(A)
    X = np.concatenate([A, B])
    order = np.argsort(X, axis=0, kind="stable")
    S = np.take_along_axis(X, order, 0)
    gap = np.abs(np.cumsum(np.where(order < r, 1.0, -1.0), axis=0)) / r
    last = np.vstack([S[1:] != S[:-1], np.ones((1, X.shape[1]), bool)])  # only after a full run of ties
    return np.where(last, gap, 0.0).max(0)


@lru_cache
def ks_pvalues(r: int) -> np.ndarray:
    """Exact two-sided P(D >= k/r) for k = 0..r with two samples of size r."""
    total = comb(2 * r, r)
    p = [1.0]
    for k in range(1, r + 1):
        s = sum((-1) ** (j + 1) * comb(2 * r, r - j * k) for j in range(1, r // k + 1))
        p.append(min(1.0, 2 * s / total))
    return np.array(p)


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence of each column (bits)."""
    h = (p + q) / 2
    part = lambda a: np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(h > 0, h, 1)), 0.0).sum(0)
    return (part(p) + part(q)) / 2


# ---------- policies ----------
class DriftTriggered(Baseline):
    """Detector fires -> ask to retrain on everything after the estimated change.

    The harness waits until that buffer is large enough. Meanwhile the detector keeps scoring but asks
    for nothing more.
    """
    common = {**Baseline.common, "tune": True, "tune_tol": 30}
    grid: dict[str, list] = {}   # exactly 12 settings per method, published or default setting first
    bank_cls: type

    def calibrate(self, cal: Calibration) -> None:
        super().calibrate(cal)
        n = len(cal.obs)
        self.cfg = {**self.cfg, **self.fit_sizes(n)}
        self.m, self.seed = len(cal.metrics), cal.seed
        self.waiting = False              # retraining requested, harness has not refitted yet
        self.tuning: list[dict] = []
        # Like ADIG's gate, tune on every calibration period of the dataset; this entity's own comes last.
        data = [(c, self.values(c)) for c in (*cal.pool, cal)]
        best = None
        for setting in self.settings():
            hits = false = 0
            for c, V in data:
                bank, h, f = self._replay(V, {**self.cfg, **setting}, c)
                hits, false = hits + h, false + f
            self.tuning.append({**setting, "hits": hits, "false": false})
            if best is None or hits - false > best[0]:   # strict: ties keep the earlier setting
                best = (hits - false, setting, bank)
        _, self.chosen, self.bank = best
        self.cfg.update(self.chosen)

    def info(self) -> dict:
        """Saved with the run by the harness."""
        return {"settings": self.cfg, "tuning": self.tuning}

    def settings(self) -> list[dict]:
        if not self.cfg["tune"]:
            return [{k: self.cfg[k] for k in self.grid}]
        out, seen = [], set()
        for combo in product(*self.grid.values()):
            s = dict(zip(self.grid, combo))
            key = tuple(votes_needed(self.m, v) if k == "vote" else v for k, v in s.items())
            if key not in seen:      # vote fractions coincide when there are few metrics
                seen.add(key)
                out.append(s)
        return out

    def _replay(self, V, cfg, cal):
        """Run the detector over the calibration period, resetting after each trigger."""
        bank = self.bank_cls(len(cal.metrics), cfg, self.seed)
        fires = []
        for i, v in enumerate(V):
            if bank.update(v)[0]:
                fires.append(i)
                bank.reset()
        drift = np.flatnonzero(np.asarray(cal.drift_mask, bool))
        runs = np.split(drift, np.flatnonzero(np.diff(drift) > 1) + 1) if len(drift) else []
        spans = [(r[0], r[-1] + cfg["tune_tol"]) for r in runs]
        hits = sum(any(a <= f <= b for f in fires) for a, b in spans)
        false = sum(not any(a <= f <= b for a, b in spans) for f in fires)
        return bank, hits, false

    def fit_sizes(self, n_cal: int) -> dict:
        return {}

    def values(self, cal: Calibration) -> list[np.ndarray]:
        return [self.value(o) for o in cal.obs]

    def value(self, obs: WindowObs) -> np.ndarray:
        raise NotImplementedError

    def on_window(self, obs: WindowObs) -> Decision:
        fired, score, since = self.bank.update(self.value(obs))
        trigger = fired and not self.waiting and self.gap_ok(obs.idx)
        self.waiting |= trigger
        d = self.alarm_decision(obs, "drift" if self.waiting else "incident")
        if trigger:
            d.verdict = "drift"
            d.retrain, d.retrain_from = True, max(0, obs.idx - since + 1)
        if score is not None:
            d.p_drift = score   # a score for ranking, not a probability
            d.signature = {"p_drift": score}
        return d

    def on_retrained(self, idx: int) -> None:
        super().on_retrained(idx)
        self.waiting = False
        self.bank.reset()   # scaling, scores and attributions before the refit come from another detector


class RawDrift(DriftTriggered):
    """Monitors, per metric, the mean of the raw rows that earlier windows have not shown yet.

    Sliding windows repeat most rows; counting them again makes stationary data look like drift.
    """
    defaults = {"vote": 0.0}
    last_end = None

    def values(self, cal: Calibration) -> list[np.ndarray]:
        self.last_end = None
        return super().values(cal)

    def value(self, obs: WindowObs) -> np.ndarray:
        x = np.nan_to_num(np.asarray(obs.x, dtype=float))
        new = len(x)
        if self.last_end is not None and obs.t_end > obs.t_start:
            step = (obs.t_end - obs.t_start) / (len(x) - 1)
            new = int(np.clip(round((obs.t_end - self.last_end) / step), 1, len(x)))
        self.last_end = obs.t_end
        return x[-new:].mean(0)


class AdwinRaw(RawDrift):
    name = "adwin_raw"
    bank_cls = AdwinBank
    defaults = {**RawDrift.defaults, "delta": 0.002, "warmup": 30, "horizon": 10}
    grid = {"vote": [0.0, 0.1, 0.25], "delta": [0.002, 1e-4, 1e-6, 1e-8]}


class KswinRaw(RawDrift):
    name = "kswin_raw"
    bank_cls = KswinBank
    defaults = {**RawDrift.defaults, "alpha": 1e-4, "window_size": 300, "stat_size": 30}
    grid = {"vote": [0.0, 0.1, 0.25], "alpha": [1e-4, 1e-6, 1e-8, 0.005]}

    def fit_sizes(self, n_cal: int) -> dict:
        # A short calibration period must still be long enough for the detector to run inside it.
        return {"stat_size": max(5, min(self.cfg["stat_size"], n_cal // 4))}


class ShapDrift(DriftTriggered):
    name = "shap_drift"
    bank_cls = ShapBank
    defaults = {"w": 30, "n_ref": 100, "bins": 10, "k": 3.0, "patience": 3}
    grid = {"w": [30, 20, 50], "k": [3.0, 4.0, 6.0, 8.0]}

    def fit_sizes(self, n_cal: int) -> dict:
        return {"n_ref": max(2, min(self.cfg["n_ref"], n_cal // 2))}

    def settings(self) -> list[dict]:
        # A block longer than half the reference leaves nothing to compare it with.
        half = max(1, self.cfg["n_ref"] // 2)
        out = []
        for s in super().settings():
            s = {**s, "w": min(s["w"], half)}
            if s not in out:
                out.append(s)
        return out

    def value(self, obs: WindowObs) -> np.ndarray:
        a = np.abs(np.nan_to_num(np.asarray(obs.attribution, dtype=float)))
        return a / a.sum() if a.sum() > 0 else a
