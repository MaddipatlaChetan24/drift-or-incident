"""Streaming harness: scaling, detector fitting and refitting, threshold calibration.

Identical for every policy, so methods differ only in when they retrain and which windows they mask.

Split by rows: train 30 % / calibrate 10 % / stream the rest; a window never crosses a split boundary.
Window t is scored, the policy decides, and only then may the detector be refitted on windows <= t; the new
detector and threshold apply from window t+1.

Threshold: conformal quantile of scores the detector was not fitted on.
  initial   calibration windows free of labelled incidents and changes (`threshold_basis` records the
            fallback when there are fewer than `min_clean` of them)
  refit     the last `holdout_frac` of the retraining buffer; windows sharing rows with it are not fitted on

Retrain requests: the buffer is every unmasked window from `retrain_from` (None: the newest `max_buffer`).
If it is too small the request waits and grows with the stream. While waiting, masks accumulate and the
earliest `retrain_from` is kept, so a policy that fires repeatedly is not starved.

Recalibrate requests: the same buffer, hold-out tail and threshold rule, without the refit. Windows sharing
rows with the current detector's fitting data are left out. A refit request absorbs a waiting recalibration.

Pool (C8): every policy also gets the labelled history of the dataset's other entities: their calibration and
stream windows, scored by their first detector (fitted on their own training split, never refitted), cut to
windows that end before this entity's stream starts. Their threshold and alarms come from their calibration
windows in the cut alone. Training windows are left out: the detector was fitted on them.

Downtimes (change_type DOWNTIME, IBM; C12) are neither drift nor clean in calibration: policies see them unlabelled.
"""
from __future__ import annotations

import json
import math
import time
import tracemalloc
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.attributions import Groups, top_k
from src.faithfulness import deletion_test
from src.interfaces import Calibration, Entity, WindowObs
from src.signature import Episode, EpisodeTracker

DOWNTIME = "downtime_planned_or_unplanned"


@dataclass
class StreamConfig:
    window: int = 32
    stride: int = 8
    train_frac: float = 0.30
    cal_frac: float = 0.10
    threshold_quantile: float = 0.99
    min_clean: int = 20
    holdout_frac: float = 0.30
    min_fit: int = 50
    min_holdout: int = 20
    max_buffer: int = 2000
    episode_gap: int = 3
    decision_delay: int = 6   # age, in windows, at which an episode's truth is read (see configs/detectors.yaml)
    change_horizon: int = 50  # windows after a change's start in which alarms are labelled drift
    frozen: bool = False      # ignore retrain and recalibrate requests, so all methods see the same episodes
    mem_every: int = 50
    save_attributions: bool = True
    faithfulness: dict | None = None


@dataclass
class StreamResult:
    windows: pd.DataFrame
    episodes: pd.DataFrame
    decisions: pd.DataFrame
    alerts: list[dict]
    faithfulness: pd.DataFrame
    runtime: dict
    info: dict


class TooShort(ValueError):
    """The entity has too few rows for the split."""


# ---------- causal preprocessing ----------
def prepare(series: pd.DataFrame, n_train: int) -> tuple[np.ndarray, list[str], list[str]]:
    """Forward-fill gaps and scale with training statistics. Metrics never observed in training are dropped."""
    df = series.astype("float64").replace([np.inf, -np.inf], np.nan)
    train = df.iloc[:n_train]
    seen = train.notna().any()
    df, train = df.loc[:, seen], train.loc[:, seen]
    mean, std = train.mean(), train.std(ddof=0)
    std = std.where(std > 1e-9 * np.maximum(1.0, mean.abs()), 1.0)
    X = ((df.ffill() - mean) / std).fillna(0.0).to_numpy(np.float32)
    return X, list(df.columns), [c for c in series.columns if not seen[c]]


def visible_changes(changes: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Change events a policy may know at time t: documented (never injected) and already started.
    `end` is hidden while it lies in the future; `source` is removed."""
    c = changes[(changes["source"] == "documented") & (changes["start"] <= t)]
    c = c.drop(columns="source").reset_index(drop=True)
    c["end"] = c["end"].mask(c["end"] > t)
    return c


def change_effect(changes: pd.DataFrame, horizon: pd.Timedelta) -> pd.DataFrame:
    """The interval in which an alarm counts as caused by the change: a permanent or instantaneous change is
    "drift" for `horizon` after its start, a shorter one until it ends. Labels only, never shown to a policy."""
    c = changes[["start", "end"]].copy()
    if c.empty:
        return c
    limit = c["start"] + horizon
    c["end"] = c["end"].where((c["end"] > c["start"]) & (c["end"] < limit), limit)
    return c


def horizon_of(entity: Entity, cfg: "StreamConfig") -> pd.Timedelta:
    step = entity.series.index.to_series().diff().median()
    return cfg.change_horizon * cfg.stride * step


def overlaps(t_start, t_end, events: pd.DataFrame) -> np.ndarray:
    """Which events overlap [t_start, t_end]; an event without an end is a point."""
    if events.empty:
        return np.zeros(len(events), bool)
    end = events["end"].fillna(events["start"])
    return ((events["start"] <= t_end) & (end >= t_start)).to_numpy()


def conformal_threshold(scores: np.ndarray, q: float) -> float:
    """Smallest score s with at least ceil((n+1)q) scores <= s (the maximum when n is small)."""
    s = np.sort(scores)
    return float(s[min(math.ceil((len(s) + 1) * q), len(s)) - 1])


def split_buffer(now: int, start: int | None, exclude: set[int], starts: np.ndarray,
                 cfg: StreamConfig) -> tuple[list[int], list[int]] | None:
    """(fit, holdout) window idxs of a retraining buffer ending at `now`, or None if it is too small."""
    first = max(0, now + 1 - cfg.max_buffer if start is None else start)
    buffer = [i for i in range(first, now + 1) if i not in exclude][-cfg.max_buffer:]
    n_hold = math.ceil(cfg.holdout_frac * len(buffer))
    if n_hold < cfg.min_holdout:
        return None
    hold = buffer[-n_hold:]
    fit = [i for i in buffer[:-n_hold] if starts[i] + cfg.window <= starts[hold[0]]]
    return (fit, hold) if len(fit) >= cfg.min_fit else None


# ---------- the stream ----------
def run_stream(entity: Entity, policy, make_detector, cfg: StreamConfig, seed: int,
               others: list[Entity] = ()) -> StreamResult:
    stream = Stream(entity, make_detector, cfg, seed)
    return stream.run(policy, [Stream(e, make_detector, cfg, seed) for e in others])


class Stream:
    """One entity with its fitted detector and calibration windows; run() streams the rest, once."""

    def __init__(self, entity: Entity, make_detector, cfg: StreamConfig, seed: int):
        self.entity, self.make_detector, self.cfg, self.seed = entity, make_detector, cfg, seed
        n, L = len(entity.series), cfg.window
        n_train, n_cal = int(n * cfg.train_frac), int(n * cfg.cal_frac)
        self.X, self.metrics, self.dropped = prepare(entity.series, n_train)
        self.times = entity.series.index
        bounds = [(0, n_train), (n_train, n_train + n_cal), (n_train + n_cal, n)]
        segments = [list(range(a, b - L + 1, cfg.stride)) for a, b in bounds]
        self.n_train, self.n_cal, self.n_test = map(len, segments)
        if self.n_train < cfg.min_fit or self.n_cal < cfg.min_clean or not self.n_test or not self.metrics:
            raise TooShort(f"{entity.name}: {n} rows give {self.n_train}/{self.n_cal}/{self.n_test} "
                           f"train/calibration/stream windows on {len(self.metrics)} metrics")
        self.starts = np.array(sum(segments, []))
        self.first = self.n_train + self.n_cal            # idx of the first stream window
        self.stream_start = self.t(self.first)[0]
        self.groups = Groups(self.metrics, entity.services)
        self.seconds = dict(fit=0.0, score=0.0, attribution=0.0, policy=0.0, refit=0.0)
        self.version = 0
        t0 = time.perf_counter()
        self._fit(list(range(self.n_train)))
        self.seconds["fit"] = time.perf_counter() - t0
        self.first_detector = self.detector
        self.hist_obs: list[WindowObs] = []    # stream windows scored by first_detector, for other entities' pools
        self._observe_calibration()

    def W(self, idxs) -> np.ndarray:
        return np.stack([self.X[s:s + self.cfg.window] for s in self.starts[list(idxs)]])

    def t(self, i: int) -> tuple[pd.Timestamp, pd.Timestamp]:
        s = self.starts[i]
        return self.times[s], self.times[s + self.cfg.window - 1]

    def _fit(self, idxs: list[int]) -> None:
        # Every refit has its own explicit seed, reproducible from the run seed.
        self.fit_seed = self.seed + 1000 * self.version
        self.fit_end_row = self.starts[idxs[-1]] + self.cfg.window
        W = self.W(idxs)
        self.detector = self.make_detector().fit(W, self.fit_seed)
        f = self.cfg.faithfulness
        if f:
            rng = np.random.default_rng(self.fit_seed)
            self.background = W[rng.choice(len(W), min(f["n_background"], len(W)), replace=False)]

    def _obs(self, i: int, threshold: float, detector=None) -> tuple[WindowObs, dict[str, float]]:
        x, detector = self.W([i]), detector or self.detector
        a = time.perf_counter()
        score = float(detector.score(x)[0])
        b = time.perf_counter()
        att = detector.attribute(x)[0]
        c = time.perf_counter()
        t0, t1 = self.t(i)
        obs = WindowObs(i, t0, t1, x[0], score, threshold, score > threshold, att,
                        visible_changes(self.entity.changes, t1))
        return obs, {"score": b - a, "attribution": c - b}

    def _observe_calibration(self) -> None:
        self.cal_obs = [self._obs(i, np.inf)[0] for i in range(self.n_train, self.first)]
        # Labels of every window from calibration on; only the calibration part, and other entities' cut
        # history, ever reach a policy.
        idxs = range(self.n_train, len(self.starts))
        hit = lambda ev: np.array([overlaps(*self.t(i), ev).any() for i in idxs], dtype=bool)
        ch, h = self.entity.changes, horizon_of(self.entity, self.cfg)
        down = (ch["change_type"] == DOWNTIME).to_numpy(bool)
        self.incident = hit(self.entity.labels)
        self.drift = hit(change_effect(ch[~down], h))  # injected too
        self.downtime = hit(change_effect(ch[down], h))

    def calibration(self, before: pd.Timestamp | None = None) -> tuple[Calibration, str] | None:
        """Calibration windows (ending before `before`) with threshold and alarms set from those windows alone,
        and the threshold basis; None if too few. The only use of labels, calibration period only."""
        keep = np.array([before is None or o.t_end < before for o in self.cal_obs])
        if keep.sum() < self.cfg.min_clean:
            return None
        obs = [o for o, k in zip(self.cal_obs, keep) if k]
        n = len(obs)
        incident, drift, down = self.incident[:n], self.drift[:n], self.downtime[:n]
        scores = np.array([o.score for o in obs])
        for basis, ok in (("clean", ~incident & ~drift & ~down), ("non_incident", ~incident), ("all", incident | True)):
            if ok.sum() >= self.cfg.min_clean:
                break
        th = conformal_threshold(scores[ok], self.cfg.threshold_quantile)
        if before is not None and keep.all():
            obs += self._history(before)
            n = len(obs)
        obs = [replace(o, threshold=th, is_alarm=o.score > th) for o in obs]
        return Calibration(obs, self.incident[:n], self.drift[:n], self.metrics, self.entity.services, self.seed), basis

    def _history(self, before: pd.Timestamp) -> list[WindowObs]:
        """Stream windows ending before `before`, scored by the first detector; computed once."""
        ends = self.times[self.starts[self.first:] + self.cfg.window - 1]
        n = int((ends < before).sum())   # ends increase, so these are the first n
        while len(self.hist_obs) < n:
            self.hist_obs.append(self._obs(self.first + len(self.hist_obs), np.inf, self.first_detector)[0])
        return self.hist_obs[:n]

    def _calibrate(self, others: list["Stream"]) -> None:
        cal, self.threshold_basis = self.calibration()
        self.threshold = cal.obs[0].threshold
        cut = [s.calibration(before=self.stream_start) for s in others if s is not self]
        cal.pool = [c[0] for c in cut if c is not None]
        self.pool_size = len(cal.pool)
        self.policy.calibrate(cal)

    def _serve(self, now: int) -> dict | None:
        """Carry out the pending request if its buffer is large enough."""
        return self._refit(now) if self.pending["refit"] else self._recalibrate(now)

    def _recalibrate(self, now: int) -> dict | None:
        cfg = replace(self.cfg, min_fit=0)
        split = split_buffer(now, self.pending["start"], self.pending["exclude"], self.starts, cfg)
        hold = [] if split is None else [i for i in split[1] if self.starts[i] >= self.fit_end_row]
        if len(hold) < cfg.min_holdout:
            return None
        old = self.threshold
        self.threshold = conformal_threshold(self.detector.score(self.W(hold)), cfg.threshold_quantile)
        row = dict(event="recalibrate", retrain_from=self.pending["start"], buffer_start=hold[0],
                   buffer_start_time=self.t(hold[0])[0], buffer_end=hold[-1], buffer_end_time=self.t(hold[-1])[1],
                   holdout_start=hold[0], n_fit=0, n_holdout=len(hold),
                   masked=sorted(i for i in self.pending["exclude"] if hold[0] <= i <= now), old_threshold=old,
                   new_threshold=self.threshold, model_version=self.version,
                   requested_idx=self.pending["requested"])
        self.pending = None
        return row

    def _refit(self, now: int) -> dict | None:
        """Refit if the pending request has enough data. Same code and same threshold rule for every policy."""
        split = split_buffer(now, self.pending["start"], self.pending["exclude"], self.starts, self.cfg)
        if split is None:
            return None
        fit, hold = split
        t0 = time.perf_counter()
        self.version += 1
        self._fit(fit)
        old, self.threshold = self.threshold, conformal_threshold(self.detector.score(self.W(hold)),
                                                                  self.cfg.threshold_quantile)
        seconds = time.perf_counter() - t0
        self.seconds["refit"] += seconds
        masked = sorted(i for i in self.pending["exclude"] if fit[0] <= i <= now)
        row = dict(event="refit", retrain_from=self.pending["start"], buffer_start=fit[0],
                   buffer_start_time=self.t(fit[0])[0], buffer_end=hold[-1], buffer_end_time=self.t(hold[-1])[1],
                   holdout_start=hold[0], n_fit=len(fit), n_holdout=len(hold), masked=masked,
                   old_threshold=old, new_threshold=self.threshold, fit_seed=self.fit_seed,
                   model_version=self.version, requested_idx=self.pending["requested"], seconds=seconds)
        self.pending = None
        self.policy.on_retrained(now)
        return row

    def run(self, policy, others: list["Stream"] = ()) -> StreamResult:
        cfg, self.policy = self.cfg, policy
        self._calibrate(others)
        initial_threshold = self.threshold

        tracker = EpisodeTracker(cfg.episode_gap)
        rng = np.random.default_rng(self.seed)
        self.pending = None
        windows, decisions, episodes, faith = [], [], [], []
        last_verdict = "none"
        first = self.first
        for i in range(first, first + self.n_test):
            traced = cfg.mem_every and (i - first) % cfg.mem_every == 0
            if traced:
                tracemalloc.start()
            obs, secs = self._obs(i, self.threshold)
            detector, version = self.detector, self.version
            t0 = time.perf_counter()
            d = self.policy.on_window(obs)
            secs["policy"] = time.perf_counter() - t0
            peak = np.nan
            if traced:  # tracing slows the code, so these windows carry memory but no timing
                peak = tracemalloc.get_traced_memory()[1] / 2**20
                tracemalloc.stop()
                secs = dict.fromkeys(secs, np.nan)
            else:
                for k, v in secs.items():
                    self.seconds[k] += v

            # --- log the decision, then refit if due
            if d.retrain or d.recalibrate or (d.verdict != "none" and d.verdict != last_verdict):
                decisions.append(dict(idx=i, time=obs.t_end, event="decision", verdict=d.verdict,
                                      retrain=d.retrain, recalibrate=d.recalibrate, retrain_from=d.retrain_from,
                                      masked=sorted(d.exclude), signature=json.dumps(d.signature),
                                      p_drift=d.p_drift, old_threshold=obs.threshold, model_version=version))
            last_verdict = d.verdict
            if (d.retrain or d.recalibrate) and not cfg.frozen:
                if d.retrain_from is not None and d.retrain_from > i:
                    raise ValueError(f"{policy.name} asked to retrain on future windows")
                if self.pending is None:
                    self.pending = dict(start=d.retrain_from, exclude=set(), requested=i, refit=False)
                elif None in (d.retrain_from, self.pending["start"]):
                    self.pending["start"] = None
                else:
                    self.pending["start"] = min(d.retrain_from, self.pending["start"])
                self.pending["refit"] |= d.retrain

            ep = tracker.update(obs)
            if ep is not None and (not episodes or episodes[-1]["onset"] != ep.onset):
                episodes.append(self._new_episode(ep, obs, version, len(episodes)))
                if cfg.faithfulness:
                    f = cfg.faithfulness
                    tests = deletion_test(detector, obs.x, obs.attribution, self.background, f["k"],
                                          f["n_random"], rng, f.get("replacement", "background"))
                    faith += [dict(idx=i, time=obs.t_end, episode_id=len(episodes) - 1, model_version=version, **t)
                              for t in tests]
            page = obs.is_alarm if d.page is None else bool(d.page)
            if ep is not None:
                self._update_episode(episodes[-1], ep, obs, d, page)

            refitted = False
            if self.pending is not None:
                self.pending["exclude"] |= set(d.exclude)
                row = self._serve(i)
                if row is not None:
                    decisions.append(dict(idx=i, time=obs.t_end, verdict=d.verdict, **row))
                    refitted = row["event"] == "refit"
                if refitted:
                    if tracker.current is not None:
                        episodes[-1]["closed_by"] = "refit"
                    tracker.reset()

            windows.append(dict(idx=i, t_start=obs.t_start, t_end=obs.t_end, score=obs.score,
                                threshold=obs.threshold, is_alarm=obs.is_alarm, page=page, verdict=d.verdict,
                                p_drift=np.nan if d.p_drift is None else d.p_drift, retrain_requested=d.retrain, retrained=refitted, model_version=version,
                                **{f"seconds_{k}": v for k, v in secs.items()}, peak_mb=peak))
            if cfg.save_attributions:
                windows[-1]["attribution"] = obs.attribution.astype(np.float32)

        timed = sum(not np.isnan(w["seconds_score"]) for w in windows)
        windows = pd.DataFrame(windows)
        runtime = dict(n_windows=len(windows), n_timed=timed, n_refits=self.version,
                       **{f"seconds_{k}": v for k, v in self.seconds.items()},
                       seconds_per_window=sum(self.seconds[k] for k in ("score", "attribution", "policy"))
                       / max(timed, 1),
                       peak_mb_window=float(windows["peak_mb"].max()))
        info = dict(metrics=self.metrics, dropped_metrics=self.dropped, train_windows=self.n_train,
                    calibration_windows=self.n_cal, stream_windows=self.n_test,
                    stream_start=str(self.stream_start), pool_size=self.pool_size, initial_threshold=initial_threshold,
                    threshold_basis=self.threshold_basis, retrain_pending_at_end=self.pending is not None,
                    policy=policy.info() if hasattr(policy, "info") else {})
        return StreamResult(windows, self._episode_frame(episodes), self._decision_frame(decisions),
                            self._alerts(episodes), pd.DataFrame(faith), runtime, info)

    # ---------- episodes and alerts ----------
    def _new_episode(self, ep: Episode, obs: WindowObs, version: int, n: int) -> dict:
        top = top_k(obs.attribution, self.metrics)
        pos = {m: j for j, m in enumerate(self.metrics)}
        return dict(episode_id=n, onset=ep.onset, start=obs.t_start, onset_time=obs.t_end, end=obs.t_end,
                    last_alarm=ep.onset, n_alarms=0, decision_idx=None, decision_time=pd.NaT, page_time=pd.NaT, verdict="none",
                    p_drift=np.nan, signature="{}", top_metrics=top,
                    top_values=[float(obs.attribution[pos[m]]) for m in top], top_source="onset_window",
                    top_services=self.groups.top_services(obs.attribution),
                    judged_end=self.t(min(ep.onset + self.cfg.decision_delay, len(self.starts)) - 1)[1],
                    score=obs.score, threshold=obs.threshold, model_version=version, closed_by="end_of_stream")

    def _update_episode(self, row: dict, ep: Episode, obs: WindowObs, d, page: bool) -> None:
        if page and pd.isna(row["page_time"]):
            row["page_time"] = obs.t_end
        row["last_alarm"], row["n_alarms"] = ep.last_alarm, ep.n_alarms
        row["end"] = self.t(ep.last_alarm)[1]
        if ep.closed:
            row["closed_by"] = "gap"
        if row["verdict"] == "none" and d.verdict != "none":
            row.update(verdict=d.verdict, decision_idx=obs.idx, decision_time=obs.t_end,
                       signature=json.dumps(d.signature), p_drift=np.nan if d.p_drift is None else d.p_drift)
            if d.top_services:
                row["top_services"] = list(d.top_services)
            if d.top_metrics:
                mean = np.mean([o.attribution for o in ep.obs], axis=0)
                pos = {m: j for j, m in enumerate(self.metrics)}
                row.update(top_metrics=list(d.top_metrics), top_source="policy",
                           top_values=[float(mean[pos[m]]) for m in d.top_metrics])

    def _alerts(self, episodes: list[dict]) -> list[dict]:
        """One alert per paged episode, at its first page."""
        out = []
        for e in episodes:
            if pd.isna(e["page_time"]):
                continue
            out.append(dict(episode_id=e["episode_id"], time=str(e["page_time"]),
                            onset_time=str(e["onset_time"]), verdict=e["verdict"], score=e["score"],
                            threshold=e["threshold"], top_metrics=e["top_metrics"], top_values=e["top_values"],
                            top_services=e["top_services"]))
        return out

    @staticmethod
    def _episode_frame(rows: list[dict]) -> pd.DataFrame:
        cols = ["episode_id", "onset", "start", "onset_time", "end", "last_alarm", "n_alarms", "decision_idx",
                "decision_time", "page_time", "verdict", "p_drift", "signature", "top_metrics", "top_values", "top_source",
                "top_services", "judged_end",
                "score", "threshold", "model_version", "closed_by"]
        df = pd.DataFrame(rows, columns=cols)
        df["decision_idx"] = df["decision_idx"].astype("Int64")
        for c in ("start", "onset_time", "end", "decision_time", "page_time", "judged_end"):
            df[c] = pd.to_datetime(df[c])
        df["judged_end"] = df[["judged_end", "end"]].min(axis=1)  # truth at the decision age, or at closure if earlier
        return df

    @staticmethod
    def _decision_frame(rows: list[dict]) -> pd.DataFrame:
        cols = ["idx", "time", "event", "verdict", "retrain", "recalibrate", "retrain_from", "masked", "signature", "p_drift",
                "requested_idx", "buffer_start", "buffer_start_time", "buffer_end", "buffer_end_time",
                "holdout_start", "n_fit", "n_holdout", "old_threshold", "new_threshold", "fit_seed",
                "model_version", "seconds"]
        df = pd.DataFrame(rows, columns=cols)
        for c in ("idx", "retrain_from", "requested_idx", "buffer_start", "buffer_end", "holdout_start",
                  "n_fit", "n_holdout", "fit_seed", "model_version"):
            df[c] = df[c].astype("Int64")
        for c in ("retrain", "recalibrate"):
            df[c] = df[c].astype("boolean")
        for c in ("time", "buffer_start_time", "buffer_end_time"):
            df[c] = pd.to_datetime(df[c])
        return df
