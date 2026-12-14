"""Evaluation metrics. Pure functions over saved tables; nothing here touches a running method.

Inputs: `windows` and `episodes` are the rows of ONE entity of ONE run (windows.parquet, episodes.parquet).
`labels` and `effect` are interval tables with `start` and `end` (NaT end = a point): the labelled incidents,
and the post-change intervals of src.stream.change_effect.

Undefined values are NaN, never 0: no incidents, one class only, univariate data, zero exposure.

Incidents
  in scope    starts inside the stream and overlaps at least one streamed window
  carried_in  began before the stream; never scored, but its windows are not "normal" either
  unobserved  overlaps no streamed window; never scored
  alarmed     an alarmed window overlaps it
  paged       a paged window overlaps it, or a paged window belongs to an alarm episode that had alarmed on it
              by then (a page sent after the decision delay still refers to what raised it)
  outcome     paged | suppressed (alarmed, judged drift, never paged) | unpaged (alarmed, not judged drift,
              never paged) | missed (no alarm)
Verdicts: drift | incident | undecided (C9: fewer than 2 signature features defined; the run alerts and does
not retrain, so detection metrics count it like any page) | none (no verdict yet).
Truth classes of an episode at decision: drift | incident | downtime | incident+downtime | both | neither. "downtime" (C12, IBM
data-centre downtimes, planned or unplanned) is never pooled into drift: its post-change intervals are passed
apart (`downtime`) and its windows count neither as "after change" nor as drift.
Page: one run of paged windows, merged across gaps exactly as alarm episodes are. A run is false when none of
its windows is tied to any incident. Because a run counts once however long it lasts, the share of normal
windows spent paged is always reported beside it.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata

NAN = float("nan")
MARGIN = 0.05                 # non-inferiority margin on absorbed incidents (design decision C6)
# With 0 absorbed of n, the exact 95% upper limit falls below the margin only from this n on (72 for 5 points).
MIN_INCIDENTS = math.ceil(math.log(0.025) / math.log(1 - MARGIN))
MIN_ENTITIES = 5              # fewer entities than this: estimate without an interval
MAX_UNDEFINED = 0.05          # share of bootstrap replicates that may be undefined


def ratio(a: float, b: float) -> float:
    return a / b if b > 0 else NAN


# ---------- overlap and segments ----------
def overlap_matrix(windows: pd.DataFrame, events: pd.DataFrame) -> np.ndarray:
    """(n_windows, n_events): closed-interval overlap, the rule of src.stream.overlaps."""
    if events.empty:
        return np.zeros((len(windows), 0), bool)
    end = events["end"].fillna(events["start"])
    return ((events["start"].to_numpy()[None] <= windows["t_end"].to_numpy()[:, None])
            & (end.to_numpy()[None] >= windows["t_start"].to_numpy()[:, None]))


def segments(flags: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    """(first, last) positions of runs of True; runs whose positions differ by at most `gap` are merged."""
    pos = np.flatnonzero(flags)
    if not len(pos):
        return []
    cut = np.flatnonzero(np.diff(pos) > gap)
    return list(zip(pos[np.r_[0, cut + 1]].tolist(), pos[np.r_[cut, len(pos) - 1]].tolist()))


def _episode_rows(windows: pd.DataFrame, episodes: pd.DataFrame, gap: int) -> list[slice]:
    """Row slice of each episode: onset to the window that closed it (gap, refit or end of stream)."""
    first, n = int(windows["idx"].iloc[0]), len(windows)
    onsets = episodes["onset"].to_numpy(int) - first
    refits = np.flatnonzero(windows["retrained"].to_numpy(bool))
    out = []
    for k, (a, last) in enumerate(zip(onsets, episodes["last_alarm"].to_numpy(int) - first)):
        b = min(last + gap, n - 1)
        if k + 1 < len(onsets):
            b = min(b, onsets[k + 1] - 1)
        later = refits[refits >= a]
        if len(later):
            b = min(b, int(later[0]))
        out.append(slice(a, b + 1))
    return out


def _check(windows: pd.DataFrame) -> None:
    idx = windows["idx"].to_numpy()
    if len(idx) == 0 or not (np.diff(idx) == 1).all():
        raise ValueError("windows must be the consecutive, time-ordered windows of one entity")


# ---------- incidents and pages ----------
def scope(windows: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    seen = overlap_matrix(windows, labels).any(0)
    inside = (labels["start"] >= windows["t_start"].iloc[0]).to_numpy()
    return np.where(~seen, "unobserved", np.where(inside, "in_scope", "carried_in")).astype(object)


def _paged_evidence(windows, episodes, M, gap) -> np.ndarray:
    """(n_windows, n_events): a page at this window would refer to this event."""
    E = M.copy()
    alarmed = M & windows["is_alarm"].to_numpy(bool)[:, None]
    for s in _episode_rows(windows, episodes, gap):
        E[s] |= np.logical_or.accumulate(alarmed[s], axis=0)
    return E


def incident_table(windows: pd.DataFrame, episodes: pd.DataFrame, labels: pd.DataFrame, gap: int) -> pd.DataFrame:
    """One row per in-scope incident.

    detection_minutes  incident start to the end of the first alarmed window overlapping it
    page_minutes       incident start to the end of the first window whose page refers to it
    already_alarming / already_paging   that alarm / page run had begun before the incident's first window,
                       so the incident was not newly announced and the delay says little
    adapted            the detector or threshold had changed by the incident's last window
    """
    _check(windows)
    labels = labels.reset_index(drop=True)
    M, kind = overlap_matrix(windows, labels), scope(windows, labels)
    E = _paged_evidence(windows, episodes, M, gap)
    alarm, page = windows["is_alarm"].to_numpy(bool), windows["page"].to_numpy(bool)
    t_end = windows["t_end"]
    changed = ((windows["model_version"] != windows["model_version"].iloc[0])
               | (windows["threshold"] != windows["threshold"].iloc[0])).to_numpy()
    drift_window = (windows["verdict"] == "drift").to_numpy()
    rows_of = _episode_rows(windows, episodes, gap)
    drift_episode = (episodes["verdict"] == "drift").to_numpy()

    def running(flags, at, since):  # did the run of `flags` holding window `at` start before window `since`?
        return any(a < since for a, b in segments(flags, gap) if a <= at <= b)

    out = []
    for j in np.flatnonzero(kind == "in_scope"):
        inside = np.flatnonzero(M[:, j])
        alarms, pages = np.flatnonzero(M[:, j] & alarm), np.flatnonzero(E[:, j] & page)
        judged = (M[:, j] & drift_window).any() or any(
            d and (M[s, j] & alarm[s]).any() for s, d in zip(rows_of, drift_episode))
        since = lambda i: (t_end.iloc[i] - labels["start"][j]) / pd.Timedelta(minutes=1)
        outcome = "paged" if len(pages) else "missed" if not len(alarms) else "suppressed" if judged else "unpaged"
        out.append(dict(
            label_id=str(labels["label_id"][j]), alarmed=bool(len(alarms)), paged=bool(len(pages)), outcome=outcome,
            adapted=bool(changed[inside].any()),
            already_alarming=bool(len(alarms)) and running(alarm, alarms[0], inside[0]),
            already_paging=bool(len(pages)) and running(page, pages[0], inside[0]),
            detection_minutes=since(alarms[0]) if len(alarms) else NAN,
            page_minutes=since(pages[0]) if len(pages) else NAN))
    return pd.DataFrame(out, columns=["label_id", "alarmed", "paged", "outcome", "adapted", "already_alarming",
                                      "already_paging", "detection_minutes", "page_minutes"])


def compare_incidents(method: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Same incidents under a method and under no_retrain.

    absorbed  paged by no_retrain, no alarm from the method, which had adapted by then
    lost      paged by no_retrain, not paged by the method for any reason (absorbed + suppressed + other)
    gained    paged by the method only
    newly_caught  paged by no_retrain, and not merely because it was already paging
    """
    if set(method["label_id"]) != set(reference["label_id"]):
        raise ValueError("method and reference runs do not cover the same incidents")
    m = method.merge(reference[["label_id", "paged", "already_paging"]], on="label_id", suffixes=("", "_ref"))
    m["absorbed"] = m["paged_ref"] & ~m["alarmed"] & m["adapted"]
    m["lost"] = m["paged_ref"] & ~m["paged"]
    m["gained"] = m["paged"] & ~m["paged_ref"]
    m["newly_caught"] = m["paged_ref"] & ~m["already_paging_ref"]
    return m


def page_table(windows: pd.DataFrame, episodes: pd.DataFrame, labels: pd.DataFrame, gap: int) -> pd.DataFrame:
    """One row per page: first and last window (positions), and whether it is tied to any incident."""
    _check(windows)
    hit = _paged_evidence(windows, episodes, overlap_matrix(windows, labels), gap).any(1)
    page = windows["page"].to_numpy(bool)
    rows = [(a, b, bool((hit & page)[a:b + 1].any())) for a, b in segments(page, gap)]
    return pd.DataFrame(rows, columns=["first", "last", "true"])


def event_f1(tp: float, fp: float, fn: float) -> dict[str, float]:
    """Event-wise: tp = incidents caught, fn = incidents missed, fp = pages (or alarm episodes) tied to no incident.
    Undefined without incidents."""
    if tp + fn == 0:
        return dict(precision=NAN, recall=NAN, f1=NAN)
    return dict(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), f1=2 * tp / (2 * tp + fp + fn))


def entity_counts(windows: pd.DataFrame, episodes: pd.DataFrame, labels: pd.DataFrame, effect: pd.DataFrame,
                  gap: int, downtime: pd.DataFrame | None = None) -> dict[str, float]:
    """Additive counts of one entity in one run; dataset figures are ratios of their sums.

    Exposure is counted in normal windows (overlapping no incident), each worth one stride of time. "change"
    figures use the windows inside a post-change interval; a page belongs there if its first window does.
    "downtime" figures are the same for the downtime intervals (C12), which `effect` must not contain.
    """
    M = overlap_matrix(windows, labels)
    y, post = M.any(1), overlap_matrix(windows, effect).any(1)
    down = overlap_matrix(windows, downtime).any(1) if downtime is not None else np.zeros(len(windows), bool)
    alarm, page = windows["is_alarm"].to_numpy(bool), windows["page"].to_numpy(bool)
    inc, pages = incident_table(windows, episodes, labels, gap), page_table(windows, episodes, labels, gap)
    false_first = pages.loc[~pages["true"].astype(bool), "first"].to_numpy(int)
    step = windows["t_end"].diff().median() / pd.Timedelta(days=1)
    kind = scope(windows, labels)
    adjusted = alarm | (M & (M & alarm[:, None]).any(0)).any(1)  # point adjustment
    return dict(
        incidents=len(inc), alarmed=int(inc["alarmed"].sum()), paged=int(inc["paged"].sum()),
        suppressed=int((inc["outcome"] == "suppressed").sum()), unpaged=int((inc["outcome"] == "unpaged").sum()),
        already_paging=int(inc["already_paging"].sum()),
        carried_in=int((kind == "carried_in").sum()), unobserved=int((kind == "unobserved").sum()),
        pages=len(pages), false_pages=len(false_first), false_pages_change=int(post[false_first].sum()),
        false_pages_downtime=int(down[false_first].sum()),
        false_alarm_episodes=sum(not y[a:b + 1].any() for a, b in segments(alarm, gap)),
        normal_windows=int((~y).sum()), normal_windows_change=int((~y & post).sum()),
        paged_normal=int((~y & page).sum()), paged_normal_change=int((~y & post & page).sum()),
        normal_windows_downtime=int((~y & down).sum()), paged_normal_downtime=int((~y & down & page).sum()),
        days=step * int((~y).sum()), days_change=step * int((~y & post).sum()), days_downtime=step * int((~y & down).sum()),
        pa_tp=int((adjusted & y).sum()), pa_fp=int((adjusted & ~y).sum()), pa_fn=int((~adjusted & y).sum()))


# ---------- VUS-PR ----------
def relative_score(windows: pd.DataFrame) -> np.ndarray:
    """score / threshold, so scores of successive detector versions are comparable (1 = the alarm level).
    Without adaptation this does not change VUS-PR."""
    if (windows["threshold"] <= 0).any():
        raise ValueError("relative_score needs positive thresholds")
    return (windows["score"] / windows["threshold"]).to_numpy(float)


def _soft_labels(labels: np.ndarray, buffer: int) -> np.ndarray:
    """Eq. 13, with e the last anomalous point: sqrt(1 - distance/l) within l/2 of a segment (l/2 inclusive
    before it, exclusive after it); overlapping buffers add up to at most 1."""
    out = labels.astype(float)
    for s, e in segments(labels):
        left = np.arange(max(0, math.ceil(s - buffer / 2)), s)
        right = np.arange(e + 1, min(len(labels), math.ceil(e + buffer / 2)))
        out[left] += np.sqrt(1 - (s - left) / buffer)
        out[right] += np.sqrt(1 - (right - e) / buffer)
    return np.minimum(out, 1.0)


def range_auc_pr(labels: np.ndarray, score: np.ndarray, buffer: int) -> float:
    """Range-AUC-PR (Eq. 14-16) at every distinct score, trapezoid from (recall 0, precision 1)."""
    labels, score = np.asarray(labels, bool), np.asarray(score, float)
    soft = _soft_labels(labels, buffer)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])  # last position of each distinct score
    thresholds = s[last]
    tp, n_pred = np.cumsum(soft[order])[last], last + 1
    peaks = np.array([score[a:b + 1].max() for a, b in segments(soft > 0)])
    existence = (peaks[None] >= thresholds[:, None]).mean(1)
    recall = np.minimum(tp / ((labels.sum() + soft.sum()) / 2), 1) * existence
    recall, precision = np.r_[0, recall], np.r_[1, tp / n_pred]
    return float((np.diff(recall) * (precision[1:] + precision[:-1]) / 2).sum())


def vus_pr(labels: np.ndarray, score: np.ndarray, max_buffer: int) -> float:
    """VUS-PR, Paparrizos et al., PVLDB 15(11), 2022, Eq. 18, divided by L so that it lies in [0, 1].

    max_buffer (L) is in windows. Undefined without anomalous or without normal windows.
    The authors' code differs slightly: plain mean over buffer lengths, 250 thresholds, and in its "opt"
    version steps instead of trapezoids and another P_l. Values are not comparable across versions.
    """
    labels = np.asarray(labels, bool)
    if labels.all() or not labels.any():
        return NAN
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    r = [range_auc_pr(labels, score, b) for b in range(max_buffer + 1)]
    return float(np.trapezoid(r) / max_buffer) if max_buffer else r[0]


# ---------- RQ1: drift or incident ----------
def episode_truth(episodes: pd.DataFrame, labels: pd.DataFrame, effect: pd.DataFrame,
                  downtime: pd.DataFrame) -> np.ndarray:
    """Truth of each episode over [start, judged_end]: an incident with a downtime is "incident+downtime", with other
    drift "both"; a downtime
    (with or without other drift) is "downtime", never "drift" (C12)."""
    if episodes.empty:
        return np.array([], object)
    w = pd.DataFrame({"t_start": episodes["start"].to_numpy(), "t_end": episodes["judged_end"].to_numpy()})
    inc, dr, dt = (overlap_matrix(w, x).any(1) for x in (labels, effect, downtime))
    # Names match scripts/run_experiment.py truth_class: a downtime with an incident is "incident+downtime".
    return np.select([inc & dt, inc & dr, inc, dt, dr],
                     ["incident+downtime", "both", "incident", "downtime", "drift"], "neither").astype(object)


def episode_scores(windows: pd.DataFrame, episodes: pd.DataFrame, age: int, gap: int) -> pd.DataFrame:
    """p_drift and verdict of every episode at the same age for every method: `age` windows from onset
    (inclusive), or when it closes if that is earlier. Read from windows, since episodes.parquet keeps the
    score of the method's first verdict. status: scored | undecided (C9) | no_score | refit (cut short) |
    end_of_stream."""
    _check(windows)
    w = windows.set_index("idx")
    refits, final = w.index[w["retrained"].astype(bool)], w.index[-1]
    out = []
    for e in episodes.itertuples():
        at = e.onset + age - 1
        if e.closed_by == "gap":
            at = min(at, e.last_alarm + gap)
        p, verdict = NAN, "none"
        if any(e.onset <= r < at for r in refits):
            status = "refit"
        elif at > final:
            status = "end_of_stream"
        else:
            p, verdict = float(w.at[at, "p_drift"]), w.at[at, "verdict"]
            if verdict == "none":  # a quiet window inside the episode: keep the verdict of its last alarmed window
                seen = w.loc[e.onset:at, "verdict"]
                seen = seen[seen != "none"]
                verdict = seen.iloc[-1] if len(seen) else "none"
            status = "undecided" if verdict == "undecided" else "scored" if np.isfinite(p) else "no_score"
        out.append(dict(onset=e.onset, decision_idx=at, p_drift=p, verdict=verdict, status=status))
    return pd.DataFrame(out, columns=["onset", "decision_idx", "p_drift", "verdict", "status"])


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """ROC-AUC (ties count half). Undefined with one class."""
    positive = np.asarray(positive, bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if not n1 or not n0:
        return NAN
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def accuracy(verdict: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Drift and incident episodes only. "none" and "undecided" (C9) verdicts count as wrong; the `_decided`
    figures leave the undecided out, and `undecided_share` says how many that is. Balanced = mean of the two
    recalls."""
    verdict, truth = np.asarray(verdict, object), np.asarray(truth, object)
    keep = np.isin(truth, ["drift", "incident"])
    out = {}
    for tag, m in (("", keep), ("_decided", keep & (verdict != "undecided"))):
        v, t = verdict[m], truth[m]
        recall = {c: ratio((v[t == c] == c).sum(), (t == c).sum()) for c in ("drift", "incident")}
        out |= {f"accuracy{tag}": ratio((v == t).sum(), len(t)),
                f"balanced_accuracy{tag}": float(np.mean(list(recall.values()))),
                f"drift_recall{tag}": recall["drift"], f"incident_recall{tag}": recall["incident"]}
    return out | dict(undecided_share=ratio((verdict[keep] == "undecided").sum(), keep.sum()))


# ---------- RQ3: root cause ----------
def hit_at_k(ranking: list[str], targets: set[str], k: int) -> float:
    """1 if any true target is among the first k of the ranking."""
    return float(bool(set(list(ranking)[:k]) & set(targets)))


def chance_hit(d: int, n_targets: int, k: int) -> float:
    """hit@k of a random ranking of d candidates, n_targets of them true; k/d for one target."""
    return 1 - math.comb(d - n_targets, k) / math.comb(d, k) if d >= k else 1.0


def z_rankings(Z: np.ndarray, metrics: list[str], services: dict[str, str]) -> dict[str, list[str]]:
    """Rank by |z| against training statistics. Z: (rows, metrics). A service scores as its highest metric."""
    size = np.abs(Z).mean(0)
    order = np.argsort(-size, kind="stable")
    ranked = [metrics[i] for i in order]
    named = [services.get(m) for m in ranked]
    return {"metric": ranked, "service": list(dict.fromkeys(s for s in named if isinstance(s, str)))}


# ---------- intervals ----------
def bootstrap_ci(n_units: int, stat, n_boot: int = 2000, seed: int = 0, strata: np.ndarray | None = None) -> dict:
    """Percentile 95% interval over entities. stat(idx) -> float takes the resampled unit positions, so a
    paired difference is stat = lambda i: f(i) - g(i). `strata` (e.g. the dataset) are resampled separately.

    Seeds are not units: average over them inside `stat`. The interval is undefined below MIN_ENTITIES
    units (in any stratum), or when more than 5% of the replicates are undefined.
    """
    everything = np.arange(n_units)
    out = dict(estimate=float(stat(everything)) if n_units else NAN, lo=NAN, hi=NAN, n_entities=n_units,
               undefined_replicates=0)
    strata = np.zeros(n_units, int) if strata is None else np.asarray(strata)
    groups = [everything[strata == g] for g in pd.unique(strata)]
    if not groups or min(map(len, groups)) < MIN_ENTITIES:
        return out
    rng = np.random.default_rng(seed)
    v = np.array([stat(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(n_boot)])
    out["undefined_replicates"] = int(np.isnan(v).sum())
    if out["undefined_replicates"] <= MAX_UNDEFINED * n_boot:
        out["lo"], out["hi"] = map(float, np.nanquantile(v, [0.025, 0.975]))
    return out


def absorbed_verdict(per_incident: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Is the absorbed-incident rate below the 5-point margin? no_retrain absorbs none by definition, so the
    rate is itself the difference from it.

    per_incident: one row per incident caught by no_retrain, with `entity` and `absorbed` (its share of seeds).
    Below MIN_INCIDENTS incidents: counts only. The upper limit is the larger of the entity bootstrap and the
    exact binomial one, because the bootstrap gives [0, 0] when nothing was absorbed.
    """
    n, x = len(per_incident), float(per_incident["absorbed"].sum())
    out = dict(absorbed=x, caught_by_no_retrain=n, rate=NAN, lo=NAN, hi=NAN, verdict="counts only")
    if n < MIN_INCIDENTS:
        return out
    g = per_incident.groupby("entity")["absorbed"].agg(["sum", "size"]).to_numpy(float)
    ci = bootstrap_ci(len(g), lambda i: g[i, 0].sum() / g[i, 1].sum(), n_boot, seed)
    out.update(rate=x / n, lo=ci["lo"])
    if np.isnan(ci["hi"]):
        out["verdict"] = "undefined: too few entities"
        return out
    out["hi"] = max(ci["hi"], float(beta.ppf(0.975, x + 1, n - x)) if x < n else 1.0)
    out["verdict"] = "non-inferior" if out["hi"] < MARGIN else "not shown"
    return out
