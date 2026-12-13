"""Every table and figure of RQ1-RQ4, from the finished runs of analysis/grid.yaml.

    .venv/bin/python -m analysis.make_all                      # final: refuses while the grid is incomplete
    .venv/bin/python -m analysis.make_all --draft analysis/pilot --label "PILOT ..."   # anything, clearly marked
    .venv/bin/python -m analysis.make_all --partial            # shards whose required runs are all current,
                                                               # into analysis/draft/, marked "DRAFT: shards X complete"

Reads results/ and data/processed/ only. Units of every 95% interval are entities (C4); seeds are averaged
inside the statistic. No Wilcoxon. A dataset with `bootstrap_unit: dataset` in configs/datasets.yaml (IBM: the
data centres share one incident log) is one unit: point estimates and counts only, never an interval. A run that is missing, failed or made with other code/data than the current
ones is listed in coverage.csv; results of stale runs are used only in a draft.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_experiment as rx  # noqa: E402
from scripts.run_all import GRID, expand, failure_file, is_complete, load_grid  # noqa: E402
from src import metrics as M  # noqa: E402
from src.loaders import list_entities, load_entity  # noqa: E402
from src.stream import change_effect, horizon_of  # noqa: E402

KEY = ["dataset", "detector", "drift", "variant", "method"]
WINDOW_COLS = ["idx", "entity", "t_start", "t_end", "score", "threshold", "is_alarm", "page", "verdict", "p_drift",
               "retrained", "model_version"]
DATASETS = rx.yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
ONE_UNIT = {d for d, c in DATASETS.items() if c.get("bootstrap_unit") == "dataset"}
POOLED = "lead datasets pooled"
# C8: manifest.json entities[<entity>] + this path is true when the gate's training pool had fewer than
# min_per_class examples of a class (no adaptation; RQ1 as counts only). Missing key = false.
POOL_FLAG = ("policy", "gate_pool_too_small")
NOTES = {
    "undecided": "Undecided episodes (C9: gate had < 2 defined signature features; alerted, no retrain) are kept: "
                 "accuracy counts them as wrong, *_decided columns and the AUC leave them out (they have no "
                 "score), undecided_* columns count them.",
    "downtime": "IBM downtimes (planned or unplanned) are their own truth class (C12): never drift, not in AUC "
                "or accuracy, not in the after-change figures; reported in their own columns.",
    "pool": "The gate pool is judged per run, so per entity x seed: units whose pool had < 5 examples of a class "
            "(C8) are left out of every AUC and reported as counts (report = counts only). An entity can be scored "
            "in some seeds and counts-only in others: n_entities = entities scored in >= 1 seed; *_entity_seeds "
            "count entity x seed units; counts_only_all_seeds_entities = entities never scored.",
    "unit": "No interval where a dataset is one bootstrap unit (IBM: platform-wide incident labels, "
            "configs/datasets.yaml bootstrap_unit: dataset); point estimates and counts only.",
}
COUNT_METRICS = {  # name: f(sums over entities) -> value; event-wise unless named otherwise
    "event_f1_page": lambda s: M.event_f1(s.paged, s.false_pages, s.incidents - s.paged)["f1"],
    "event_f1_alarm": lambda s: M.event_f1(s.alarmed, s.false_alarm_episodes, s.incidents - s.alarmed)["f1"],
    "page_recall": lambda s: M.ratio(s.paged, s.incidents),
    "false_pages_per_day": lambda s: M.ratio(s.false_pages, s.days),
    "false_pages_per_day_change": lambda s: M.ratio(s.false_pages_change, s.days_change),
    "paged_normal_share_change": lambda s: M.ratio(s.paged_normal_change, s.normal_windows_change),
    "paged_normal_share": lambda s: M.ratio(s.paged_normal, s.normal_windows),
    "paged_before_end_share": lambda s: M.ratio(s.paged_before_end, s.incidents),  # page sent while it still ran
    "false_pages_per_day_downtime": lambda s: M.ratio(s.false_pages_downtime, s.days_downtime),  # C12, apart
    "pa_f1_secondary": lambda s: M.event_f1(s.pa_tp, s.pa_fp, s.pa_fn)["f1"],  # point-adjusted, window level
}
FLOOD_SHARE = 0.5  # C10: an entity floods when more than this share of its stream windows alarm
RCA = ROOT / "results/rcaeval"
RCA_NOTES = ("RCAEval RE1 (OB, SS, TT): 95% bootstrap over the (system, root-cause service, fault) cells (75 cells of "
             "5 repeated cases each; S8: repeats of one cell are not independent), each resampled cell bringing all "
             "its cases; seeds averaged inside a case; "
             "z-score alone is deterministic (one seed). A case without an alarm is a miss for the attribution and for "
             "z on the same window. z_hit*: z-score ranking of the same alarm window (fair baseline); diff_* = "
             "attribution minus z_hit, paired over cases. Metrics with values in < 10% of pre-fault rows are dropped "
             "(C16; this removes the root-cause service's own error metric in some cases, data/processed/README.md). "
             "Thresholds are not tuned: early_* columns report alarms on the first window touching the fault (fault "
             "rows counted from the fault-start row on <= stride, i.e. <= 3 s after the fault start) as detector "
             "behaviour (C16); shares over alarmed case-seed pairs. chance_hit*: random ranking of the monitored services. true_not_monitored: cases "
             "whose root-cause service has no metric left (never hit).")
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]


# ---------- what exists ----------
def coverage(grid: dict) -> pd.DataFrame:
    """One row per run of every study: current | stale (other code or data) | failed | missing | cannot run."""
    rows = []
    for name, study in grid["studies"].items():
        configs, problems = expand(grid, studies=[name])
        for c in configs:
            r = rx.resolve(c)
            path = rx.run_dir(r)
            if (path / "COMPLETE").exists():
                try:
                    status = "current" if is_complete(c, list_entities) else "stale"
                except FileNotFoundError:
                    status = "stale"
            else:
                status = "failed" if (path / "FAILED.txt").exists() or failure_file(c).exists() else "missing"
            rows.append(dict(study=name, required=name in grid["required"], **{k: r[k] for k in KEY},
                             seed=r["seed"], status=status,
                             path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)))
        rows += [dict(study=name, required=name in grid["required"], status="cannot run", path=p) for p in problems]
    return pd.DataFrame(rows)


# ---------- one run ----------
@lru_cache(maxsize=None)
def _truth(dataset: str, entity: str, drift_args: str, seed: int, stride: int, horizon: int):
    """Labels, post-change intervals of drift and of downtimes (C12), rebuilt from data/processed (the injection
    is seeded)."""
    e = load_entity(dataset, entity, drift=json.loads(drift_args), seed=seed)
    h = horizon_of(e, SimpleNamespace(stride=stride, change_horizon=horizon))
    down = e.changes["change_type"].astype(str).str.startswith("downtime")
    return e.labels, change_effect(e.changes[~down], h), change_effect(e.changes[down], h), e.rootcause, e.changes


def evaluate_run(path: Path) -> dict[str, pd.DataFrame]:
    """Per-entity rows of one run: counts, episodes, incidents, faithfulness, runtime, root cause."""
    cfg = rx.yaml.safe_load((path / "config.yaml").read_text())
    key = {k: cfg[k] for k in KEY} | {"seed": cfg["seed"]}
    st = cfg["stream"]
    gap, age, max_buffer = st["episode_gap"], st["decision_delay"], st["window"] // st["stride"]
    windows = pd.read_parquet(path / "windows.parquet", columns=WINDOW_COLS)
    episodes = pd.read_parquet(path / "episodes.parquet")
    manifest = json.loads((path / "manifest.json").read_text())
    out = {k: [] for k in ("counts", "episodes", "incidents", "rootcause", "checks", "alarms")}
    for name, w in windows.groupby("entity", sort=False):
        w = w.sort_values("idx").reset_index(drop=True)
        ep = episodes[episodes["entity"] == name].sort_values("onset").reset_index(drop=True)
        labels, effect, down, root, changes = _truth(cfg["dataset"], name, json.dumps(cfg["drift_args"]), cfg["seed"],
                                            st["stride"], st["change_horizon"])
        inc = M.incident_table(w, ep, labels, gap)
        c = M.entity_counts(w, ep, labels, effect, gap, down)
        dur = labels.set_index(labels["label_id"].astype(str))
        dur = ((dur["end"].fillna(dur["start"]) - dur["start"]) / pd.Timedelta(minutes=1))
        dur = dur[~dur.index.duplicated()]
        c["paged_before_end"] = int((inc["page_minutes"] <= inc["label_id"].map(dur).to_numpy(float)).sum())
        y = M.overlap_matrix(w, labels).any(1)
        fresh = inc.loc[~inc["already_alarming"], "detection_minutes"].dropna()
        c.update(vus_pr=M.vus_pr(y, M.relative_score(w), max_buffer), refits=int(w["retrained"].sum()),
                 delay_minutes=list(fresh), page_delay_minutes=list(inc["page_minutes"].dropna()),
                 # M1: same rule as detection delay; a page already running when the incident began says nothing
                 page_delay_fresh_minutes=list(inc.loc[~inc["already_paging"], "page_minutes"].dropna()))
        out["counts"].append({**key, "entity": name, **c})
        truth = M.episode_truth(ep, labels, effect, down)
        sc = M.episode_scores(w, ep, age, gap).assign(truth=truth, truth_full=ep["truth"].to_numpy(object))
        sc = pd.concat([sc, signature_columns(ep, changes)], axis=1)
        if sc.empty:  # keeps an entity without episodes among the bootstrap units
            sc = pd.DataFrame([dict(status="no_episode", truth="none", truth_full="none", verdict="none",
                                    p_drift=M.NAN)])
        out["episodes"].append(sc.assign(**key, entity=name, counts_only=pool_too_small(manifest, name)))
        out["incidents"].append(inc.assign(**key, entity=name))
        # the post-change intervals must reproduce the run's own episode truth
        hit = lambda ev: np.array([bool(M.overlap_matrix(pd.DataFrame({"t_start": [a], "t_end": [b]}), ev).any())
                                   for a, b in zip(ep["start"], ep["end"])], bool)
        run_truth = ep["truth_at_decision"].to_numpy(object)
        same = (truth == run_truth) | ((truth == "downtime") & (run_truth == "drift"))  # run may predate C12
        # C12: the run's truth_drift leaves downtimes out; they are checked against truth_downtime
        run_down = ep["truth_downtime"].to_numpy(bool) if "truth_downtime" in ep else np.zeros(len(ep), bool)
        out["checks"].append(dict(**key, entity=name,
                                  truth_drift_mismatch=int((hit(effect) != ep["truth_drift"].to_numpy(bool)).sum()),
                                  truth_downtime_mismatch=int((hit(down) != run_down).sum()),
                                  truth_at_decision_mismatch=int((~same).sum()),
                                  undecided_unpaged=int(((ep["verdict"] == "undecided") & ep["page_time"].isna()).sum())))
        out["rootcause"] += rootcause_rows(ep, root, key, name)
        out["alarms"].append(dict(**key, entity=name, windows=len(w), alarms=int(w["is_alarm"].sum())))
    faith = pd.read_parquet(path / "faithfulness.parquet")
    runtime = pd.read_parquet(path / "runtime.parquet")
    tables = {k: (pd.concat(v, ignore_index=True) if v and isinstance(v[0], pd.DataFrame) else pd.DataFrame(v))
              for k, v in out.items()}
    tables["faithfulness"] = faith.assign(**key)
    tables["runtime"] = runtime.assign(**key, device=manifest["device"])
    return tables


SIG = ["spread", "coherence", "persistence", "kswin"]
INJ = ["inj_share", "inj_breadth", "inj_sign", "n_injected"]


def signature_columns(ep: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Signature features of each episode (at the method's verdict) and, for construct validity (M2), the injected
    change it overlaps: share of metrics moved, breadth and sign as drawn, when exactly one injected change."""
    sig = [json.loads(s) if isinstance(s, str) else {} for s in ep.get("signature", [None] * len(ep))]
    inj = changes.set_index("change_id") if "share" in changes else pd.DataFrame()
    rows = []
    for s, ids in zip(sig, ep.get("change_ids", [[]] * len(ep))):
        ids = [i for i in (list(ids) if ids is not None else []) if i in inj.index]
        one = inj.loc[ids[0]] if len(ids) == 1 else None
        rows.append({**{k: float(s.get(k, M.NAN)) for k in SIG}, "n_injected": len(ids),
                     "inj_share": float(one["share"]) if one is not None else M.NAN,
                     "inj_breadth": str(one["breadth"]) if one is not None else None,
                     "inj_sign": str(one["sign"]) if one is not None else None})
    return pd.DataFrame(rows, columns=SIG + INJ, index=range(len(ep)))


def pool_too_small(manifest: dict, entity: str) -> bool:
    v = manifest.get("entities", {}).get(entity, {})
    for k in POOL_FLAG:
        v = v.get(k, {}) if isinstance(v, dict) else {}
    return v is True


def rootcause_rows(ep: pd.DataFrame, root: pd.DataFrame, key: dict, entity: str) -> list[dict]:
    """hit@1/@3 of the top attributions of the first episode on each labelled incident with a root cause."""
    rows = []
    for (label, level), g in root.groupby(["label_id", "level"]):
        on = ep[[label in list(ids) for ids in ep["label_ids"]]]
        col = {"metric": "top_metrics", "service": "top_services"}.get(level)
        if col is None:
            continue
        ranking = list(on[col].iloc[0]) if len(on) and on[col].iloc[0] is not None else []
        targets = set(g["target"])
        rows.append(dict(**key, entity=entity, label_id=label, level=level, alarmed=bool(len(on)),
                         **{f"hit{k}": M.hit_at_k(ranking, targets, k) if ranking else 0.0 for k in (1, 3)}))
    return rows


def _evaluate_many(paths: list[str]) -> list[dict[str, pd.DataFrame]]:
    return [evaluate_run(ROOT / p) for p in paths]


def load_all(cov: pd.DataFrame, use: set[str], jobs: int = 1) -> dict[str, pd.DataFrame]:
    """Runs of one dataset, drift and seed go to the same worker, so its cache of rebuilt truth is reused."""
    from joblib import Parallel, delayed
    paths = sorted(set(cov.loc[cov["status"].isin(use), "path"]))
    by: dict[tuple, list] = {}
    for p in paths:
        q = Path(p).parts  # .../{dataset}/{method}/{detector}/{drift}-{variant}/seed{n}
        by.setdefault((q[-5], q[-2].split("-")[0], q[-1]), []).append(p)
    from analysis.make_all import _evaluate_many as run  # by module name: workers cannot unpickle __main__
    done = Parallel(n_jobs=jobs)(delayed(run)(g) for g in by.values())
    parts: dict[str, list] = {}
    for tables in (t for group in done for t in group):
        for k, t in tables.items():
            parts.setdefault(k, []).append(t)
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


# ---------- statistics over entities ----------
def per_entity(g: pd.DataFrame, value) -> tuple[list[str], list[int], list[list]]:
    """value(rows of one entity and seed) for every (seed, entity); missing pairs are None."""
    ents, seeds = sorted(g["entity"].unique()), sorted(g["seed"].unique())
    by = {k: v for k, v in g.groupby(["seed", "entity"])}
    return ents, seeds, [[value(by[(s, e)]) if (s, e) in by else None for e in ents] for s in seeds]


def seed_mean(values: list[list], stat) -> callable:
    """stat(list of per-entity values of one seed) averaged over seeds, as a function of resampled entities."""
    return lambda idx: float(np.nanmean([stat([v[i] for i in idx if v[i] is not None]) for v in values]))


def interval(n: int, fn, n_boot: int, strata=None) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN replicates are counted by bootstrap_ci
        return M.bootstrap_ci(n, fn, n_boot, 0, strata)


def ci_cols(name: str, r: dict) -> dict:
    return {name: r["estimate"], f"{name}_lo": r["lo"], f"{name}_hi": r["hi"]}


def sum_stat(metric):
    """metric of the summed count vectors (see count_vector) of the given entities."""
    return lambda vals: metric(SimpleNamespace(**dict(zip(COUNTS, np.sum(vals, 0))))) if vals else M.NAN


def count_vector(rows: pd.DataFrame) -> np.ndarray:
    return rows[COUNTS].sum().to_numpy(float)


COUNTS = ["incidents", "alarmed", "paged", "false_pages", "false_pages_change", "false_alarm_episodes", "days",
          "days_change", "paged_normal_change", "normal_windows_change", "pa_tp", "pa_fp", "pa_fn",
          "false_pages_downtime", "days_downtime", "paged_normal", "normal_windows", "paged_before_end"]


def pooled_quantile(q: float):
    return lambda vals: float(np.quantile(np.concatenate(vals), q)) if vals and sum(map(len, vals)) else M.NAN


pooled_median = pooled_quantile(0.5)


JOBS = 1  # processes for the bootstrap of the large tables; main() sets it from --jobs


def pmap(fn, groups, *args) -> list:
    """[fn(key, g, *args) for key, g in groups], over JOBS processes; fn is looked up by module name so that
    workers can unpickle it when this file runs as __main__."""
    from joblib import Parallel, delayed
    import analysis.make_all as me
    f = getattr(me, fn.__name__)
    return Parallel(n_jobs=JOBS)(delayed(f)(k, g, *args) for k, g in groups)


def detection_table(counts: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    return pd.DataFrame(pmap(_detection_row, counts.groupby(KEY), n_boot))


def _detection_row(key, g: pd.DataFrame, n_boot: int) -> dict:
    ents, seeds, sums = per_entity(g, count_vector)
    row = dict(zip(KEY, key), n_entities=len(ents), n_seeds=len(seeds),
               incidents=g["incidents"].sum() / len(seeds), days_change=g["days_change"].sum() / len(seeds),
               days_downtime=g["days_downtime"].sum() / len(seeds))
    for name, f in COUNT_METRICS.items():
        row |= ci_cols(name, interval(len(ents), seed_mean(sums, sum_stat(f)), n_boot))
    _, _, vus = per_entity(g, lambda r: float(r["vus_pr"].iloc[0]))
    row |= ci_cols("vus_pr", interval(len(ents), seed_mean(vus, lambda v: np.nanmean(v) if v else M.NAN), n_boot))
    for col in ("delay_minutes", "page_delay_minutes"):
        _, _, d = per_entity(g, lambda r, c=col: np.asarray(r[c].iloc[0], float))
        row |= ci_cols(f"median_{col}", interval(len(ents), seed_mean(d, pooled_median), n_boot))
    if "page_delay_fresh_minutes" in g:  # M1 primary page delay: fresh incidents only, p50 and p90
        _, _, d = per_entity(g, lambda r: np.asarray(r["page_delay_fresh_minutes"].iloc[0], float))
        row["fresh_paged_incidents"] = sum(len(x) for v in d for x in v if x is not None) / len(seeds)
        for q in (50, 90):
            row |= ci_cols(f"p{q}_page_delay_fresh_minutes",
                           interval(len(ents), seed_mean(d, pooled_quantile(q / 100)), n_boot))
    if "refits" in g:
        row["refits_per_trace"] = g["refits"].mean()  # mean over entity x seed
    return row


# ---------- RQ1 ----------
def _episode_arrays(r: pd.DataFrame):
    r = r[r["truth"].isin(["drift", "incident"])]  # "downtime" (C12) never pooled into drift
    s = r[r["status"] == "scored"]
    return (s["p_drift"].to_numpy(float), (s["truth"] == "drift").to_numpy(), r["verdict"].to_numpy(object),
            r["truth"].to_numpy(object))


def _auc(vals):
    return M.auc(np.concatenate([v[0] for v in vals]), np.concatenate([v[1] for v in vals])) if vals else M.NAN


def _acc(field):
    return lambda vals: M.accuracy(np.concatenate([v[2] for v in vals]),
                                   np.concatenate([v[3] for v in vals]))[field] if vals else M.NAN


RQ1_STATS = ["accuracy", "balanced_accuracy", "drift_recall", "incident_recall", "accuracy_decided",
             "balanced_accuracy_decided", "undecided_share"]


def rq1_table(episodes: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Drift (positive) vs incident, at the same decision age for every method; 'both'/'neither' left out,
    downtime (C12) counted apart. Entities with a too-small gate pool (C8) get a row of counts only."""
    return pd.DataFrame(pmap(_rq1_row, episodes.groupby(KEY + ["counts_only"]), n_boot))


def _rq1_row(key, g: pd.DataFrame, n_boot: int) -> dict:
    ents, seeds, arr = per_entity(g, _episode_arrays)
    n = lambda truth, verdict=None: ((g["truth"] == truth) & (
        True if verdict is None else g["verdict"] == verdict)).sum() / len(seeds)
    t = g[g["truth"].isin(["drift", "incident"])]
    row = dict(zip(KEY, key), report="counts only (C8)" if key[-1] else "scored",
               n_entities=len(ents), n_seeds=len(seeds), n_entity_seeds=len(g[["entity", "seed"]].drop_duplicates()),
               drift_episodes=n("drift"), incident_episodes=n("incident"),
               drift_called_drift=n("drift", "drift"), incident_called_incident=n("incident", "incident"),
               undecided_drift=n("drift", "undecided"), undecided_incident=n("incident", "undecided"),
               downtime_episodes=n("downtime"), downtime_called_drift=n("downtime", "drift"),
               downtime_undecided=n("downtime", "undecided"),
               unscored_share=M.ratio((t["status"] != "scored").sum(), len(t)),
               distinct_p_drift=t.loc[t["status"] == "scored", "p_drift"].nunique())
    if not key[-1]:
        row |= ci_cols("auc", interval(len(ents), seed_mean(arr, _auc), n_boot))
        for f in RQ1_STATS:
            row |= ci_cols(f, interval(len(ents), seed_mean(arr, _acc(f)), n_boot))
    return row


def paired(g: pd.DataFrame, a: dict, b: dict, value, stat, n_boot: int, strata_col: str | None = None,
           side: str | None = None) -> dict:
    """stat(a) - stat(b) over the entities both runs cover, resampled together (seeds averaged); side="a" or "b":
    that side alone on the same units."""
    ga, gb = g.loc[(g[list(a)] == pd.Series(a)).all(axis=1)], g.loc[(g[list(b)] == pd.Series(b)).all(axis=1)]
    common = sorted(set(zip(ga["dataset"], ga["entity"])) & set(zip(gb["dataset"], gb["entity"])))
    seeds = sorted(set(ga["seed"]) & set(gb["seed"]))
    if not common or not seeds:
        return dict(estimate=M.NAN, lo=M.NAN, hi=M.NAN, n_entities=0, undefined_replicates=0, n_units=0)

    ka, kb = (set(zip(x["seed"], x["dataset"], x["entity"])) for x in (ga, gb))
    both = ka & kb  # a (seed, entity) unit enters only if both sides have it, so each seed compares the same entities

    def table(x):
        by = {k: v for k, v in x.groupby(["seed", "dataset", "entity"])}
        return [[value(by[(s, *e)]) if (s, *e) in both else None for e in common] for s in seeds]

    fa, fb = seed_mean(table(ga), stat), seed_mean(table(gb), stat)
    strata = [d for d, _ in common] if strata_col else None
    fn = {"a": fa, "b": fb}.get(side, lambda i: fa(i) - fb(i))
    return interval(len(common), fn, n_boot, strata) | dict(n_units=len(both))


def headline_table(episodes: pd.DataFrame, grid: dict, n_boot: int) -> pd.DataFrame:
    """C1: AUC(a) - AUC(b) at the headline variant, per dataset and pooled over the lead datasets. Entities with a
    too-small gate pool (C8) are left out and counted; undecided shares (C9) are shown for both methods."""
    h = grid["headline"]
    e = episodes[episodes["variant"] == h["variant"]]
    left_out = e[e["counts_only"]]
    e = e[~e["counts_only"]]
    rows = []
    lead = [d for d, role in grid["datasets"].items() if role == "lead"]
    for (det, drift), g in e.groupby(["detector", "drift"]):
        groups = [(d, g[g["dataset"] == d], None) for d in sorted(g["dataset"].unique())]
        groups.append((POOLED, g[g["dataset"].isin(lead)], "dataset"))
        for name, gg, strata in groups:
            r = paired(gg, {"method": h["a"]}, {"method": h["b"]}, _episode_arrays, _auc, n_boot, strata)
            ds = set(gg["dataset"]) if name == POOLED else {name}
            lo = left_out[(left_out["detector"] == det) & (left_out["drift"] == drift) & left_out["dataset"].isin(ds)]
            lo_units = lo[["dataset", "entity", "seed"]].drop_duplicates()
            never = set(zip(lo["dataset"], lo["entity"])) - set(zip(gg["dataset"], gg["entity"]))
            und = {f"undecided_share_{m}": _acc("undecided_share")([_episode_arrays(gg[gg["method"] == m])])
                   for m in (h["a"], h["b"])}
            und |= power_columns(gg, h["a"], h["b"])
            for side, m in (("a", h["a"]), ("b", h["b"])):  # M4: the absolute AUCs behind the difference, same units
                und |= ci_cols(f"auc_{m}", paired(gg, {"method": h["a"]}, {"method": h["b"]}, _episode_arrays, _auc,
                                                  n_boot, strata, side))
            if name == POOLED or name in ONE_UNIT:  # M6: units not independent there, so no test is shown
                und |= dict(sign_test_p=M.NAN, signflip_p=M.NAN, signflip_min_p=M.NAN)
            rows.append(dict(dataset=name, detector=det, drift=drift, variant=h["variant"],
                             comparison=f"AUC({h['a']}) - AUC({h['b']})", **ci_cols("auc_diff", r),
                             n_entities=r["n_entities"], scored_entity_seeds=r["n_units"],
                             undefined_replicates=r["undefined_replicates"],
                             counts_only_entity_seeds=len(lo_units), counts_only_all_seeds_entities=len(never), **und,
                             ci_includes_zero=bool(r["lo"] <= 0 <= r["hi"]) if np.isfinite(r["lo"]) else None))
    return pd.DataFrame(rows)


def power_columns(g: pd.DataFrame, a: str, b: str) -> dict:
    """M2: what the headline rests on. Scored drift / incident episodes per seed (method a), seeds in which the
    pooled AUC difference is defined (the seed mean averages only these, so different seeds can enter different
    datasets), and a check that does not use the percentile bootstrap: per-entity AUC differences (episodes pooled
    over the seeds both methods scored), sign test and exact / Monte-Carlo sign-flip test of their mean."""
    from scipy.stats import binomtest
    ga, gb = g[g["method"] == a], g[g["method"] == b]
    units = set(zip(ga["seed"], ga["entity"])) & set(zip(gb["seed"], gb["entity"]))
    keep = lambda x: x[[u in units for u in zip(x["seed"], x["entity"])]]
    ga, gb = keep(ga), keep(gb)
    seeds = sorted(set(ga["seed"]))
    sc = ga[(ga["status"] == "scored") & ga["truth"].isin(["drift", "incident"])]
    diff = lambda x, y: _auc([_episode_arrays(x)]) - _auc([_episode_arrays(y)])
    per_seed = [diff(ga[ga["seed"] == s], gb[gb["seed"] == s]) for s in seeds]
    ents = sorted(set(ga["entity"]))
    d = np.array([diff(ga[ga["entity"] == e], gb[gb["entity"] == e]) for e in ents], float)
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    out = dict(drift_episodes_scored_per_seed=(sc["truth"] == "drift").sum() / max(len(seeds), 1),
               incident_episodes_scored_per_seed=(sc["truth"] == "incident").sum() / max(len(seeds), 1),
               seeds=len(seeds), seeds_auc_defined=int(np.isfinite(per_seed).sum()),
               seeds_no_scored_episode=sum(sc[sc["seed"] == s].empty for s in seeds),
               entities_auc_defined=len(d), entity_auc_diff_mean=float(d.mean()) if len(d) else M.NAN,
               entities_a_better=int((d > 0).sum()), entities_b_better=int((d < 0).sum()),
               sign_test_p=binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else M.NAN,
               signflip_p=signflip_p(d), signflip_min_p=2 / 2 ** len(d) if len(d) else M.NAN)
    return out


def signflip_p(d: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """Two-sided sign-flip permutation p-value of mean(d) = 0; exact up to 16 values."""
    d = np.asarray(d, float)
    if not len(d):
        return M.NAN
    if len(d) <= 16:
        signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], (n, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((null >= abs(d.mean()) - 1e-12).mean())


# ---------- RQ1 construct validity (M2) ----------
HYPOTHESIS = {"spread": "drift > incident", "coherence": "drift > incident", "persistence": "drift > incident",
              "kswin": "not stated"}  # 03_method.tex: "We expect all four to be higher for drift than for incidents"
BREADTH_BINS = ["one_metric", "one_service", "0.1", "0.4", "0.9"]
SIGN_BINS = ["up", "down", "same", "mixed"]


def _entity_bootstrap(g: pd.DataFrame, fn, n_boot: int) -> dict:
    """fn(rows) over the episodes of resampled entities, episodes pooled over seeds within an entity."""
    parts = [x for _, x in g.groupby("entity")]
    cols = {c: [x[c].to_numpy() for x in parts] for c in ["truth", "p_drift", "inj_share", "inj_sign", *SIG]}
    stat = lambda idx: fn({c: np.concatenate([v[i] for i in idx]) if len(idx) else np.array([])
                           for c, v in cols.items()})
    return interval(len(parts), stat, n_boot)


def _spearman(x, y) -> float:
    from scipy.stats import spearmanr
    ok = np.isfinite(x.astype(float)) & np.isfinite(y.astype(float))
    if ok.sum() < 3 or np.ptp(x[ok].astype(float)) == 0 or np.ptp(y[ok].astype(float)) == 0:
        return M.NAN
    return float(spearmanr(x[ok], y[ok]).statistic)


def _median(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else M.NAN


def construct_table(episodes: pd.DataFrame, grid: dict, n_boot: int) -> pd.DataFrame:
    """Do the signature features track what was injected? Headline variant, methods a and b, drift scenarios with
    injection. Drift episodes overlapping exactly one injected change; incident episodes for the class medians and
    the AUC by breadth bin (positives: drift episodes of that bin; negatives: every incident episode)."""
    h = grid["headline"]
    e = episodes[(episodes["variant"] == h["variant"]) & episodes["method"].isin([h["a"], h["b"]])
                 & episodes["truth"].isin(["drift", "incident"])]
    if "inj_share" not in e:
        return pd.DataFrame()
    rows = []
    for (d, det, drift, method), g in e.groupby(["dataset", "detector", "drift", "method"]):
        dr = g[(g["truth"] == "drift") & (g["n_injected"] == 1)]
        if dr.empty:
            continue
        base = dict(dataset=d, detector=det, drift=drift, method=method,
                    drift_episodes_one_injection=len(dr), drift_episodes_other=int(((g["truth"] == "drift")
                                                                                     & (g["n_injected"] != 1)).sum()))

        def add(quantity, bin_, sub, fn, **extra):
            r = _entity_bootstrap(sub, fn, n_boot)
            rows.append(base | dict(quantity=quantity, bin=bin_, n_episodes=len(sub), n_entities=r["n_entities"],
                                    estimate=r["estimate"], lo=r["lo"], hi=r["hi"]) | extra)

        same = lambda c: np.isin(c["inj_sign"], ["up", "down", "same"]).astype(float)
        add("spearman(spread, injected share)", "all", dr, lambda c: _spearman(c["spread"], c["inj_share"]),
            hypothesis="> 0")
        add("spearman(coherence, one direction)", "all", dr, lambda c: _spearman(c["coherence"], same(c)),
            hypothesis="> 0 (up/down/same vs mixed)")
        for b in BREADTH_BINS:
            add("median spread", b, dr[dr["inj_breadth"] == b], lambda c: _median(c["spread"]),
                hypothesis="rises with breadth")
        for b in SIGN_BINS:
            add("median coherence", b, dr[dr["inj_sign"] == b], lambda c: _median(c["coherence"]),
                hypothesis="higher for one direction than mixed")
        for f in SIG:
            add(f"median {f}: drift - incident", "class", g,
                lambda c, f=f: _median(c[f][c["truth"] == "drift"]) - _median(c[f][c["truth"] == "incident"]),
                hypothesis=HYPOTHESIS[f], median_drift=_median(g.loc[g["truth"] == "drift", f]),
                median_incident=_median(g.loc[g["truth"] == "incident", f]),
                missing_drift=float(g.loc[g["truth"] == "drift", f].isna().mean()),
                missing_incident=float(g.loc[g["truth"] == "incident", f].isna().mean()))
        sc = g[(g["status"] == "scored") & ~g["counts_only"]]  # the AUC needs a fitted gate (C8); features do not
        for b in BREADTH_BINS:
            sub = sc[(sc["truth"] == "incident") | ((sc["inj_breadth"] == b) & (sc["n_injected"] == 1))]
            add("AUC by breadth bin", b, sub, lambda c: M.auc(c["p_drift"].astype(float), c["truth"] == "drift"),
                hypothesis="> 0.5", n_drift=int((sub["truth"] == "drift").sum()))
    return pd.DataFrame(rows)


# ---------- M3: time scale of every dataset ----------
def cadence_table(grid: dict) -> pd.DataFrame:
    """Window, stride, verdict wait and post-change horizon in minutes, from the main run settings
    (configs/runs + configs/detectors.yaml) and the sampling step of the prepared data; injected ramp / hold
    ranges of the main drift scenario (configs/drift.yaml, rows) in minutes."""
    drift = rx.yaml.safe_load((ROOT / "configs/drift.yaml").read_text())["scenarios"]["mixed"]
    st = {**drift["common"], **drift["streaming"]}
    rows = []
    configs, _ = expand(grid, studies=["main"])
    for d in grid["datasets"]:
        c = next(c for c in configs if c["dataset"] == d)
        r = rx.resolve(c)["stream"]
        steps = entity_steps(d)  # R-m6: every entity, not the first one only
        step = float(np.median(steps))
        excl = DATASETS.get(d, {}).get("drift_exclude_types", [])
        rng = lambda k: f"{st[k][0] * step:.3g}-{st[k][1] * step:.3g}"
        rows.append(dict(dataset=d, role=grid["datasets"][d], step_minutes=step,
                         window_rows=r["window"], window_minutes=r["window"] * step,
                         stride_rows=r["stride"], stride_minutes=r["stride"] * step,
                         decision_delay_windows=r["decision_delay"],
                         verdict_wait_minutes=(r["decision_delay"] - 1) * r["stride"] * step,
                         change_horizon_windows=r["change_horizon"],
                         post_change_horizon_minutes=r["change_horizon"] * r["stride"] * step,
                         post_change_horizon_hours=r["change_horizon"] * r["stride"] * step / 60,
                         injected_ramp_minutes=rng("ramp_rows"), injected_hold_minutes=rng("hold_rows"),
                         new_load_ramp_minutes="excluded" if "new_load" in excl else rng("new_load_ramp_rows"),
                         step_min_minutes=float(min(steps)), step_max_minutes=float(max(steps)), n_entities=len(steps))
                    | incident_durations(d, r["window"] * step))
    return pd.DataFrame(rows)


def entity_steps(dataset: str) -> list[float]:
    """Median sampling interval (minutes) of every prepared entity."""
    d = ROOT / "data/processed" / dataset / "series.parquet"
    return [float(pd.read_parquet(d / f"{e}.parquet", columns=["timestamp"])["timestamp"].diff().median()
                  / pd.Timedelta(minutes=1)) for e in list_entities(dataset)]


def incident_durations(dataset: str, window_minutes: float) -> dict:
    """Labelled incidents of the dataset, each distinct (start, end) once (IBM labels repeat per data centre);
    a point label lasts 0 minutes."""
    lab = pd.read_parquet(ROOT / "data/processed" / dataset / "labels.parquet", columns=["start", "end"])
    lab = lab.assign(end=lab["end"].fillna(lab["start"])).drop_duplicates()
    m = ((lab["end"] - lab["start"]) / pd.Timedelta(minutes=1)).to_numpy(float)
    q = lambda x: float(np.quantile(m, x)) if len(m) else M.NAN
    return dict(incidents_distinct=len(m), incident_median_minutes=q(0.5), incident_p75_minutes=q(0.75),
                incident_share_shorter_than_window=float((m < window_minutes).mean()) if len(m) else M.NAN)


CADENCE_NOTE = ("M3, time scale per dataset. step: median sampling interval of the prepared series. A window spans "
                "`window` rows and a new one starts every `stride` rows. verdict_wait: time from the end of an "
                "episode's first alarmed window to the window at which every method's verdict is read "
                "((decision_delay - 1) x stride). post_change_horizon: change_horizon windows x stride, the period "
                "counted as 'after a change'. Injected ramp and hold ranges: main drift scenario (mixed), streaming "
                "part, rows x step. step_minutes is the median over entities of each entity's median sampling "
                "interval (step_min/max_minutes: range over entities); minutes columns use it. incident_*: the "
                "dataset's labelled incidents (data/processed/{dataset}/labels.parquet), each distinct (start, end) "
                "once (IBM labels repeat in every data centre), duration end - start, share shorter than one window.")


# ---------- RQ2: paired differences against no_retrain ----------
VS_METRICS = ("false_pages_per_day_change", "paged_normal_share_change", "false_pages_per_day", "event_f1_page")

def vs_no_retrain_table(counts: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Each method minus no_retrain (same dataset, detector, drift, variant main), paired over entity x seed."""
    rows = []
    c = counts[counts["variant"] == "main"]
    for (d, det, drift), g in c.groupby(["dataset", "detector", "drift"]):
        for method in sorted(set(g["method"]) - {"no_retrain"}):
            row = dict(dataset=d, detector=det, drift=drift, variant="main", method=method, reference="no_retrain")
            for metric in VS_METRICS:
                r = paired(g, {"method": method}, {"method": "no_retrain"}, count_vector,
                           sum_stat(COUNT_METRICS[metric]), n_boot)
                row |= ci_cols(f"{metric}_diff", r) | {"n_entities": r["n_entities"]}
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- RQ2: absorbed incidents ----------
def absorbed_table(incidents: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Every adapting run against no_retrain (variant main) with the same dataset, detector, drift and seed."""
    ref = incidents[(incidents["method"] == "no_retrain") & (incidents["variant"] == "main")]
    rows = []
    for key, g in incidents.groupby(KEY):
        if key[-1] == "no_retrain" or "frozen" in key[3]:
            continue
        parts = []
        for (seed, entity), m in g.groupby(["seed", "entity"]):
            r = ref[(ref[["dataset", "detector", "drift", "seed", "entity"]]
                     == [key[0], key[1], key[2], seed, entity]).all(axis=1)]
            if len(r):
                parts.append(M.compare_incidents(m, r).assign(entity=entity, seed=seed))
        row = dict(zip(KEY, key))
        if not parts:
            rows.append(row | dict(verdict="no no_retrain reference"))
            continue
        c = pd.concat(parts)
        caught = c[c["paged_ref"]].groupby(["entity", "label_id"], as_index=False)["absorbed"].mean()
        v = M.absorbed_verdict(caught, n_boot)
        ns, fresh, supp = c["seed"].nunique(), c["newly_caught"], c["outcome"] == "suppressed"
        rows.append(row | v | dict(
            # M1 primary basis: incidents no_retrain announced fresh (paged, not under an already running page)
            fresh_caught_by_no_retrain_per_seed=fresh.sum() / ns,
            absorbed_fresh_per_seed=(fresh & c["absorbed"]).sum() / ns,
            suppressed_fresh_per_seed=(fresh & supp).sum() / ns,
            lost_fresh_per_seed=(fresh & c["lost"]).sum() / ns,
            # paged by the method only, and not under a page of its own already running
            gained_fresh_per_seed=(c["gained"] & ~c["already_paging"].astype(bool)).sum() / ns,
            absorbed_fresh_rate=M.ratio((fresh & c["absorbed"]).sum(), fresh.sum()),
            suppressed_per_seed=supp.sum() / ns,
            already_paging_share=M.ratio((c["paged"] & c["already_paging"]).sum(), c["paged"].sum()),
            ref_already_paging_share=M.ratio((c["paged_ref"] & c["already_paging_ref"]).sum(), c["paged_ref"].sum()))
                    | dict(margin=M.MARGIN, min_incidents=M.MIN_INCIDENTS,
                                   absorbed_per_seed=c["absorbed"].sum() / c["seed"].nunique(),
                                   caught_by_no_retrain_per_seed=c["paged_ref"].sum() / c["seed"].nunique(),
                                   lost=c["lost"].sum() / c["seed"].nunique(),
                                   gained=c["gained"].sum() / c["seed"].nunique()))
    return pd.DataFrame(rows)


# ---------- RQ3, RQ4 ----------
def rootcause_table(rc: pd.DataFrame, datasets: list[str], n_boot: int) -> pd.DataFrame:
    rows = [dict(dataset=d, status="n/a: no root-cause labels") for d in datasets
            if rc.empty or d not in set(rc["dataset"])]
    for key, g in (rc.groupby(KEY + ["level"]) if not rc.empty else []):
        row = dict(zip(KEY + ["level"], key), status="scored", incidents=g["label_id"].nunique(),
                   alarmed_share=g["alarmed"].mean())
        for k in (1, 3):
            ents, _, v = per_entity(g, lambda r, c=f"hit{k}": r[c].to_numpy(float))
            row |= ci_cols(f"hit@{k}", interval(len(ents), seed_mean(v, lambda x: np.concatenate(x).mean()
                                                                       if x else M.NAN), n_boot))
        rows.append(row)
    return pd.DataFrame(rows)


UNIT = ["dataset", "detector", "drift", "seed", "entity"]


def behaviour(alarms: pd.DataFrame, cut: float = FLOOD_SHARE) -> pd.DataFrame:
    """C17: each entity x detector x seed x drift scenario is flooding | silent | normal by its no_retrain
    (variant main) run: alarm share of stream windows above `cut` | no alarm | otherwise."""
    a = alarms[(alarms["method"] == "no_retrain") & (alarms["variant"] == "main")]
    share = a["alarms"] / a["windows"]
    return a[UNIT].assign(behaviour=np.select([share > cut, a["alarms"] == 0], ["flooding", "silent"], "normal"))


def normal_only(df: pd.DataFrame, beh: pd.DataFrame) -> pd.DataFrame:
    """Rows of `normal` units (any method or variant); units without a no_retrain run are dropped."""
    keep = beh.loc[beh["behaviour"] == "normal", UNIT]
    return df.merge(keep, on=UNIT) if not df.empty else df


def kept_note(beh: pd.DataFrame) -> str:
    """Entities kept per dataset for the *_normal captions."""
    parts = []
    for d, g in beh.groupby("dataset"):
        n = g["behaviour"].eq("normal")
        parts.append(f"{d}: {n.sum()} of {len(g)} entity x detector x seed x drift units normal, "
                     f"{g.loc[n, 'entity'].nunique()} of {g['entity'].nunique()} entities in at least one")
    return "C17 secondary analysis on 'normal' entities only (no_retrain neither silent nor alarming on more than " \
           f"{FLOOD_SHARE:.0%} of stream windows); main results stay on all entities. Kept: " + "; ".join(parts) + "."


def alarm_behaviour_table(alarms: pd.DataFrame, cut: float = FLOOD_SHARE) -> pd.DataFrame:
    """C10: base-detector behaviour (no_retrain, variant main) per dataset, detector and drift scenario."""
    a = alarms[(alarms["method"] == "no_retrain") & (alarms["variant"] == "main")]
    rows = []
    for (d, det, drift), g in a.groupby(["dataset", "detector", "drift"]):
        e = g.assign(share=g["alarms"] / g["windows"], none=g["alarms"] == 0).groupby("entity").agg(
            share=("share", "mean"), never=("none", "all"), never_some=("none", "any"))
        flood = e["share"] > cut
        rows.append(dict(dataset=d, detector=det, drift=drift, n_entities=len(e), n_seeds=g["seed"].nunique(),
                         never_alarm=int(e["never"].sum()), never_alarm_some_seed=int(e["never_some"].sum()),
                         flooding=int(flood.sum()), flood_cut=cut, median_alarm_share=e["share"].median(),
                         never_alarm_entities=";".join(e.index[e["never"]]),
                         flooding_entities=";".join(e.index[flood])))
    return pd.DataFrame(rows)


# ---------- RQ3 on RCAEval (scored case by case, C2/C16) ----------
@lru_cache(maxsize=None)
def _case_times(case: str) -> pd.DatetimeIndex:
    t = pd.read_parquet(ROOT / "data/processed/rcaeval/series.parquet" / f"{case}.parquet", columns=["timestamp"])
    return pd.DatetimeIndex(t["timestamp"]).sort_values()


def load_rcaeval(root: Path = RCA) -> pd.DataFrame:
    """Every results/rcaeval/{detector}/seed*/cases.parquet, with the number of fault rows in the alarm window."""
    parts = []
    for p in sorted(root.glob("*/seed*/cases.parquet")):
        cfg = rx.yaml.safe_load((p.parent / "config.yaml").read_text())
        parts.append(pd.read_parquet(p).assign(detector=p.parent.parent.name, seed=cfg["seed"],
                                               stride=cfg.get("run", {}).get("stride", M.NAN)))
    if not parts:
        return pd.DataFrame()
    c = pd.concat(parts, ignore_index=True)
    for col in ("z_hit1", "z_hit3"):
        c[col] = c[col].astype(float) if col in c else M.NAN  # z-score alone has no "same window" baseline
    c["fault_rows"] = [M.NAN if not a or det == "zscore" else
                       _case_times(k).searchsorted(e, "right") - _case_times(k).searchsorted(f, "left")
                       for k, a, det, f, e in zip(c["case"], c["alarm"], c["detector"], c["fault_start"],
                                                  c["window_end"])]
    return c


def rcaeval_table(c: pd.DataFrame, by: list[str], n_boot: int) -> pd.DataFrame:
    """hit@1/@3 per `by` and detector (plus all systems pooled, strata = system), intervals over (system, service, fault) cells."""
    if c.empty:
        return pd.DataFrame([dict(status="n/a: no results/rcaeval runs")])
    c = c.assign(diff_hit1=c["hit1"] - c["z_hit1"], diff_hit3=c["hit3"] - c["z_hit3"],
                 early=c["fault_rows"] <= c["stride"], **{f"chance_hit{k}": [M.chance_hit(n, 1, k)
                                                                         for n in c["n_services"]] for k in (1, 3)})
    groups = list(c.groupby(by + ["detector"]))
    if by == ["system"]:
        groups += [(("all", det), g) for det, g in c.groupby("detector")]
    rows = []
    for key, g in groups:
        per_case = g.groupby("case")
        first = per_case[["system", "true_service", "fault"]].first()
        cell = pd.factorize(pd.MultiIndex.from_frame(first))[0]  # S8: (system, service, fault) cell of each case
        cell_cases = [np.flatnonzero(cell == k) for k in range(cell.max() + 1)]
        strata = first.groupby(cell)["system"].first().to_numpy() if key[0] == "all" else None
        row = dict(zip(by + ["detector"], key), n_cases=len(per_case), n_cells=len(cell_cases),
                   n_seeds=g["seed"].nunique(),
                   true_not_monitored=int((~per_case["true_monitored"].first()).sum()),
                   alarm_share=g["alarm"].mean(), chance_hit1=g["chance_hit1"].mean(),
                   chance_hit3=g["chance_hit3"].mean())
        for col in ("hit1", "hit3", "z_hit1", "z_hit3", "diff_hit1", "diff_hit3"):
            x = per_case[col].mean().to_numpy(float)
            if np.isnan(x).all():
                continue
            row |= ci_cols(col, interval(len(cell_cases), lambda i, x=x: x[np.concatenate([cell_cases[j] for j in i])]
                                         .mean(), n_boot, strata))
        for k in (1, 3):
            lo, hi = row.get(f"diff_hit{k}_lo", M.NAN), row.get(f"diff_hit{k}_hi", M.NAN)
            row[f"attribution_vs_z{k}"] = ("n/a" if f"diff_hit{k}" not in row else "no interval" if np.isnan(lo)
                                           else "worse" if hi < 0 else "better" if lo > 0 else "no difference shown")
        a = g[g["alarm"] & g["fault_rows"].notna()]  # case-seed pairs that alarmed
        if len(a):
            row |= dict(early_share=a["early"].mean(), early_n=int(a["early"].sum()) / g["seed"].nunique(),
                        early_hit1=a.loc[a["early"], "hit1"].mean(), later_hit1=a.loc[~a["early"], "hit1"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def rcaeval_caption(t: pd.DataFrame) -> str:
    if "attribution_vs_z1" not in t:
        return RCA_NOTES
    v = t.loc[t["system"] != "all", "attribution_vs_z1"].value_counts()
    return (f"{RCA_NOTES} Attribution vs z on the same window, hit@1, per system and detector: "
            + ", ".join(f"{n} {k}" for k, n in v.items() if k != "n/a") + ".")


def mean_table(df: pd.DataFrame, by: list[str], cols: list[str], n_boot: int) -> pd.DataFrame:
    """Mean over entities of per-entity means (seeds averaged), with an entity bootstrap."""
    return pd.DataFrame(pmap(_mean_row, df.groupby(by), by, cols, n_boot))


def _mean_row(key, g: pd.DataFrame, by: list[str], cols: list[str], n_boot: int) -> dict:
    row = dict(zip(by, key))
    for c in cols:
        ents, seeds, v = per_entity(g, lambda r, c=c: float(r[c].mean()))
        row |= ci_cols(c, interval(len(ents), seed_mean(v, lambda x: np.nanmean(x) if x else M.NAN), n_boot))
    return row | dict(n_entities=g["entity"].nunique(), n_seeds=g["seed"].nunique())


POST_HOC = "post hoc, exploratory"


def study_kind(name: str, study: dict) -> str:
    """M4: a study declared after results were seen (grid key `post_hoc: true`, or a thr50 variant) is labelled."""
    if study.get("post_hoc") or str(study.get("variant", "")).startswith("thr50"):
        return POST_HOC
    return "sensitivity" if name.startswith("sens_") else "ablation"


def in_scope(study: dict, dataset: str, detector: str, drift: str) -> bool:
    """A study may narrow datasets / detectors / drift (as scripts/run_all.py expands it)."""
    return all(v in study.get(k, [v]) for k, v in (("datasets", dataset), ("detectors", detector), ("drift", drift)))


def nonzero_effects(abl: pd.DataFrame) -> pd.DataFrame:
    """Every ablation / sensitivity / post-hoc difference whose 95% interval excludes zero (no selection)."""
    rows = []
    for _, r in abl[abl.get("status", pd.Series(dtype=str)) == "scored"].iterrows():
        for m in [c[:-3] for c in abl if c.endswith("_diff_lo")]:
            lo, hi = r.get(f"{m}_lo"), r.get(f"{m}_hi")
            if pd.notna(lo) and pd.notna(hi) and (lo > 0 or hi < 0):
                rows.append({k: r[k] for k in ("kind", "study", "dataset", "detector", "drift", "method", "variant",
                                               "reference")} | dict(metric=m.removesuffix("_diff"),
                                                                    diff=r[m], lo=lo, hi=hi))
    cols = ["kind", "study", "dataset", "detector", "drift", "method", "variant", "reference", "metric", "diff", "lo",
            "hi"]
    return pd.DataFrame(rows, columns=cols)


def n_intervals(abl: pd.DataFrame) -> int:
    lo = [c for c in abl if c.endswith("_diff_lo")]
    return int(abl[lo].notna().to_numpy().sum()) if lo else 0


def posthoc_table(grid: dict, det: pd.DataFrame, absorbed: pd.DataFrame, abl: pd.DataFrame) -> pd.DataFrame:
    """M4 post-hoc studies (e.g. thr50): each variant beside its reference with M1's accounting, plus the paired
    differences already in the ablation table."""
    rows = []
    for name, study in grid["studies"].items():
        if study_kind(name, study) != POST_HOC:
            continue
        ref = study.get("reference", "main")
        for v, role in ((study["variant"], "post hoc"), (ref, "reference")):
            for method in study["methods"]:
                d = det[(det["variant"] == v) & (det["method"] == method)]
                for _, r in d.iterrows():
                    if not in_scope(study, r["dataset"], r["detector"], r["drift"]):
                        continue
                    k = dict(dataset=r["dataset"], detector=r["detector"], drift=r["drift"])
                    a = absorbed[(absorbed[list(k)] == list(k.values())).all(axis=1) & (absorbed["variant"] == v)
                                 & (absorbed["method"] == method)]
                    a = a.iloc[0] if len(a) else {}
                    x = abl[(abl["study"] == name) & (abl[list(k)] == list(k.values())).all(axis=1)
                            & (abl["method"] == method)] if role == "post hoc" and not abl.empty else pd.DataFrame()
                    x = x.iloc[0] if len(x) else {}
                    rows.append(dict(study=name, kind=POST_HOC, role=role, **k, method=method, variant=v,
                                     reference=ref if role == "post hoc" else None,
                                     refits_per_trace=r.get("refits_per_trace", M.NAN),
                                     **{c: r.get(c, M.NAN) for c in ("false_pages_per_day_change",
                                                                     "paged_normal_share_change", "event_f1_page")},
                                     **{c: a.get(c, M.NAN) for c in ("fresh_caught_by_no_retrain_per_seed",
                                                                     "absorbed_fresh_per_seed",
                                                                     "suppressed_fresh_per_seed", "absorbed_per_seed",
                                                                     "caught_by_no_retrain_per_seed")},
                                     **{c: x.get(c, M.NAN) for c in abl if c.endswith(("_diff", "_diff_lo", "_diff_hi"))}))
    return pd.DataFrame(rows)


def ablation_table(grid: dict, counts: pd.DataFrame, episodes: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Every non-required study against its reference variant, paired over entities."""
    rows = []
    for name, study in grid["studies"].items():
        if name in grid["required"] or study.get("timing"):
            continue
        ref = study.get("reference", "main")
        for method in study["methods"]:
            for (d, det, drift), g in counts[counts["method"] == method].groupby(["dataset", "detector", "drift"]):
                if not in_scope(study, d, det, drift):
                    continue
                base = dict(study=name, kind=study_kind(name, study),
                            dataset=d, detector=det, drift=drift, method=method,
                            variant=study["variant"], reference=ref)
                if not {ref, study["variant"]} <= set(g["variant"]):
                    rows.append(base | dict(status="missing runs"))
                    continue
                row = base | dict(status="scored")
                for metric in ("false_pages_per_day_change", "paged_normal_share_change", "event_f1_page"):
                    r = paired(g, {"variant": study["variant"]}, {"variant": ref},
                               count_vector, sum_stat(COUNT_METRICS[metric]), n_boot)
                    row |= ci_cols(f"{metric}_diff", r)
                e = episodes[(episodes[["dataset", "detector", "drift", "method"]] == [d, det, drift, method]).all(axis=1)
                             & ~episodes["counts_only"]]
                r = paired(e, {"variant": study["variant"]}, {"variant": ref}, _episode_arrays, _auc, n_boot)
                rows.append(row | ci_cols("auc_diff", r))
    return pd.DataFrame(rows)


# ---------- output ----------
def one_unit(df: pd.DataFrame, lead: list[str]) -> pd.DataFrame:
    """No interval or interval-based verdict for rows resting on a one-unit dataset (bootstrap_unit: dataset)."""
    if df.empty or "dataset" not in df:
        return df
    hit = df["dataset"].isin(ONE_UNIT) | ((df["dataset"] == POOLED) & bool(ONE_UNIT & set(lead)))
    df = df.copy()
    df.loc[hit, [c for c in df if c.endswith(("_lo", "_hi")) or c in ("lo", "hi")]] = M.NAN
    if "verdict" in df:
        df.loc[hit & df["verdict"].isin(["non-inferior", "not shown", "undefined: too few entities"]),
               "verdict"] = "counts only (one bootstrap unit)"
    if "ci_includes_zero" in df:
        df["ci_includes_zero"] = df["ci_includes_zero"].astype(object).where(~hit, None)
    return df.assign(interval=np.where(hit, "none: one bootstrap unit", "entity bootstrap 95%"))


def write_table(df: pd.DataFrame, path: Path, caption: str, label: str | None, full_tex: bool = False) -> None:
    """csv + tex of the whole table; the tex is {name}_full.tex when a compact {name}.tex is made for the paper."""
    if label:
        df = df.assign(provisional=label)
        caption = f"{label}. {caption}"
    df.to_csv(path.with_suffix(".csv"), index=False)
    shown = df.drop(columns=[c for c in ("provisional",) if c in df], errors="ignore")
    tex = shown.to_latex(index=False, float_format=lambda v: f"{v:.3g}", na_rep="--", escape=True,
                         caption=caption, label=f"tab:{path.stem}", longtable=False)
    (path.with_name(path.stem + "_full.tex") if full_tex else path.with_suffix(".tex")).write_text(tex)


# ---------- compact tables for the paper: key columns, CIs as [lo, hi], plain LaTeX (no booktabs) ----------
def fmt(r, col: str, d: int = 2, scale: float = 1.0) -> str:
    v = r.get(col, M.NAN)
    if v is None or not np.isfinite(float(v)):
        return "--"
    out = f"{float(v) * scale:.{d}f}"
    lo, hi = r.get(f"{col}_lo", M.NAN), r.get(f"{col}_hi", M.NAN)
    if lo is not None and hi is not None and np.isfinite(float(lo)) and np.isfinite(float(hi)):
        out += f" [{float(lo) * scale:.{d}f}, {float(hi) * scale:.{d}f}]"
    return out


def _rows(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """cols: header -> column name (as is) or function(row) -> str."""
    return pd.DataFrame([{h: (f(r) if callable(f) else r[f]) for h, f in cols.items()} for _, r in df.iterrows()],
                        columns=list(cols))


def _main_mixed(df, variant="main", datasets=None):
    d = df[(df["variant"] == variant) & (df["drift"] == "mixed")]
    return d[d["dataset"].isin(datasets)] if datasets else d


def c_detection(df, datasets):
    d = _main_mixed(df, datasets=datasets).sort_values(["dataset", "detector", "method"])
    return _rows(d, {"Dataset": "dataset", "Detector": "detector", "Method": "method",
                     "Event F1 (pages)": lambda r: fmt(r, "event_f1_page"),
                     "False pages/day after change": lambda r: fmt(r, "false_pages_per_day_change"),
                     "Paged share of normal time after change": lambda r: fmt(r, "paged_normal_share_change"),
                     "Fresh page delay p50 / p90 (min)": lambda r: f"{fmt(r, 'p50_page_delay_fresh_minutes', 1)} / "
                                                                   f"{fmt(r, 'p90_page_delay_fresh_minutes', 1)}",
                     "VUS-PR": lambda r: fmt(r, "vus_pr")})


def c_vs_no_retrain(df):
    d = df[df["drift"] == "mixed"].sort_values(["dataset", "detector", "method"])
    return _rows(d, {"Dataset": "dataset", "Detector": "detector", "Method": "method",
                     "Delta false pages/day after change": lambda r: fmt(r, "false_pages_per_day_change_diff"),
                     "Delta paged share after change": lambda r: fmt(r, "paged_normal_share_change_diff"),
                     "Delta false pages/day": lambda r: fmt(r, "false_pages_per_day_diff"),
                     "Delta event F1": lambda r: fmt(r, "event_f1_page_diff")})


def c_absorbed(df, datasets):
    """M1 primary: among incidents no_retrain announced fresh. Cell: absorbed / fresh caught (suppressed)."""
    d = _main_mixed(df, datasets=datasets).copy()
    d["cell"] = [f"{a:.1f} / {c:.1f} ({s:.1f}); {lo:.1f}; +{g:.1f}" for a, c, s, lo, g in
                 zip(d["absorbed_fresh_per_seed"], d["fresh_caught_by_no_retrain_per_seed"],
                     d["suppressed_fresh_per_seed"], d["lost_fresh_per_seed"], d["gained_fresh_per_seed"])]
    t = d.pivot_table(index="method", columns=["dataset", "detector"], values="cell", aggfunc="first")
    t.columns = [f"{a} {b}" for a, b in t.columns]
    return t.reset_index().rename(columns={"method": "Method"}).fillna("--")


def c_absorbed_all(df, datasets):
    """Secondary basis: every incident no_retrain paged, including those under an ongoing page."""
    d = _main_mixed(df, datasets=datasets).copy()
    d["cell"] = [f"{a:.1f} / {c:.1f} ({lo:.1f})" for a, c, lo in
                 zip(d["absorbed_per_seed"], d["caught_by_no_retrain_per_seed"], d["lost"])]
    t = d.pivot_table(index="method", columns=["dataset", "detector"], values="cell", aggfunc="first")
    t.columns = [f"{a} {b}" for a, b in t.columns]
    return t.reset_index().rename(columns={"method": "Method"}).fillna("--")


def c_headline(df):
    if "truth_basis" not in df:
        df = df.assign(truth_basis=TRUTH_PRIMARY)
    num = lambda r, c, f="{:.1f}": f.format(r[c]) if c in r and pd.notna(r[c]) else "--"
    return _rows(df.sort_values(["drift", "detector", "dataset", "truth_basis"]), {
        "Detector": "detector", "Dataset": "dataset", "Drift": "drift", "Truth": "truth_basis",
        "AUC(ADIG) - AUC(RawSig)": lambda r: fmt(r, "auc_diff"),
        "AUC ADIG": lambda r: fmt(r, "auc_adig"), "AUC RawSig": lambda r: fmt(r, "auc_rawsig"),
        "Entities": "n_entities", "Scored entity-seeds": "scored_entity_seeds",
        "Drift / incident eps. per seed": lambda r: f"{num(r, 'drift_episodes_scored_per_seed')} / "
                                                    f"{num(r, 'incident_episodes_scored_per_seed')}",
        "Seeds with AUC": lambda r: f"{num(r, 'seeds_auc_defined', '{:.0f}')} of {num(r, 'seeds', '{:.0f}')}",
        "Sign-flip p": lambda r: num(r, "signflip_p", "{:.2f}"),
        "Undecided ADIG / RawSig": lambda r: f"{r['undecided_share_adig']:.2f} / {r['undecided_share_rawsig']:.2f}"})


TRUTH_PRIMARY, TRUTH_FULL = "at decision (primary)", "whole episode (sensitivity)"


# ---------- round 2: drift none vs mixed, multiplicity, KSWIN missingness ----------
NODRIFT_COLS = ["page_recall", "event_f1_page", "false_pages_per_day", "paged_normal_share", "paged_before_end_share",
                "p50_page_delay_fresh_minutes", "vus_pr"]


def drift_none_table(det: pd.DataFrame, absorbed: pd.DataFrame, alarms: pd.DataFrame, lead: list[str]) -> pd.DataFrame:
    """M2: the lead datasets without injected drift (drift none: the only condition with no simulation) beside the
    main condition (mixed), variant main, every method; detection and RQ2 (fresh basis) columns and no_retrain's
    median alarm share."""
    d = det[(det["variant"] == "main") & det["dataset"].isin(lead)]
    keep = [c for c in d if c in KEY or any(c.startswith(x) for x in NODRIFT_COLS)] + ["fresh_paged_incidents",
                                                                                       "incidents"]
    d = d[[c for c in dict.fromkeys(keep) if c in d]]
    rq2 = ["fresh_caught_by_no_retrain_per_seed", "absorbed_fresh_per_seed", "suppressed_fresh_per_seed",
           "lost_fresh_per_seed", "gained_fresh_per_seed"]
    a = absorbed[(absorbed["variant"] == "main")][KEY + [c for c in rq2 if c in absorbed]]
    beh = alarm_behaviour_table(alarms)[["dataset", "detector", "drift", "median_alarm_share"]]
    return (d.merge(a, on=KEY, how="left").merge(beh.rename(columns={"median_alarm_share":
                                                                      "no_retrain_median_alarm_share"}),
                                                 on=["dataset", "detector", "drift"], how="left")
            .sort_values(["dataset", "detector", "method", "drift"]))


def _excl(df: pd.DataFrame, cols: list[str]) -> tuple[int, int]:
    k = n = 0
    for m in cols:
        lo, hi = df[f"{m}_lo"].astype(float), df[f"{m}_hi"].astype(float)
        ok = lo.notna() & hi.notna()
        n += int(ok.sum())
        k += int((ok & ((lo > 0) | (hi < 0))).sum())
    return k, n


def multiplicity_table(abl: pd.DataFrame, vs: pd.DataFrame) -> pd.DataFrame:
    """M6: k of N computed 95% intervals that exclude zero, per family (no adjustment anywhere)."""
    diffs = lambda df: [c[:-3] for c in df if c.endswith("_diff_lo")]
    rows = []
    for kind in ("ablation", "sensitivity", POST_HOC):
        k, n = _excl(abl[abl.get("kind", pd.Series(dtype=str)) == kind], diffs(abl)) if not abl.empty else (0, 0)
        rows.append(dict(family=kind, source="ablations.csv", excluding_zero=k, intervals=n))
    k, n = _excl(vs, diffs(vs)) if not vs.empty else (0, 0)
    rows.append(dict(family="RQ2 vs no_retrain", source="rq2_vs_no_retrain.csv", excluding_zero=k, intervals=n))
    return pd.DataFrame(rows)


def kswin_missing_table(episodes: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    """M7: share of episodes whose KSWIN flag is missing, by truth class (drift, incident), per method that saves a
    signature; truth at decision, every unit."""
    e = episodes[episodes["variant"].isin(variants) & episodes["truth"].isin(["drift", "incident"])
                 & episodes["kswin"].notna().groupby([episodes["method"], episodes["variant"]]).transform("any")]
    rows = []
    for (d, det, drift, v, m), g in e.groupby(["dataset", "detector", "drift", "variant", "method"]):
        r = dict(dataset=d, detector=det, drift=drift, variant=v, method=m)
        for t in ("drift", "incident"):
            x = g.loc[g["truth"] == t, "kswin"]
            r |= {f"episodes_{t}": len(x), f"kswin_missing_{t}": float(x.isna().mean()) if len(x) else M.NAN}
        rows.append(r)
    return pd.DataFrame(rows)


def c_construct(df):
    d = df[df["dataset"].isin(LEAD_ONLY) & (df["drift"] == "mixed")
           & df["quantity"].str.startswith(("spearman", "median", "AUC"))]
    d = d[~d["quantity"].isin(["median spread", "median coherence"])]  # bins: full table
    d = d.assign(q=d["quantity"] + np.where(d["bin"].isin(["all", "class"]), "", " " + d["bin"].astype(str)))
    return _rows(d.sort_values(["dataset", "detector", "method", "q"]), {
        "Dataset": "dataset", "Detector": "detector", "Method": "method", "Quantity": "q",
        "Estimate": lambda r: fmt(r, "estimate"), "Episodes": "n_episodes", "Hypothesis": "hypothesis"})


def c_nodrift(df, methods=("no_retrain", "adig", "k_window_page")):
    d = df[df["method"].isin(methods) & df["dataset"].isin(LEAD_ONLY)]
    return _rows(d.sort_values(["dataset", "detector", "method", "drift"]), {
        "Dataset": "dataset", "Detector": "detector", "Method": "method", "Drift": "drift",
        "Page recall": lambda r: fmt(r, "page_recall"), "Event F1": lambda r: fmt(r, "event_f1_page"),
        "False pages/day": lambda r: fmt(r, "false_pages_per_day"),
        "Paged share": lambda r: fmt(r, "paged_normal_share"),
        "Paged before end": lambda r: fmt(r, "paged_before_end_share"),
        "Fresh page delay p50 (min)": lambda r: fmt(r, "p50_page_delay_fresh_minutes", 1),
        "Fresh lost / caught": lambda r: (f"{fmt(r, 'lost_fresh_per_seed', 1)} / "
                                          f"{fmt(r, 'fresh_caught_by_no_retrain_per_seed', 1)}"
                                          if r["method"] != "no_retrain" else "--"),
        "Median alarm share (no retrain)": lambda r: fmt(r, "no_retrain_median_alarm_share")})


def c_cadence(df):
    step = lambda r: (f"{r['step_minutes']:.3g}" if r.get("step_min_minutes") == r.get("step_max_minutes")
                      or "step_min_minutes" not in r else
                      f"{r['step_minutes']:.3g} ({r['step_min_minutes']:.3g}-{r['step_max_minutes']:.3g})")
    return _rows(df, {"Dataset": "dataset", "Step (min)": step,
                      "Window (min)": lambda r: f"{r['window_minutes']:.3g}",
                      "Stride (min)": lambda r: f"{r['stride_minutes']:.3g}",
                      "Verdict wait (min)": lambda r: f"{r['verdict_wait_minutes']:.3g}",
                      "After change (min)": lambda r: f"{r['post_change_horizon_minutes']:.4g}",
                      "Ramp (min)": "injected_ramp_minutes", "Hold (min)": "injected_hold_minutes",
                      "New-load ramp (min)": "new_load_ramp_minutes",
                      "Incidents": lambda r: f"{r.get('incidents_distinct', float('nan')):.0f}",
                      "Incident median / p75 (min)": lambda r: (f"{r.get('incident_median_minutes', M.NAN):.3g} / "
                                                                f"{r.get('incident_p75_minutes', M.NAN):.3g}"),
                      "Shorter than a window": lambda r: fmt(r, "incident_share_shorter_than_window")})


def c_effects(df):
    return _rows(df.sort_values(["kind", "study", "dataset", "detector", "drift", "metric"]), {
        "Kind": "kind", "Study": "study", "Dataset": "dataset", "Detector": "detector", "Drift": "drift",
        "Method": "method", "Metric": "metric",
        "Diff [95%]": lambda r: fmt({"diff": r["diff"], "diff_lo": r["lo"], "diff_hi": r["hi"]}, "diff", 3)})


def c_posthoc(df):
    if df.empty:
        return pd.DataFrame(columns=["Study"])
    d = df[df["drift"] == "mixed"].sort_values(["study", "dataset", "detector", "method", "role"])
    return _rows(d, {"Study": "study", "Dataset": "dataset", "Detector": "detector", "Method": "method",
                     "Variant": "variant", "Refits/trace": lambda r: fmt(r, "refits_per_trace", 1),
                     "Fresh absorbed / caught (suppr.)": lambda r: (
                         f"{fmt(r, 'absorbed_fresh_per_seed', 1)} / {fmt(r, 'fresh_caught_by_no_retrain_per_seed', 1)}"
                         f" ({fmt(r, 'suppressed_fresh_per_seed', 1)})"),
                     "False pages/day after change": lambda r: fmt(r, "false_pages_per_day_change"),
                     "Paged share after change": lambda r: fmt(r, "paged_normal_share_change"),
                     "Delta paged share vs ref.": lambda r: fmt(r, "paged_normal_share_change_diff")})


def c_rq1(df):
    d = _main_mixed(df, "frozen")
    d = d[d["report"] == "scored"].sort_values(["dataset", "detector", "method"])
    return _rows(d, {"Dataset": "dataset", "Detector": "detector", "Method": "method",
                     "Drift / incident eps. per seed": lambda r: f"{r['drift_episodes']:.1f} / {r['incident_episodes']:.1f}",
                     "AUC": lambda r: fmt(r, "auc"), "Balanced acc.": lambda r: fmt(r, "balanced_accuracy"),
                     "Undecided": lambda r: fmt(r, "undecided_share")})


def c_rcaeval(df):
    return _rows(df, {"System": "system", "Detector": "detector", "Cases": "n_cases",
                      "hit@1": lambda r: fmt(r, "hit1"), "z hit@1": lambda r: f"{r['z_hit1']:.2f}",
                      "Diff @1": lambda r: fmt(r, "diff_hit1"), "hit@3": lambda r: f"{r['hit3']:.2f}",
                      "z hit@3": lambda r: f"{r['z_hit3']:.2f}", "Diff @3": lambda r: fmt(r, "diff_hit3")})


def c_faith(df):
    d = _main_mixed(df)
    d = d[(d["method"] == "adig") & np.isfinite(d["excess_drop_rel"].astype(float))].sort_values(["dataset", "detector", "k"])
    return _rows(d, {"Dataset": "dataset", "Detector": "detector", "k": "k",
                     "Excess drop / score": lambda r: fmt(r, "excess_drop_rel"),
                     "Share beating random": lambda r: fmt(r, "share_beaten")})


def c_runtime(df):
    return _rows(df.sort_values(["dataset", "detector", "method"]), {
        "Dataset": "dataset", "Detector": "detector", "Method": "method", "Device": "device",
        "ms/window": lambda r: fmt(r, "seconds_per_window", 1, 1e3),
        "Refit ms/window": lambda r: fmt(r, "seconds_refit_per_window", 1, 1e3),
        "Refits": lambda r: fmt(r, "n_refits", 1), "Peak MB/window": lambda r: fmt(r, "peak_mb_window", 3),
        "Process RSS MB": lambda r: fmt(r, "peak_rss_mb_process", 0)})


def c_ablations(df, kind):
    d = df[(df["kind"] == kind) & (df["drift"] == "mixed") & (df["status"] == "scored")]
    return _rows(d.sort_values(["study", "dataset", "detector", "method"]), {
        "Study": "study", "Dataset": "dataset", "Detector": "detector", "Method": "method",
        "Delta false pages/day after change": lambda r: fmt(r, "false_pages_per_day_change_diff"),
        "Delta paged share after change": lambda r: fmt(r, "paged_normal_share_change_diff"),
        "Delta event F1": lambda r: fmt(r, "event_f1_page_diff"), "Delta AUC": lambda r: fmt(r, "auc_diff")})


def c_behaviour(df):
    return _rows(df, {"Dataset": "dataset", "Detector": "detector", "Drift": "drift", "Entities": "n_entities",
                      "Never alarm": "never_alarm", "Never alarm (some seed)": "never_alarm_some_seed",
                      "Flooding": "flooding", "Median alarm share": lambda r: fmt(r, "median_alarm_share")})


LEAD_ONLY, SECONDARY = ["exathlon", "ibmconsole"], ["mscloud", "nab"]
ABS_SPLIT = [("", LEAD_ONLY, "lead"), ("_secondary", SECONDARY, "secondary")]
COMPACT = {  # name of the full table -> [(compact name, function, short caption)]
    "detection": [("detection", lambda d: c_detection(d, LEAD_ONLY), "Detection, lead datasets, drift mixed, variant main."),
                  ("detection_secondary", lambda d: c_detection(d, SECONDARY),
                   "Detection, secondary datasets, drift mixed, variant main.")],
    "detection_normal": [("detection_normal", lambda d: c_detection(d, LEAD_ONLY),
                          "C17 secondary: detection on normal entity x detector x seed units, lead datasets, drift mixed, variant main.")],
    "rq2_vs_no_retrain": [(f"rq2_vs_no_retrain{sfx}", lambda d, ds=ds: c_vs_no_retrain(d[d["dataset"].isin(ds)]),
                           f"Method minus no_retrain, {what} datasets, drift mixed, variant main, paired over entities.")
                          for sfx, ds, what in ABS_SPLIT],
    "rq2_absorbed": [(f"rq2_absorbed{sfx}", lambda d, ds=ds: c_absorbed(d, ds), f"Absorbed incidents, {what} "
                      "datasets, drift mixed, variant main, among FRESH incidents (paged by no_retrain and not under "
                      "a page already running when they began; M1). Cell: absorbed / fresh caught by no_retrain "
                      "(suppressed: alarmed, judged drift, never paged); lost: fresh, not paged by the method for any "
                      "reason; +gained: paged fresh by the method only. Mean counts per seed. Counts only (C14).")
                     for sfx, ds, what in ABS_SPLIT]
                    + [(f"rq2_absorbed_all{sfx}", lambda d, ds=ds: c_absorbed_all(d, ds), "Secondary basis: absorbed "
                        f"incidents, {what} datasets, including incidents under an ongoing page. Cell: absorbed / "
                        "caught by no_retrain (lost), mean counts per seed.") for sfx, ds, what in ABS_SPLIT],
    "rq2_absorbed_normal": [(f"rq2_absorbed_normal{sfx}", lambda d, ds=ds: c_absorbed(d, ds), "C17 secondary: "
                             f"absorbed incidents on normal units, {what} datasets, fresh basis. Cell: absorbed / "
                             "fresh caught by no_retrain (suppressed); lost; +gained, mean counts per seed.") for sfx, ds, what in ABS_SPLIT],
    "rq1_headline": [("rq1_headline", c_headline, "C1 headline, frozen detector, gate without change alignment. "
                      "Truth: episode class at the decision age (pre-specified primary) or over the whole episode "
                      "(sensitivity, M2). Seeds with AUC: the seed mean averages only these. Sign-flip p: "
                      "permutation check over per-entity AUC differences (a check, not a primary test).")],
    "construct_validity": [("construct_validity", c_construct, "M2 construct validity, headline variant (frozen, no "
                            "change alignment), lead datasets, drift mixed: do spread and coherence track the "
                            "injected breadth and direction; class medians (drift - incident) against the "
                            "hypothesised direction; AUC by injected breadth bin. Entity bootstrap, episodes pooled "
                            "over seeds within an entity.")],
    "cadence": [("cadence", c_cadence, "M3: time scale per dataset (minutes).")],
    "drift_none_vs_mixed": [("drift_none_vs_mixed", lambda d: c_nodrift(d), "M2: lead datasets without injected drift "
                             "(none) and with it (mixed), variant main.")],
    "kswin_missing": [("kswin_missing", lambda d: _rows(d[d["dataset"].isin(LEAD_ONLY)], {
        "Dataset": "dataset", "Detector": "detector", "Drift": "drift", "Variant": "variant", "Method": "method",
        "Missing (drift)": lambda r: fmt(r, "kswin_missing_drift"),
        "Missing (incident)": lambda r: fmt(r, "kswin_missing_incident"),
        "Episodes drift / incident": lambda r: f"{r['episodes_drift']} / {r['episodes_incident']}"}),
                       "M7: KSWIN flag missing, by truth class, lead datasets.")],
    "effects_nonzero": [("effects_nonzero", c_effects, "Every ablation, sensitivity and post-hoc difference whose 95% "
                         "interval excludes zero (all of them; none selected).")],
    "posthoc_thr50": [("posthoc_thr50", c_posthoc, "POST HOC, EXPLORATORY (internal review M4, decided after the grid-v1 "
                       "results were seen): gate threshold 0.5 against the reference variant, drift mixed.")],
    "rq1_headline_normal": [("rq1_headline_normal", c_headline, "C17 secondary: C1 headline on normal units.")],
    "rq1_drift_vs_incident": [("rq1_drift_vs_incident", c_rq1, "Drift vs incident, frozen detector, drift mixed; "
                               "scored entity-seeds only (C8).")],
    "rq3_rcaeval": [("rq3_rcaeval", c_rcaeval, "Root cause on RCAEval RE1: attribution vs z-score ranking of the "
                     "same alarm window; 95% bootstrap over (system, service, fault) cells.")],
    "rq3_faithfulness": [("rq3_faithfulness", c_faith, "Deletion test, ADIG alerts, drift mixed, variant main: score "
                          "drop of the top-k metrics minus random-k, relative to the score.")],
    "rq4_runtime": [("rq4_runtime", c_runtime, "Cost per stream window.")],
    "ablations": [("ablations", lambda d: c_ablations(d, "ablation"), "Ablations minus their reference, drift mixed."),
                  ("sensitivity", lambda d: c_ablations(d, "sensitivity"),
                   "Threshold and decision-delay sensitivity minus the main setting, drift mixed.")],
    "alarm_behaviour": [("alarm_behaviour", c_behaviour, "C10: base-detector alarm behaviour (no_retrain, 0.99 quantile).")],
}


TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
       "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"$<$", ">": r"$>$"}


def _esc(x) -> str:
    return "".join(TEX.get(ch, ch) for ch in str(x))


def write_compact(df: pd.DataFrame, path: Path, caption: str, full: str, label: str | None) -> None:
    """Paper table: tabular with \\hline only (the Frontiers class has no booktabs), repeated leading keys blanked."""
    caption = f"{label}. {caption}" if label else caption
    caption += (" Intervals: 95% entity bootstrap where shown; none for IBM Console (one bootstrap unit) or where "
                f"undefined. Full table and definitions: analysis/tables/{full}.csv.")
    orig = df.astype(str).to_numpy().tolist()
    rows = [list(r) for r in orig]
    for i in range(1, len(rows)):  # blank a repeated dataset / detector
        for c in range(min(2, df.shape[1])):
            if orig[i][:c + 1] == orig[i - 1][:c + 1]:
                rows[i][c] = ""
    body = [" & ".join(_esc(v) for v in r) + r" \\" for r in rows]
    tex = [r"\begin{table}[!ht]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           r"\caption{" + _esc(caption) + "}",
           r"\label{tab:" + path.stem + "}", r"\begin{tabular}{" + "l" * df.shape[1] + "}", r"\hline",
           " & ".join(_esc(c) for c in df.columns) + r" \\", r"\hline", *body, r"\hline", r"\end{tabular}",
           r"\end{table}"]
    path.with_suffix(".tex").write_text("\n".join(tex) + "\n")


FIG_WIDTH = 6.9  # inches = the paper's text width, so 1 pt here is 1 pt in print
FIG_FONT = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
            "legend.fontsize": 9, "figure.titlesize": 9.5, "pdf.fonttype": 42}
FIG_NAMES = {"exathlon": "Exathlon", "ibmconsole": "IBM Console", "mscloud": "Microsoft", "nab": "NAB",
             "iforest": "IF", "conv_ae": "AE", "none": "no injected drift", "mixed": "mixed drift"}
FIG_METRIC = {"false_pages_per_day_change": "false pages/day (after change)",  # short: must fit one panel height
              "paged_normal_share_change": "paged share (after change)",
              "event_f1_page": "event-wise F1 (pages)", "auc": "ROC-AUC, drift vs incident",
              "seconds_per_window": "seconds per window"}
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "p", "h", "*"]


def bar_figure(df: pd.DataFrame, metric: str, path: Path, title: str, label: str | None) -> bool:
    """Point-and-interval plot printed at FIG_WIDTH: one panel per dataset (and drift scenario, when several),
    two per row, lettered (a), (b), ...; detectors on the x axis; each method a colour + marker, offset side by side,
    with its 95% interval; one shared legend centred below the panels."""
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    df = df[np.isfinite(df[metric].astype(float))]
    if df.empty:
        return False
    by = ["dataset"] + (["drift"] if df["drift"].nunique() > 1 else [])
    panels = sorted(set(map(tuple, df[by].to_numpy())))
    methods = sorted(df["method"].unique())
    dets = sorted(df["detector"].unique(), key=lambda d: FIG_NAMES.get(d, d))
    style = {m: (OKABE_ITO[i % len(OKABE_ITO)], MARKERS[i % len(MARKERS)]) for i, m in enumerate(methods)}
    width = 0.8
    offset = {m: (i - (len(methods) - 1) / 2) * width / max(len(methods), 1) for i, m in enumerate(methods)}
    ncol = min(2, len(panels))
    nrow = -(-len(panels) // ncol)
    per_row = max(1, min(4, int(FIG_WIDTH * 72 / (5.5 * max(map(len, methods)) + 30))))  # 9 pt names must fit
    legend_rows = -(-(len(methods) + (metric == "auc")) // per_row)
    with plt.rc_context(FIG_FONT):
        fig, axes = plt.subplots(nrow, ncol, figsize=(FIG_WIDTH, 2.3 * nrow + 0.25 * legend_rows + 0.3), squeeze=False)
        for k, (ax, key) in enumerate(zip(axes.flat, panels)):
            g = df[(df[by] == list(key)).all(axis=1)]
            for m, r in g.groupby("method"):
                x = [dets.index(d) + offset[m] for d in r["detector"]]
                v = r[metric].astype(float).to_numpy()
                lo, hi = r[f"{metric}_lo"].astype(float).to_numpy(), r[f"{metric}_hi"].astype(float).to_numpy()
                err = np.vstack([v - lo, hi - v]).clip(0)
                c, mk = style[m]
                ax.errorbar(x, v, yerr=np.where(np.isfinite(err), err, 0), fmt=mk, color=c, markersize=5,
                            markeredgecolor="black", markeredgewidth=0.4, elinewidth=0.9, capsize=2, label=m)
            ax.set_xticks(range(len(dets)), [FIG_NAMES.get(d, d) for d in dets])
            ax.set_xlim(-0.6, len(dets) - 0.4)
            ax.set_title(f"({chr(97 + k)}) " + ", ".join(FIG_NAMES.get(x, x) for x in key))
            ax.set_ylabel(FIG_METRIC.get(metric, metric.replace("_", " ")))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))  # always 0.5, never .5
            ax.grid(linewidth=0.4, alpha=0.5)
            ax.set_axisbelow(True)
            if metric == "auc":
                ax.set_ylim(0, 1)
                ax.axhline(0.5, color="black", linewidth=0.8, linestyle=":")  # chance
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
        handles = [plt.Line2D([], [], color=style[m][0], marker=style[m][1], markeredgecolor="black",
                              markeredgewidth=0.4, linestyle="none", markersize=6, label=m) for m in methods]
        if metric == "auc":
            handles.append(plt.Line2D([], [], color="black", linewidth=0.8, linestyle=":", label="chance (0.5)"))
        fig.legend(handles=handles, loc="lower center", ncol=min(per_row, len(handles)), frameon=False)
        bottom = (0.25 * legend_rows + 0.15) / fig.get_figheight()
        if label:
            fig.suptitle(f"{label}: {title}", color="#D55E00")
        fig.tight_layout(rect=(0, bottom, 1, 1))
        fig.savefig(path)
        plt.close(fig)
    return True


def complete_shards(required: pd.DataFrame) -> list[str]:
    """Datasets whose required runs are all current."""
    ok = required.groupby("dataset")["status"].agg(lambda s: (s == "current").all())
    return sorted(ok.index[ok])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=Path, default=GRID)
    ap.add_argument("--draft", type=Path, help="write here, marked provisional, whatever the grid's state")
    ap.add_argument("--label", default="PROVISIONAL: grid incomplete", help="mark of every draft output")
    ap.add_argument("--partial", action="store_true",
                    help="only the shards whose required runs are all current; writes to --draft "
                         "(default analysis/draft), marked 'DRAFT: shards X complete'")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=4, help="processes that read the runs (joblib)")
    a = ap.parse_args(argv)
    grid = load_grid(a.grid)
    cov = coverage(grid)
    required = cov[cov["required"]]
    if a.partial:
        done = complete_shards(required)
        if not done:
            print("no shard has all its required runs current", file=sys.stderr)
            return 1
        a.draft = a.draft or Path("analysis/draft")
        a.label = f"DRAFT: shards {', '.join(done)} complete"
        cov = cov.assign(status=cov["status"].where(cov["dataset"].isin(done) | (cov["status"] != "current"),
                                                    "current (shard incomplete, not used)"))
    final = a.draft is None
    if final and not (required["status"] == "current").all():
        print(required["status"].value_counts().to_string(), file=sys.stderr)
        print("grid incomplete: nothing written to analysis/tables. Use --draft DIR for a marked provisional run.",
              file=sys.stderr)
        return 2
    label = None if final else a.label
    tables_dir = ROOT / "analysis/tables" if final else ROOT / a.draft / "tables"
    figures_dir = ROOT / "analysis/figures" if final else ROOT / a.draft / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    use = {"current"} if final or a.partial else {"current", "stale"}
    write_table(cov, tables_dir / "coverage", "Runs of the grid and their state.", label)
    if not cov["status"].isin(use).any():
        print("no finished run to analyse", file=sys.stderr)
        return 1
    global JOBS
    JOBS = a.jobs
    data = load_all(cov, use, a.jobs)
    # timing studies (C7) feed RQ4 only; their results duplicate other runs and stay out of every other table
    timing = {st["variant"] for st in grid["studies"].values() if st.get("timing")}
    runtime_all = data["runtime"]
    data = {k: v[~v["variant"].isin(timing)] if "variant" in v else v for k, v in data.items()}
    rt_src = runtime_all[runtime_all["variant"].isin(timing)]
    rt_note = ("Idle-CPU timing runs (C7, C18): one run at a time, 1 thread, detector on CPU, "
               f"variant(s) {', '.join(sorted(timing))}.")
    if rt_src.empty:
        rt_src, rt_note = data["runtime"], "Timing from the grid runs (busy machine, conv_ae on MPS): NOT idle-CPU timing."
    n = a.n_boot
    datasets = sorted(grid["datasets"])
    lead = [d for d, role in grid["datasets"].items() if role == "lead"]
    rca = load_rcaeval()
    rca_t = rcaeval_table(rca, ["system"], n)
    det = one_unit(detection_table(data["counts"], n), lead)
    rq1 = one_unit(rq1_table(data["episodes"], n), lead)
    out = {
        "detection": (det, "Event-wise F1 (pages and alarm episodes), VUS-PR, detection delay (minutes), false "
                           "pages per day after change (downtime apart); point-adjusted F1 secondary. 95% entity "
                           f"bootstrap. Undecided episodes alert, so they count as pages. {NOTES['downtime']} "
                           f"{NOTES['unit']}"),
        "rq1_drift_vs_incident": (rq1, "Drift (positive) vs incident episodes at the same decision age. "
                                       f"{NOTES['undecided']} {NOTES['downtime']} {NOTES['pool']} {NOTES['unit']}"),
        "rq1_headline": (pd.concat([
            headline_table(data["episodes"], grid, n).assign(truth_basis=TRUTH_PRIMARY),
            headline_table(data["episodes"].assign(truth=data["episodes"]["truth_full"]), grid, n)
            .assign(truth_basis=TRUTH_FULL)], ignore_index=True),
                         f"C1 headline: paired AUC difference. truth_basis: episode class at the decision age "
                         f"(`truth_at_decision`, the pre-specified primary) or over the whole episode (`truth`, "
                         f"sensitivity row, M2). Power columns (M2): scored drift / incident episodes per seed of "
                         f"{grid['headline']['a']}; seeds_auc_defined of seeds (the seed mean averages only these, "
                         f"so it averages over different seed subsets); entities_auc_defined, sign_test_p and "
                         f"signflip_p: per-entity AUC differences (episodes pooled over seeds), a check that does not "
                         f"use the percentile bootstrap, not a primary test. {NOTES['undecided']} {NOTES['pool']} "
                         f"{NOTES['unit']}"),
        "construct_validity": (construct_table(data["episodes"][data["episodes"]["dataset"].isin(lead)], grid, n),
                               "M2 construct validity on the headline variant (methods "
                               f"{grid['headline']['a']} and {grid['headline']['b']}): drift episodes that overlap "
                               "exactly one injected change (drift_episodes_other: overlapping none or several, left "
                               "out), with the change's injected share of metrics, breadth and sign "
                               "(src/drift_inject.py log, rebuilt by load_entity). Spearman of spread with the "
                               "injected share; Spearman of coherence with a one-direction indicator (sign up, down "
                               "or same = 1, mixed = 0); median spread by breadth bin and coherence by sign bin; "
                               "class medians (drift - incident) of every signature feature beside the hypothesised "
                               "direction (03_method.tex), with the share missing; AUC by breadth bin (drift "
                               "episodes of the bin against every incident episode, scored episodes only). Signature "
                               "values as saved at the method's verdict; they do not depend on the gate, so every "
                               "unit enters except in the AUC, which leaves C8 counts-only units out. Entity "
                               f"bootstrap 95%, episodes pooled over seeds within an entity. {NOTES['unit']}"),
        "cadence": (cadence_table(grid), CADENCE_NOTE),
        "rq2_vs_no_retrain": (vs_no_retrain_table(data["counts"], n),
                              "Method minus no_retrain, variant main, paired over entities (seeds averaged inside): "
                              f"false pages per day after change, overall, and event-wise F1 on pages. {NOTES['unit']}"),
        "rq2_absorbed": (absorbed_table(data["incidents"], n),
                         f"Absorbed incidents vs no_retrain; non-inferiority margin {M.MARGIN:.0%} (C6), "
                         f"counts only below {M.MIN_INCIDENTS} incidents. caught_by_no_retrain: incidents paged by "
                         "no_retrain in >= 1 seed; absorbed: their sum of absorbed shares over the seeds in which "
                         "no_retrain paged them (numerator of rate). *_per_seed, lost and gained: mean count per seed, "
                         f"so absorbed_per_seed <= lost always. {NOTES['unit']}"),
        "rq3_rootcause": (rootcause_table(data["rootcause"], datasets, n), "Root-cause hit@1/@3 of top attributions."),
        "rq3_faithfulness": (mean_table(data["faithfulness"].assign(
            excess_drop=lambda f: f["drop_top"] - f["drop_random"],
            excess_drop_rel=lambda f: (f["drop_top"] - f["drop_random"]) / f["score"]), KEY + ["k"],
            ["excess_drop", "excess_drop_rel", "share_beaten"], n),
            "Deletion test: score drop of the top-k attributed metrics minus random-k deletion (absolute, and "
            "relative to the window's score; raw units differ between detectors). Entities without alarms have "
            "no rows."),
        "rq4_runtime": (mean_table(rt_src.assign(seconds_refit_per_window=rt_src["seconds_refit"] / rt_src["n_windows"]),
                                   KEY + ["device"], ["seconds_per_window", "seconds_refit_per_window", "n_refits",
                                                      "seconds_fit", "peak_mb_window", "peak_rss_mb_process"], n),
                        "Per stream window, mean over entities (95% entity bootstrap): seconds_per_window = score + "
                        "attribution + policy; refits apart (seconds_refit_per_window = refit time / stream windows; "
                        f"seconds_fit = initial fit); peak_mb_window = largest tracemalloc peak while one window is processed (Python/numpy heap, every "
                        f"mem_every-th window, untimed; torch native memory not traced); peak_rss_mb_process = whole "
                        f"process. {rt_note}"),
        "ablations": (ablation_table(grid, data["counts"], data["episodes"], n),
                      "Ablation and sensitivity studies minus their reference variant, paired over entities. "
                      "Threshold studies are sensitivity only; the main threshold quantile stays 0.99 (C10). "
                      f"{NOTES['pool']} {NOTES['unit']}"),
        "alarm_behaviour": (alarm_behaviour_table(data["alarms"]),
                            f"C10: base-detector alarm behaviour (no_retrain, variant main, threshold quantile 0.99). "
                            f"never_alarm: no alarm in any seed; never_alarm_some_seed: none in at least one seed; "
                            f"flooding: alarm share of stream windows (mean over seeds) above {FLOOD_SHARE:.0%}. "
                            "Reported as detector behaviour, not tuned away."),
        "rq3_rcaeval": (rca_t, rcaeval_caption(rca_t)),
        "rq3_rcaeval_fault": (rcaeval_table(rca, ["system", "fault"], n), f"Secondary: per fault type. {RCA_NOTES}"),
        "checks": (data["checks"], "Post-change intervals and truth at decision rebuilt by the analysis vs the "
                                   "run's episode truth (a run-side drift equal to an analysis-side downtime is not a "
                                   "mismatch); undecided episodes that never paged."),
    }
    beh = behaviour(data["alarms"])  # C17 secondary: the same tables on "normal" entities only
    normal = {k: normal_only(data[k], beh) for k in ("counts", "episodes", "incidents")}
    for name, df in [("detection", detection_table(normal["counts"], n)), ("rq1_drift_vs_incident",
                     rq1_table(normal["episodes"], n)), ("rq1_headline", headline_table(normal["episodes"], grid, n)),
                     ("rq2_absorbed", absorbed_table(normal["incidents"], n))]:
        out[f"{name}_normal"] = (one_unit(df, lead), f"{kept_note(beh)} {out[name][1]}")
    for k in ("rq1_headline", "rq2_vs_no_retrain", "rq2_absorbed", "rq3_rootcause", "rq3_faithfulness", "rq4_runtime",
              "ablations", "construct_validity"):
        out[k] = (one_unit(out[k][0], lead), out[k][1])
    abl = out["ablations"][0]
    eff = nonzero_effects(abl)
    out["effects_nonzero"] = (eff, f"Every difference of the ablation table (ablation, sensitivity, {POST_HOC}) whose "
                                   f"95% interval excludes zero: {len(eff)} of {n_intervals(abl)} intervals computed "
                                   "(none selected; all exploratory, no multiplicity adjustment). IBM Console has no "
                                   "intervals (one bootstrap unit), so it never appears here.")
    mult = multiplicity_table(abl, out["rq2_vs_no_retrain"][0])
    out["multiplicity"] = (mult, "M6: per family, the number of computed 95% intervals (entity bootstrap; IBM Console "
                                 "has none) and how many exclude zero. No multiplicity adjustment anywhere: every "
                                 "interval is unadjusted and exploratory except the pre-specified C1 headline.")
    out["drift_none_vs_mixed"] = (drift_none_table(det, out["rq2_absorbed"][0], data["alarms"], lead),
                                  "M2: lead datasets without injected drift (none, the only condition with no "
                                  "simulation) beside the main condition (mixed), variant main. Detection columns "
                                  "as in detection.csv (paged_normal_share: share of normal windows paged; "
                                  "paged_before_end_share: share of in-scope incidents whose first page came before "
                                  "the incident ended); RQ2 counts on the fresh basis as in rq2_absorbed.csv; "
                                  f"no_retrain_median_alarm_share from alarm_behaviour.csv. {NOTES['unit']}")
    out["kswin_missing"] = (kswin_missing_table(data["episodes"], [grid["headline"]["variant"], "frozen"]),
                            "M7: share of drift and incident episodes (truth at decision) whose KSWIN flag is missing "
                            "(KSWIN had not yet run on enough windows), per method that saves a signature, frozen "
                            "variants, every unit (C8 counts-only included).")
    if any(study_kind(k, s) == POST_HOC for k, s in grid["studies"].items()):
        out["posthoc_thr50"] = (posthoc_table(grid, det, out["rq2_absorbed"][0], abl),
                                f"{POST_HOC.upper()}: internal review M4, declared after the grid-v1 results were seen. "
                                "Each post-hoc variant (role post hoc) beside its reference variant (role reference), "
                                "with M1's accounting: refits per trace (mean over entity x seed), fresh absorbed / "
                                "fresh caught by no_retrain / fresh suppressed (mean per seed), false pages per day "
                                "after change, paged share of normal time after change; *_diff: post hoc minus "
                                f"reference, paired over entities (ablation table). {NOTES['unit']}")
    for name, (df, caption) in out.items():
        write_table(df, tables_dir / name, caption, label, full_tex=name in COMPACT)
        for short, fn, cap in COMPACT.get(name, []):
            write_compact(fn(df), tables_dir / short, cap, name, label)
    made = []
    main_runs = det[det["variant"] == "main"]
    for metric, d, fname in [("false_pages_per_day_change", main_runs[main_runs["drift"] != "none"], "rq2_false_pages_change"),
                             ("event_f1_page", main_runs, "detection_event_f1"),
                             ("paged_normal_share_change", main_runs[main_runs["drift"] != "none"],
                              "rq2_paged_share_change"),
                             ("auc", rq1[rq1["drift"] != "none"], "rq1_auc")]:
        for variant, g in d.groupby("variant") if fname == "rq1_auc" else [("main", d)]:
            f = figures_dir / f"{fname}{'' if fname != 'rq1_auc' else '_' + variant}.pdf"
            if metric in g and bar_figure(g, metric, f, f"{metric} ({variant})", label):
                made.append(f.name)
    rt = out["rq4_runtime"][0]
    if bar_figure(rt.assign(method=rt["method"] + ("/" + rt["variant"] if rt["variant"].nunique() > 1 else "")),
                  "seconds_per_window",
                  figures_dir / "rq4_seconds_per_window.pdf", "seconds per window", label):
        made.append("rq4_seconds_per_window.pdf")
    missing = cov[~cov["status"].isin(["current"])]
    note = [label or "FINAL", f"runs used: {cov['status'].isin(use).sum()} rows of coverage.csv", "",
            "state of every run of the grid (coverage.csv):", cov.groupby(["study", "status"]).size().to_string(), "",
            "datasets without any finished run: " + ", ".join(sorted(set(datasets) - set(data["counts"]["dataset"]))),
            "figures: " + ", ".join(made)]
    (tables_dir.parent / "README.txt").write_text("\n".join(note) + "\n")
    print("\n".join(note))
    print(f"not current: {len(missing)} of {len(cov)} grid runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
