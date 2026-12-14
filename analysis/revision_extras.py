"""Reanalyses of saved runs asked for in the external review (2026-12-14). No new runs, no fitting on test data.

    .venv/bin/python -I -m analysis.revision_extras [--jobs 8]

Writes analysis/tables/revision_*.csv:
  revision_single_feature.csv  headline episodes (frozen detector, mixed drift, units with a fitted gate): AUC of
                               ADIG, RawSig and of single-feature rankings whose direction is fixed in advance
                               (persistence: longer = drift; relative score: higher = incident; missing signature
                               features: more = drift), on the same scored episodes (M8, M10)
  revision_strata.csv          the same AUCs with drift episodes split by injected change type, persistence,
                               magnitude tertile and breadth, each against all incident episodes (M6)
  revision_construct.csv       Spearman correlation of spread with the injected share of metrics and of groups (M7)
  revision_nonpilot.csv        headline AUCs on Exathlon without the 7 pilot traces and seed 0 (M19)
  revision_paired.csv          incidents paired across no_retrain and each method, main variant: caught by both,
                               no_retrain only, method only, neither; any page and a page before the incident ended;
                               IBM Console also at platform level, an incident counting as caught if any centre paged
                               it (M12, M14)
  revision_false_start.csv     false pages per day after a change judged over the whole page (as in the paper) and
                               judged at the page's first window (M13)
AUCs pool episodes over entities and seeds within a dataset and detector (no seed averaging, no intervals): these
are exploratory checks, not tests.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from analysis import make_all as A
from src import metrics as M

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "analysis/tables"
LEAD, DETS = ("exathlon", "ibmconsole"), ("iforest", "conv_ae")
PILOT = {"trace_10_3_1000000_75", "trace_10_4_1000000_79", "trace_1_4_1000000_80", "trace_2_5_1000000_87",
         "trace_5_5_1000000_91", "trace_6_3_200000_76", "trace_8_3_200000_73"}  # analysis/pilot/tables/checks.csv
METHODS = ["adig", "kswin_raw", "adwin_raw", "shap_drift", "every_alarm", "periodic", "recalibrate_only",
           "k_alarms", "k_window_page", "periodic_masked", "kswin_masked"]
SIG = ["spread", "coherence", "persistence", "kswin"]


def config(path: Path) -> dict:
    return A.rx.yaml.safe_load((path / "config.yaml").read_text())


def services(dataset: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / f"data/processed/{dataset}/metrics.parquet", columns=["entity", "metric", "service"])


# ---------- headline episodes ----------
def headline_run(path: Path) -> pd.DataFrame:
    cfg, st = config(path), config(path)["stream"]
    gap, age = st["episode_gap"], st["decision_delay"]
    w_all = pd.read_parquet(path / "windows.parquet", columns=A.WINDOW_COLS)
    ep_all = pd.read_parquet(path / "episodes.parquet")
    man = json.loads((path / "manifest.json").read_text())
    svc = services(cfg["dataset"])
    rows = []
    for name, w in w_all.groupby("entity", sort=False):
        w = w.sort_values("idx").reset_index(drop=True)
        ep = ep_all[ep_all["entity"] == name].sort_values("onset").reset_index(drop=True)
        if ep.empty:
            continue
        labels, effect, down, _, changes = A._truth(cfg["dataset"], name, json.dumps(cfg["drift_args"]), cfg["seed"],
                                                    st["stride"], st["change_horizon"])
        sc = M.episode_scores(w, ep, age, gap)
        sc["truth"] = M.episode_truth(ep, labels, effect, down)
        sig = [json.loads(s) if isinstance(s, str) else {} for s in ep["signature"]]
        for k in SIG:
            sc[k] = [float(s.get(k, np.nan)) for s in sig]
        sc["missing"] = sc[SIG].isna().sum(1)
        rel = (w["score"] / w["threshold"]).to_numpy(float)
        sc["rel_score"] = [float(np.mean(rel[a:b + 1])) for a, b in zip(ep["onset"], sc["decision_idx"])]
        inj = changes[changes["source"] == "injected"].set_index("change_id")
        groups = svc[svc["entity"] == name].set_index("metric")["service"].fillna("_own")
        n_groups = groups.nunique() if len(groups) else np.nan
        meta = []
        for ids in ep["change_ids"]:
            ids = [i for i in (list(ids) if ids is not None else []) if i in inj.index]
            one = inj.loc[ids[0]] if len(ids) == 1 else None
            if one is None:
                meta.append({})
                continue
            ms = json.loads(one["metrics"]) if isinstance(one["metrics"], str) else list(one["metrics"])
            touched = {groups.get(m, f"_{m}") for m in ms}
            meta.append(dict(inj_type=one["change_type"], inj_persistence=one["persistence"],
                             inj_magnitude=float(one["magnitude"]), inj_breadth=str(one["breadth"]),
                             inj_share=float(one["share"]), inj_group_share=len(touched) / n_groups))
        sc = pd.concat([sc, pd.DataFrame(meta, index=sc.index)], axis=1)
        pool_small = A.pool_too_small(man, name)
        rows.append(sc.assign(dataset=cfg["dataset"], detector=cfg["detector"], method=cfg["method"],
                              seed=cfg["seed"], entity=name, counts_only=pool_small))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def headline_frame(jobs: int) -> pd.DataFrame:
    paths = [Path(p) for ds in LEAD for det in DETS for m in ("adig", "rawsig")
             for p in sorted(glob.glob(str(R / f"{ds}/{m}/{det}/mixed-frozen-noalign/seed*")))]
    return pd.concat(Parallel(n_jobs=jobs)(delayed(headline_run)(p) for p in paths), ignore_index=True)


def scored_pairs(h: pd.DataFrame) -> pd.DataFrame:
    """Episodes both gates scored on units with a fitted gate, truth drift or incident: one row per episode with
    p_drift of each gate and the shared features (taken from the RawSig run; persistence is the same in both)."""
    key = ["dataset", "detector", "seed", "entity", "onset"]
    ok = h[~h["counts_only"] & (h["status"] == "scored") & h["truth"].isin(["drift", "incident"])]
    a = ok[ok["method"] == "adig"][key + ["p_drift"]].rename(columns={"p_drift": "p_adig"})
    b = ok[ok["method"] == "rawsig"].rename(columns={"p_drift": "p_rawsig"})
    return a.merge(b, on=key)


def auc(score, positive) -> float:
    s = np.asarray(score, float)
    ok = np.isfinite(s)
    return M.auc(s[ok], np.asarray(positive, bool)[ok])


RANKERS = {"ADIG": lambda d: d["p_adig"], "RawSig": lambda d: d["p_rawsig"],
           "persistence only": lambda d: d["persistence"], "relative score only": lambda d: -d["rel_score"],
           "missing features only": lambda d: d["missing"]}


def single_feature(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, det), g in p.groupby(["dataset", "detector"]):
        y = g["truth"] == "drift"
        rows.append(dict(dataset=ds, detector=det, drift_episodes=int(y.sum()), incident_episodes=int((~y).sum()),
                         units=g[["seed", "entity"]].drop_duplicates().shape[0],
                         **{f"auc {k}": auc(f(g), y) for k, f in RANKERS.items()}))
    return pd.DataFrame(rows)


def strata(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, det), g in p.groupby(["dataset", "detector"]):
        inc, dr = g[g["truth"] == "incident"], g[(g["truth"] == "drift") & g["inj_type"].notna()]
        dr = dr.assign(inj_magnitude_tertile=pd.qcut(dr["inj_magnitude"], 3, labels=["low", "mid", "high"]))
        for col in ("inj_type", "inj_persistence", "inj_magnitude_tertile", "inj_breadth"):
            for level, s in dr.groupby(col, observed=True):
                x = pd.concat([s, inc])
                y = x["truth"] == "drift"
                rows.append(dict(dataset=ds, detector=det, stratum=col, level=str(level), drift_episodes=len(s),
                                 incident_episodes=len(inc), auc_adig=auc(x["p_adig"], y),
                                 auc_rawsig=auc(x["p_rawsig"], y)))
    return pd.DataFrame(rows)


def construct(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ok = h[(h["truth"] == "drift") & h["inj_share"].notna() & h["spread"].notna()]
    for (ds, det, m), g in ok.groupby(["dataset", "detector", "method"]):
        for x in ("inj_share", "inj_group_share"):
            r = spearmanr(g["spread"], g[x]).statistic if len(g) > 2 else np.nan
            rows.append(dict(dataset=ds, detector=det, gate=m, against=x, episodes=len(g), spearman=float(r)))
    return pd.DataFrame(rows)


def nonpilot(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset, g in (("all units", p), ("non-pilot traces, seeds 1-4", p[~p["entity"].isin(PILOT) & (p["seed"] != 0)])):
        for det, gg in g[g["dataset"] == "exathlon"].groupby("detector"):
            y = gg["truth"] == "drift"
            a, b = auc(gg["p_adig"], y), auc(gg["p_rawsig"], y)
            rows.append(dict(subset=subset, detector=det, entities=gg["entity"].nunique(),
                             units=gg[["seed", "entity"]].drop_duplicates().shape[0], drift_episodes=int(y.sum()),
                             incident_episodes=int((~y).sum()), auc_adig=a, auc_rawsig=b, diff=a - b))
    return pd.DataFrame(rows)


# ---------- incidents and pages, main variant ----------
def main_run(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg, st = config(path), config(path)["stream"]
    gap = st["episode_gap"]
    w_all = pd.read_parquet(path / "windows.parquet", columns=A.WINDOW_COLS)
    ep_all = pd.read_parquet(path / "episodes.parquet")
    inc_rows, page_rows = [], []
    key = dict(dataset=cfg["dataset"], detector=cfg["detector"], method=cfg["method"], seed=cfg["seed"])
    for name, w in w_all.groupby("entity", sort=False):
        w = w.sort_values("idx").reset_index(drop=True)
        ep = ep_all[ep_all["entity"] == name].sort_values("onset").reset_index(drop=True)
        labels, effect, down, _, _ = A._truth(cfg["dataset"], name, json.dumps(cfg["drift_args"]), cfg["seed"],
                                              st["stride"], st["change_horizon"])
        inc = M.incident_table(w, ep, labels, gap)
        dur = labels.assign(label_id=labels["label_id"].astype(str)).drop_duplicates("label_id").set_index("label_id")
        dur = (dur["end"].fillna(dur["start"]) - dur["start"]) / pd.Timedelta(minutes=1)
        inc["timely"] = inc["page_minutes"] <= inc["label_id"].map(dur).to_numpy(float)
        inc_rows.append(inc[["label_id", "paged", "timely"]].assign(**key, entity=name))
        Mx = M.overlap_matrix(w, labels).any(1)
        post = M.overlap_matrix(w, effect).any(1)
        pages = M.page_table(w, ep, labels, gap)
        c = M.entity_counts(w, ep, labels, effect, gap, down)
        first = pages["first"].to_numpy(int)
        in_post = post[first] if len(first) else np.array([], bool)
        page_rows.append(dict(**key, entity=name, days_change=c["days_change"],
                              false_whole=int((~pages["true"].to_numpy(bool) & in_post).sum()),
                              false_at_start=int((~Mx[first] & in_post).sum()) if len(first) else 0))
    return pd.concat(inc_rows, ignore_index=True), pd.DataFrame(page_rows)


def main_frames(jobs: int):
    paths = [Path(p) for ds in LEAD for det in DETS for m in ["no_retrain"] + METHODS
             for p in sorted(glob.glob(str(R / f"{ds}/{m}/{det}/mixed-main/seed*")))]
    res = Parallel(n_jobs=jobs)(delayed(main_run)(p) for p in paths)
    return pd.concat([r[0] for r in res], ignore_index=True), pd.concat([r[1] for r in res], ignore_index=True)


def paired(inc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    levels = [("entity", ["dataset", "detector", "seed", "entity", "label_id"])]
    levels.append(("platform", ["dataset", "detector", "seed", "label_id"]))
    for level, key in levels:
        d = inc if level == "entity" else inc[inc["dataset"] == "ibmconsole"]
        g = d.groupby(key + ["method"])[["paged", "timely"]].any().reset_index()
        ref = g[g["method"] == "no_retrain"].drop(columns="method")
        for m in METHODS:
            x = ref.merge(g[g["method"] == m].drop(columns="method"), on=key, suffixes=("_ref", "_m"))
            for (ds, det), xx in x.groupby(["dataset", "detector"]):
                n_seeds = xx["seed"].nunique()
                for what in ("paged", "timely"):
                    a, b = xx[f"{what}_ref"], xx[f"{what}_m"]
                    rows.append(dict(level=level, dataset=ds, detector=det, method=m, detection=what,
                                     both=(a & b).sum() / n_seeds, no_retrain_only=(a & ~b).sum() / n_seeds,
                                     method_only=(~a & b).sum() / n_seeds, neither=(~a & ~b).sum() / n_seeds))
    return pd.DataFrame(rows)


def false_start(pages: pd.DataFrame) -> pd.DataFrame:
    g = pages.groupby(["dataset", "detector", "method", "seed"])[["days_change", "false_whole", "false_at_start"]].sum()
    g = g.assign(per_day_whole=g["false_whole"] / g["days_change"], per_day_at_start=g["false_at_start"] / g["days_change"])
    return g.groupby(["dataset", "detector", "method"])[["per_day_whole", "per_day_at_start"]].mean().reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    h = headline_frame(a.jobs)
    p = scored_pairs(h)
    out = {"single_feature": single_feature(p), "strata": strata(p), "construct": construct(h),
           "nonpilot": nonpilot(p)}
    inc, pages = main_frames(a.jobs)
    out |= {"paired": paired(inc), "false_start": false_start(pages)}
    for k, v in out.items():
        v.to_csv(OUT / f"revision_{k}.csv", index=False)
        print(f"\n== {k}\n{v.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
