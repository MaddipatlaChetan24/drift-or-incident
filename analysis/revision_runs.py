"""The four reruns asked for in the external review (2026-12-14), run by scripts/run_revision.py --grid into
results/revision/, against the matching runs of the main grid. Lead datasets, mixed drift, five seeds.

    PYTHONPATH=. .venv/bin/python -m analysis.revision_runs [--jobs 8 --n-boot 2000]

Writes analysis/tables/revision_runs_rq1.csv and revision_runs_rq2.csv.
  rq1: AUC of ADIG and RawSig (frozen detector, no change alignment) and their paired difference, with the same
       entity bootstrap as the headline (seeds averaged; entities with too small a gate pool left out, C8), for
         reference        frozen-noalign (the paper's headline runs)
         groupfolds       both gates tuned with folds grouped by calibration period (Major 5)
         thin4            thresholds over every 4th window, both gates (Major 2)
         rawsig4          ADIG as in the headline against RawSig fed mean, sd, min and max (Major 8)
         w8               IBM Console with 8-row windows at stride 2 (Major 14)
  rq2: false pages per day after a change, paged share after a change, event F1 and alarm share of no_retrain and
       ADIG, ADIG minus no_retrain paired over entities, and absorbed/lost/gained counts, for main, thin4, w8 (each
       against no_retrain of the same variant) and groupfolds (against no_retrain main: grouping touches only ADIG).
"""
import argparse
import glob
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from analysis import make_all as A

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/tables"
LEAD, DETS = ("exathlon", "ibmconsole"), ("iforest", "conv_ae")
RQ1 = {"reference": ("frozen-noalign", "frozen-noalign"), "groupfolds": ("frozen-noalign-groupfolds",) * 2,
       "thin4": ("frozen-noalign-thin4",) * 2, "rawsig4": ("frozen-noalign", "frozen-noalign-rawsig4"),
       "w8": ("frozen-noalign-w8",) * 2}
RQ2 = {"reference": ("main", "main"), "groupfolds": ("main-groupfolds", "main"), "thin4": ("main-thin4",) * 2,
       "w8": ("main-w8",) * 2}  # (adig variant, no_retrain variant)


def paths() -> list[str]:
    ref = [p for d in LEAD for m, v in (("adig", "frozen-noalign"), ("rawsig", "frozen-noalign"),
                                        ("adig", "main"), ("no_retrain", "main"))
           for p in glob.glob(str(ROOT / f"results/{d}/{m}/*/mixed-{v}/seed*"))]
    new = [str(Path(p).parent) for p in glob.glob(str(ROOT / "results/revision/*/*/*/*/seed*/COMPLETE"))]
    return sorted(p for p in ref + new if (Path(p) / "COMPLETE").exists())


def load(jobs: int) -> dict[str, pd.DataFrame]:
    by: dict[tuple, list] = {}
    for p in paths():
        q = Path(p).parts
        by.setdefault((q[-5], q[-1]), []).append(p)
    done = Parallel(n_jobs=jobs)(delayed(A._evaluate_many)(g) for g in by.values())
    parts: dict[str, list] = {}
    for t in (t for g in done for t in g):
        for k, v in t.items():
            parts.setdefault(k, []).append(v)
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


def rq1(ep: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    e = ep[~ep["counts_only"]]
    rows = []
    for name, (va, vb) in RQ1.items():
        for (d, det), g in e.groupby(["dataset", "detector"]):
            a, b = {"method": "adig", "variant": va}, {"method": "rawsig", "variant": vb}
            ga, gb = g[(g["method"] == "adig") & (g["variant"] == va)], g[(g["method"] == "rawsig") & (g["variant"] == vb)]
            if ga.empty or gb.empty:
                continue
            r = A.paired(g, a, b, A._episode_arrays, A._auc, n_boot)
            ra = A.paired(g, a, b, A._episode_arrays, A._auc, n_boot, side="a")
            rb = A.paired(g, a, b, A._episode_arrays, A._auc, n_boot, side="b")
            n = lambda x, t: float((x["truth"] == t).sum() / max(x["seed"].nunique(), 1))
            rows.append(dict(analysis=name, dataset=d, detector=det, **A.ci_cols("auc_adig", ra),
                             **A.ci_cols("auc_rawsig", rb), **A.ci_cols("auc_diff", r), n_entities=r["n_entities"],
                             scored_units=r["n_units"], drift_per_seed_adig=n(ga, "drift"),
                             incident_per_seed_adig=n(ga, "incident"),
                             undecided_share_adig=A._acc("undecided_share")([A._episode_arrays(ga)])))
    return pd.DataFrame(rows)


def rq2(t: dict[str, pd.DataFrame], n_boot: int) -> pd.DataFrame:
    rows = []
    for name, (va, vr) in RQ2.items():
        pick = lambda df: pd.concat([df[(df["method"] == "adig") & (df["variant"] == va)],
                                     df[(df["method"] == "no_retrain") & (df["variant"] == vr)]]).assign(variant="main")
        c, inc, al = pick(t["counts"]), pick(t["incidents"]), pick(t["alarms"])
        if c.empty or c["method"].nunique() < 2:
            continue
        det = A.detection_table(c, n_boot).set_index(["dataset", "detector", "method"])
        vs = A.vs_no_retrain_table(c, n_boot).set_index(["dataset", "detector"])
        ab = A.absorbed_table(inc, n_boot).set_index(["dataset", "detector"])
        share = al.groupby(["dataset", "detector", "method"]).apply(lambda g: g["alarms"].sum() / g["windows"].sum())
        for (d, dt), _ in c.groupby(["dataset", "detector"]):
            row = dict(analysis=name, dataset=d, detector=dt)
            for m in ("no_retrain", "adig"):
                r = det.loc[(d, dt, m)]
                row |= {f"{m}_{k}": r[k] for k in ("false_pages_per_day_change", "paged_normal_share_change",
                                                    "event_f1_page", "page_recall")}
                row[f"{m}_alarm_share"] = float(share.loc[(d, dt, m)])
            v = vs.loc[(d, dt)]
            row |= {k: v[k] for k in v.index if k.startswith(("false_pages_per_day_change_diff",
                                                                "paged_normal_share_change_diff"))}
            a = ab.loc[(d, dt)]
            row |= {k: a[k] for k in ("fresh_caught_by_no_retrain_per_seed", "absorbed_fresh_per_seed",
                                      "suppressed_fresh_per_seed", "lost_fresh_per_seed", "gained_fresh_per_seed")}
            rows.append(row)
    return pd.DataFrame(rows)


def no_ci_one_unit(df: pd.DataFrame) -> pd.DataFrame:
    """IBM data centres share their labels: one bootstrap unit, so no interval (as in the paper)."""
    one = df["dataset"].isin(A.ONE_UNIT)
    df.loc[one, [c for c in df.columns if c.endswith(("_lo", "_hi"))]] = float("nan")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    A.JOBS = a.jobs
    t = load(a.jobs)
    r1, r2 = no_ci_one_unit(rq1(t["episodes"], a.n_boot)), no_ci_one_unit(rq2(t, a.n_boot))
    r1.to_csv(OUT / "revision_runs_rq1.csv", index=False)
    r2.to_csv(OUT / "revision_runs_rq2.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(r1.round(3).to_string(index=False))
        print(r2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
