"""Tables for the journal revision (Reviewer 2): main-grid runs against results/revision2 (scripts/run_revision2.py).
Lead datasets, five seeds.

    PYTHONPATH=. .venv/bin/python -m analysis.revision2 [--jobs 8 --n-boot 2000] [--partial]

Writes analysis/tables/:
  revision2_gate.csv         what the gate did, by minimum episodes per class and gate threshold: entity-seed units with a
                             fitted gate, episodes by verdict, refits, fresh incidents lost by reason
  revision2_fitted.csv       ADIG against no_retrain on the same units, split by whether ADIG's gate was fitted
  revision2_conditions.csv   per operating condition (threshold margin, drift scenario): alarm behaviour, pages and
                             incidents of no_retrain, ADIG and the other policies
  revision2_auc.csv          AUC of ADIG and RawSig under every condition (with the earlier reruns of results/revision),
                             with sample sizes, spread of a chance AUC at that size, sign-flip p and Holm-adjusted p
  revision2_pools.csv        labeled episodes per class in the gate pools (range over units)
  revision2_multiplicity.csv difference intervals computed here and how many exclude zero (repeated main-grid rows left out)
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis import make_all as A
from src import metrics as M

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/tables"
LEAD = ("exathlon", "ibmconsole")
KEYS = ["dataset", "detector"]
UNIT = ["seed", "entity"]
GATES = {"5 (paper)": ("mixed", "main"), "3": ("mixed", "main-min3"), "2": ("mixed", "main-min2"),
         "5, threshold 0.5": ("mixed", "main-thr50"), "2, threshold 0.5": ("mixed", "main-min2-thr50"),
         "5, coordinated": ("coupled", "main"), "2, coordinated": ("coupled", "main-min2")}
CONDITIONS = {"margin 0 (paper)": ("mixed", "main"), "margin 0.5": ("mixed", "main-m05"), "margin 1": ("mixed", "main-m1"),
              "margin 2": ("mixed", "main-m2"), "coordinated, margin 0": ("coupled", "main"),
              "coordinated, margin 1": ("coupled", "main-m1")}
AUCS = {"paper": ("mixed", "frozen-noalign"), "folds grouped by entity": ("mixed", "frozen-noalign-groupfolds"),
        "non-overlapping threshold": ("mixed", "frozen-noalign-thin4"),
        "four-statistic RawSig": ("mixed", "frozen-noalign", "frozen-noalign-rawsig4"),
        "margin 0.5": ("mixed", "frozen-noalign-m05"),
        "margin 1": ("mixed", "frozen-noalign-m1"), "margin 2": ("mixed", "frozen-noalign-m2"),
        "minimum 3": ("mixed", "frozen-noalign-min3"), "minimum 2": ("mixed", "frozen-noalign-min2"),
        "coordinated": ("coupled", "frozen-noalign"), "coordinated, margin 1": ("coupled", "frozen-noalign-m1"),
        "coordinated, minimum 2": ("coupled", "frozen-noalign-min2")}
METHODS = ("no_retrain", "adig", "every_alarm", "periodic", "kswin_raw", "k_window_page")


def paths() -> list[str]:
    ref = [p for d in LEAD for m, v in [("rawsig", "frozen-noalign"), ("adig", "frozen-noalign"), ("adig", "main-thr50"),
                                        ("adig", "thr50")] + [(m, "main") for m in METHODS]
           for p in glob.glob(str(ROOT / f"results/{d}/{m}/*/mixed-{v}/seed*"))]
    new = glob.glob(str(ROOT / "results/revision2/*/*/*/*/seed*"))
    new += [p for v in ("groupfolds", "thin4", "rawsig4")
            for p in glob.glob(str(ROOT / f"results/revision/*/*/*/mixed-frozen-noalign-{v}/seed*"))]
    return sorted(p for p in ref + new if (Path(p) / "COMPLETE").exists())


def evaluate(group: list[str]) -> list[dict[str, pd.DataFrame]]:
    from scripts import coupled_drift
    coupled_drift.install()     # the evaluator rebuilds the injected changes
    A.load_entity = __import__("src.loaders", fromlist=["load_entity"]).load_entity
    return A._evaluate_many(group)


def load(jobs: int) -> dict[str, pd.DataFrame]:
    by: dict[tuple, list] = {}
    for p in paths():
        q = Path(p).parts
        by.setdefault((q[-5], q[-2].split("-")[0], q[-1]), []).append(p)
    parts: dict[str, list] = {}
    for t in (t for g in Parallel(n_jobs=jobs)(delayed(evaluate)(g) for g in by.values()) for t in g):
        for k, v in t.items():
            parts.setdefault(k, []).append(v)
    out = {k: pd.concat(v, ignore_index=True) for k, v in parts.items() if any(len(x) for x in v)}
    for df in out.values():
        df["variant"] = df["variant"].replace({"thr50": "main-thr50"})
    bad = out["checks"][[c for c in out["checks"] if c.endswith("mismatch")]].to_numpy().sum()
    assert bad == 0, f"{bad} episodes whose truth cannot be rebuilt"
    return out


def pick(df, drift, variant, method=None):
    df = df[(df["drift"] == drift) & (df["variant"] == variant)]
    return df if method is None else df[df["method"] == method]


def compared(t, drift, variant, method, ref_variant) -> pd.DataFrame:
    """Incident by incident, a method against no_retrain on the same data and threshold rule."""
    m, r = pick(t["incidents"], drift, variant, method), pick(t["incidents"], drift, ref_variant, "no_retrain")
    ref = {k: g for k, g in r.groupby(KEYS + UNIT)}
    rows = [M.compare_incidents(g, ref[k]).assign(**dict(zip(KEYS + UNIT, k))) for k, g in m.groupby(KEYS + UNIT) if k in ref]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def lost(c: pd.DataFrame, seeds: int) -> dict:
    fresh = c["newly_caught"].astype(bool)
    n = lambda x: float((fresh & x).sum()) / seeds
    sup = n(c["outcome"] == "suppressed")
    return dict(fresh_caught=n(True), absorbed=n(c["absorbed"]), suppressed=sup, lost=n(c["lost"]),
                other_lost=n(c["lost"]) - n(c["absorbed"]) - sup)


def fitted_units(t, drift, variant) -> pd.DataFrame:
    e = pick(t["episodes"], drift, variant, "adig")
    return e.groupby(KEYS + UNIT)["counts_only"].first().rename("unfitted").reset_index()


def gate_table(t) -> pd.DataFrame:
    rows = []
    for name, (drift, variant) in GATES.items():
        e = pick(t["episodes"], drift, variant, "adig")
        if e.empty:
            continue
        u, c = fitted_units(t, drift, variant), compared(t, drift, variant, "adig", "main")
        refits = pick(t["counts"], drift, variant, "adig")
        for (d, det), g in e.groupby(KEYS):
            s = g["seed"].nunique()
            uu = u[(u["dataset"] == d) & (u["detector"] == det)]
            fit = g[~g["counts_only"].astype(bool)]
            v = lambda x, truth, verdict: float(((x["truth"] == truth) & (x["verdict"] == verdict)).sum()) / s
            r = refits[(refits["dataset"] == d) & (refits["detector"] == det)]
            rows.append(dict(
                minimum=name, dataset=d, detector=det, seeds=s, units=len(uu), units_unfitted=int(uu["unfitted"].sum()),
                units_fitted=int((~uu["unfitted"].astype(bool)).sum()), refits_per_unit=float(r["refits"].mean()),
                undecided=float((g["verdict"] == "undecided").sum()) / s, episodes=float((g["status"] != "no_episode").sum()) / s,
                drift_judged_drift=v(fit, "drift", "drift"), drift_fitted=float((fit["truth"] == "drift").sum()) / s,
                incident_judged_drift=v(fit, "incident", "drift"), incident_fitted=float((fit["truth"] == "incident").sum()) / s,
                **lost(c[(c["dataset"] == d) & (c["detector"] == det)], s)))
    return pd.DataFrame(rows)


def diff_vs_ref(counts, metric, n_boot) -> dict:
    r = A.paired(counts, {"method": "adig"}, {"method": "no_retrain"}, A.count_vector, A.sum_stat(A.COUNT_METRICS[metric]), n_boot)
    return A.ci_cols(f"{metric}_diff", r) | {"n_entities": r["n_entities"]}


PAGES = ("false_pages_per_day_change", "paged_normal_share_change", "event_f1_page")


def level(counts, metric) -> float:
    return A.seed_mean(A.per_entity(counts, A.count_vector)[2], A.sum_stat(A.COUNT_METRICS[metric]))(
        range(counts["entity"].nunique()))


def fitted_table(t, n_boot) -> pd.DataFrame:
    """ADIG's effect on the units where the gate could decide, and on the rest, against no_retrain on the same units."""
    rows = []
    for name in ("5 (paper)", "2", "2, threshold 0.5", "5, coordinated", "2, coordinated"):
        drift, variant = GATES[name]
        a = pick(t["counts"], drift, variant, "adig")
        if a.empty:
            continue
        both = pd.concat([a.assign(variant="x"), pick(t["counts"], drift, "main", "no_retrain").assign(variant="x")])
        both = both.merge(fitted_units(t, drift, variant), on=KEYS + UNIT)
        c = compared(t, drift, variant, "adig", "main").merge(fitted_units(t, drift, variant), on=KEYS + UNIT)
        for (d, det, unfit), g in both.groupby(KEYS + ["unfitted"]):
            s = a["seed"].nunique()
            ad = g[g["method"] == "adig"]
            row = dict(minimum=name, dataset=d, detector=det, gate="not fitted" if unfit else "fitted", units=len(ad),
                       refits_per_unit=float(ad["refits"].mean()))
            for m in PAGES:
                row |= {f"{x}_{m}": level(g[g["method"] == x], m) for x in ("no_retrain", "adig")} | diff_vs_ref(g, m, n_boot)
            rows.append(row | lost(c[(c["dataset"] == d) & (c["detector"] == det) & (c["unfitted"] == unfit)], s))
    return pd.DataFrame(rows)


def conditions_table(t, n_boot) -> pd.DataFrame:
    rows = []
    for name, (drift, variant) in CONDITIONS.items():
        counts, alarms = pick(t["counts"], drift, variant), pick(t["alarms"], drift, variant)
        base = alarms[alarms["method"] == "no_retrain"].assign(share=lambda x: x["alarms"] / x["windows"])
        for (d, det, m), g in counts.groupby(KEYS + ["method"]):
            b = base[(base["dataset"] == d) & (base["detector"] == det)]
            s = g["seed"].nunique()
            row = dict(condition=name, dataset=d, detector=det, method=m, seeds=s, units=len(b),
                       units_flooding=int((b["share"] > A.FLOOD_SHARE).sum()), units_silent=int((b["share"] == 0).sum()),
                       refits_per_unit=float(g["refits"].mean()), page_recall=level(g, "page_recall"),
                       **{x: level(g, x) for x in PAGES})
            if m != "no_retrain":
                c = compared(t, drift, variant, m, variant)
                row |= lost(c[(c["dataset"] == d) & (c["detector"] == det)], s)
                pair = pd.concat([g, counts[(counts["dataset"] == d) & (counts["detector"] == det) & (counts["method"] == "no_retrain")]])
                for x in PAGES:
                    r = A.paired(pair, {"method": m}, {"method": "no_retrain"}, A.count_vector, A.sum_stat(A.COUNT_METRICS[x]), n_boot)
                    row |= A.ci_cols(f"{x}_diff", r)
            rows.append(row)
    return pd.DataFrame(rows)


def holm(p: pd.Series) -> pd.Series:
    q = p.dropna().sort_values()
    return (q * np.arange(len(q), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def auc_table(t, n_boot) -> pd.DataFrame:
    rows = []
    for name, (drift, variant, *raw) in AUCS.items():
        e = pd.concat([pick(t["episodes"], drift, variant, "adig"), pick(t["episodes"], drift, raw[0] if raw else variant, "rawsig")])
        e["variant"] = variant
        for (d, det), g in e.groupby(KEYS):
            n_units = len(g[g["method"] == "adig"][UNIT].drop_duplicates())
            g = g[~g["counts_only"].astype(bool)]
            row = dict(condition=name, dataset=d, detector=det, units=n_units)
            if g["method"].nunique() < 2:
                rows.append(row | dict(units_fitted=0))
                continue
            a, b = {"method": "adig"}, {"method": "rawsig"}
            r = A.paired(g, a, b, A._episode_arrays, A._auc, n_boot)
            p = A.power_columns(g, "adig", "rawsig")
            nd, ni = (p[f"{c}_episodes_scored_per_seed"] * p["seeds"] for c in ("drift", "incident"))
            rows.append(row | dict(units_fitted=r["n_units"], drift_total=nd, incident_total=ni,
                                   # Mann-Whitney: sd of the AUC of a score without information, independent episodes
                                   chance_sd=float(np.sqrt((nd + ni + 1) / (12 * nd * ni))) if nd * ni else np.nan, drift_per_seed=p["drift_episodes_scored_per_seed"],
                                   incident_per_seed=p["incident_episodes_scored_per_seed"], seeds_auc=p["seeds_auc_defined"],
                                   **A.ci_cols("auc_adig", A.paired(g, a, b, A._episode_arrays, A._auc, n_boot, side="a")),
                                   **A.ci_cols("auc_rawsig", A.paired(g, a, b, A._episode_arrays, A._auc, n_boot, side="b")),
                                   **A.ci_cols("auc_diff", r), entities_auc=p["entities_auc_defined"],
                                   signflip_p=p["signflip_p"], signflip_min_p=p["signflip_min_p"]))
    df = pd.DataFrame(rows)
    one = df["dataset"].isin(A.ONE_UNIT)
    df.loc[one, ["signflip_p", "signflip_min_p"]] = np.nan
    df["signflip_p_holm"] = holm(df["signflip_p"])
    return df


def pools_table(_t=None) -> pd.DataFrame:
    rows = []
    for name, (drift, variant) in CONDITIONS.items():
        root = "results" if name == "margin 0 (paper)" else "results/revision2"
        for d in LEAD:
            for det in ("conv_ae", "iforest"):
                files = glob.glob(str(ROOT / f"{root}/{d}/adig/{det}/{drift}-{variant}/seed*/manifest.json"))
                g = [e["policy"]["gate"] for f in files for e in json.loads(Path(f).read_text())["entities"].values()]
                x = pd.DataFrame(g)[["calibration_drift_episodes", "calibration_incident_episodes"]]
                x.columns = ["drift", "incident"]
                rows.append(dict(condition=name, dataset=d, detector=det, units=len(x),
                                 **{f"{c}_{f}": getattr(x[c], f)() for c in x for f in ("min", "median", "max")}))
    return pd.DataFrame(rows)


def multiplicity(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in ("conditions", "fitted", "auc"):
        df = tables[name]
        df = df[~df.iloc[:, 0].isin(["margin 0 (paper)", "5 (paper)", "paper"])]
        cols = [c[:-3] for c in df if c.endswith("_diff_lo")]
        lo, hi = (np.concatenate([df[c + x].to_numpy(float) for c in cols]) for x in ("_lo", "_hi"))
        rows.append(dict(family=f"additional conditions: {name}", source=f"revision2_{name}.csv",
                         excluding_zero=int(((lo > 0) | (hi < 0)).sum()), intervals=int(np.isfinite(lo).sum())))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--partial", action="store_true", help="allow missing runs (code check only)")
    a = ap.parse_args()
    from scripts import run_revision2 as R
    missing = [j for j in R.grid_jobs() if not (ROOT / j["results_root"] / j["dataset"] / j["method"] / j["detector"]
                                                / f"{j['drift']}-{j['variant']}" / f"seed{j['seed']}" / "COMPLETE").exists()]
    if missing and not a.partial:
        raise SystemExit(f"{len(missing)} runs missing")
    t = load(a.jobs)
    jobs = {"gate": (gate_table, (t,)), "fitted": (fitted_table, (t, a.n_boot)),
            "conditions": (conditions_table, (t, a.n_boot)), "auc": (auc_table, (t, a.n_boot)),
            "pools": (pools_table, ())}
    done = Parallel(n_jobs=4)(delayed(f)(*args) for f, args in jobs.values())
    out = dict(zip(jobs, done))
    for df in out.values():
        one = df["dataset"].isin(A.ONE_UNIT)
        df.loc[one, [c for c in df.columns if c.endswith(("_lo", "_hi"))]] = np.nan
    out["multiplicity"] = multiplicity(out)
    for name, df in out.items():
        if a.partial:
            print(name, df.shape)
        else:
            df.to_csv(OUT / f"revision2_{name}.csv", index=False)
            print(f"\n== {name}\n" + df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
