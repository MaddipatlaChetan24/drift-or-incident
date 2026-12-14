"""RQ3 with services ranked by MEAN instead of summed per-metric value (external review M17: a sum favours services
with more metrics). Same cases, detectors, seeds, windows and threshold as scripts/run_rcaeval.py; only the
service ranking changes, for the attributions and for the same-window z ranking alike. No deletion test.

    .venv/bin/python -I -m analysis.rcaeval_normalized [--jobs 8]

Writes analysis/tables/revision_rcaeval_normalized.csv: hit@1/@3 per system and detector, attribution and z,
summed (as in the paper, recomputed here) and mean ranking; plus chance as the mean of min(k, G)/G.
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts import run_rcaeval as RC
from src.loaders import load_entity

OUT = RC.ROOT / "analysis/tables/revision_rcaeval_normalized.csv"


def mean_rank(groups, a: np.ndarray) -> list[str]:
    size = np.bincount(groups.index, minlength=len(groups)).astype(float)
    total = groups.sum(a) / np.maximum(size, 1)
    ranked = [groups.names[i] for i in np.argsort(-total, kind="stable")]
    return [n.removeprefix("service:") for n in ranked if n.startswith("service:")]


def one(case, detector: str, seed: int, det_cfg: dict) -> dict:
    RC.torch.set_num_threads(1)
    e = load_entity("rcaeval", case.entity)
    true = e.rootcause["target"].iloc[0]
    out = dict(case=case.entity, system=case.system, detector=detector, seed=seed,
               n_services=len({s for s in e.services.values() if s == s}))
    for how, fn in (("sum", RC.rank), ("mean", mean_rank)):
        RC.rank = fn
        r = RC.score_case(e.series, e.services, pd.Timestamp(case.fault_start), detector, det_cfg, seed)
        for k in (1, 3):
            out[f"{how}_hit{k}"] = float(true in r["ranked"][:k])
            out[f"{how}_z_hit{k}"] = float(true in r.get("z_ranked", [])[:k])
    RC.rank = RC_RANK
    return out


RC_RANK = RC.rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    cases = RC.load_cases(["OB", "SS", "TT"])
    dcfg = RC.yaml.safe_load((RC.ROOT / "configs/detectors.yaml").read_text())
    cfg = {d: dcfg[d] | ({"device": "cpu"} if d == "conv_ae" else {}) for d in ("iforest", "conv_ae")}
    jobs = [(c, d, s) for c in cases.itertuples() for d in ("iforest", "conv_ae") for s in range(5)]
    rows = Parallel(n_jobs=a.jobs)(delayed(one)(c, d, s, cfg[d]) for c, d, s in jobs)
    df = pd.DataFrame(rows)
    case = df.groupby(["system", "detector", "case"]).mean(numeric_only=True).reset_index()  # seeds within a case
    cols = [c for c in case.columns if "hit" in c]
    res = pd.concat([case.groupby(["system", "detector"])[cols].mean().reset_index(),
                     case.groupby("detector")[cols].mean().reset_index().assign(system="all")])
    chance = case.groupby("system")["n_services"].apply(lambda g: float(np.mean(np.minimum(1, g) / g)))
    res["chance_hit1"] = res["system"].map(chance.to_dict() | {"all": float(np.mean(1 / case["n_services"]))})
    res.to_csv(OUT, index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
