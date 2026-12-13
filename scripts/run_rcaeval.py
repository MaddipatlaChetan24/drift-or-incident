"""RQ3 on RCAEval: does the first alarm's attribution name the faulty service? Scored case by case (C2).

    .venv/bin/python -I scripts/run_rcaeval.py [--systems OB SS TT] [--seeds 0 1 2 3 4]
        [--detectors iforest conv_ae zscore] [--results-root results]

Per case: rows before the fault start are the only training data (scaling, fit, threshold). The detector is fitted
on the early pre-fault windows, its threshold is the conformal 0.99 quantile of the last pre-fault windows (hold-out),
and the first window that ends at or after the fault start and scores above it is explained. Services are ranked by
summed attribution (src.attributions.Groups). Baseline `zscore`: services ranked by summed |window mean| of the
metrics scaled with pre-fault mean and std, on the SAME window (columns z_*), and on its own at the first window
lying wholly after the fault start (results/rcaeval/zscore/seed0; deterministic). No look-ahead: a case's result uses
rows up to the end of its scored window only; rows after it serve as truth at most.
Deletion test (S1), on each alarmed window: the top-k metrics by attribution, the top-k by same-window |z| and random
k-subsets are deleted (src.faithfulness.deletion_test, background replacement from the detector's own fit windows);
the drop is also given relative to (score - threshold), and `cleared` = score after deleting the top k <= threshold.
Output per run: {results_root}/rcaeval/{detector}/seed{n}/cases.parquet, deletion.parquet, config.yaml,
manifest.json and COMPLETE (written last: {"config", "code", "data"} digests; `is_complete` rechecks them);
{results_root}/rcaeval/summary.csv and deletion_summary.csv.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attributions import Groups  # noqa: E402
from src.detectors import make_detector  # noqa: E402
from src.faithfulness import _score_without, deletion_test  # noqa: E402
from src.loaders import PROCESSED, load_entity  # noqa: E402
from src.stream import conformal_threshold, prepare  # noqa: E402
from scripts.run_experiment import code_checksums, digest_of, input_checksums, sha256  # noqa: E402

RUN = dict(window=32, stride=4, holdout_frac=0.30, threshold_quantile=0.99)
DELETION = dict(k=[1, 3], n_random=20, n_background=10, replacement="background")
CASES = PROCESSED / "rcaeval/prepare_report.csv"


def windows(n_rows: int, fault_row: int, window: int, stride: int, holdout_frac: float):
    """Window start rows: (fit, holdout, post). Pre-fault windows end before the fault row; fit windows end before
    the first hold-out window starts; post windows end at or after the fault row."""
    starts = np.arange(0, n_rows - window + 1, stride)
    pre, post = starts[starts + window <= fault_row], starts[starts + window > fault_row]
    hold = pre[len(pre) - max(1, round(holdout_frac * len(pre))):]
    return pre[pre + window <= hold[0]], hold, post


def rank(groups: Groups, a: np.ndarray) -> list[str]:
    return groups.top_services(a, k=len(groups))


def hits(ranked: list[str], true: str) -> dict:
    return {"hit1": true in ranked[:1], "hit3": true in ranked[:3]}


def deletion(det, x: np.ndarray, att: np.ndarray, z: np.ndarray, background: np.ndarray, thr: float,
             rng_seed: list[int], cfg: dict = DELETION) -> list[dict]:
    """Rows per (ranking, k). Both rankings get the same random subsets (same rng seed), so drop_random is shared.
    cleared_random: share of those random k-subsets whose deletion brings the score to <= threshold (redrawn here in
    deletion_test's order from the same seed; the margin above the threshold of a first alarm is often small)."""
    rng, m = np.random.default_rng(rng_seed), x.shape[1]
    cleared_random = {k: float(np.mean([_score_without(det, x, rng.choice(m, k, replace=False), background) <= thr
                                        for _ in range(cfg["n_random"])])) for k in cfg["k"] if k < m}
    assert cfg["replacement"] == "background"  # cleared_random replays the background replacement only
    rows = []
    for ranking, a in (("attribution", att), ("zscore", z)):
        for r in deletion_test(det, x, a, background, cfg["k"], cfg["n_random"], np.random.default_rng(rng_seed),
                               cfg["replacement"]):
            margin = r["score"] - thr
            rows.append(dict(ranking=ranking, **r, threshold=thr, rel_drop_top=r["drop_top"] / margin,
                             rel_drop_random=r["drop_random"] / margin,
                             cleared_random=cleared_random.get(r["k"], np.nan),
                             cleared=bool(r["score"] - r["drop_top"] <= thr) if r["drop_top"] == r["drop_top"] else None,
                             same_top_set=set(np.argsort(-att, kind="stable")[:r["k"]])
                             == set(np.argsort(-z, kind="stable")[:r["k"]])))
    return rows


def score_case(series: pd.DataFrame, services: dict, fault_start: pd.Timestamp, detector: str | None, det_cfg: dict,
               seed: int, run: dict = RUN, case_seed: list[int] | None = None) -> dict:
    """One case. `detector=None`: z-score baseline alone, at the first window wholly after the fault start.
    With `case_seed`, the alarmed window also gets the deletion test (key `deletion`)."""
    fault_row = int((series.index < fault_start).sum())
    X, metrics, _ = prepare(series, fault_row)  # causal: ffill, then pre-fault mean/std only
    groups = Groups(metrics, services)
    L = run["window"]
    fit, hold, post = windows(len(X), fault_row, L, run["stride"], run["holdout_frac"])
    W = lambda s: np.stack([X[i:i + L] for i in s])
    out = dict(n_fit=len(fit), n_holdout=len(hold), n_post=len(post), n_services=len(groups),
               monitored=sorted({services[m] for m in metrics if m in services}))
    if detector is None:
        s = post[post >= fault_row][0]
        ranked = rank(groups, np.abs(X[s:s + L].mean(0)))
        return out | dict(alarm=True, window_start=series.index[s], window_end=series.index[s + L - 1],
                          ranked=ranked)
    Wfit = W(fit)
    det = make_detector(detector, det_cfg).fit(Wfit, seed)
    thr = conformal_threshold(det.score(W(hold)), run["threshold_quantile"])
    out["threshold"] = thr
    for s in post:  # in time order; stop at the first alarm
        if det.score(W([s]))[0] > thr:
            att, zabs = det.attribute(W([s]))[0], np.abs(X[s:s + L].mean(0))
            out |= dict(alarm=True, window_start=series.index[s], window_end=series.index[s + L - 1],
                        ranked=rank(groups, att), z_ranked=rank(groups, zabs))
            if case_seed is not None:
                t0 = time.perf_counter()
                rng = np.random.default_rng(case_seed)
                bg = Wfit[rng.choice(len(Wfit), min(DELETION["n_background"], len(Wfit)), replace=False)]
                out["deletion"] = deletion(det, X[s:s + L], att, zabs, bg, thr, case_seed + [1])
                out["deletion_seconds"] = time.perf_counter() - t0
            return out
    return out | dict(alarm=False, window_start=pd.NaT, window_end=pd.NaT, ranked=[], z_ranked=[])


def run_cases(cases: pd.DataFrame, detector: str | None, det_cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, dels = [], []
    for c in cases.itertuples():
        e = load_entity("rcaeval", c.entity)
        t0 = time.perf_counter()
        r = score_case(e.series, e.services, pd.Timestamp(c.fault_start), detector, det_cfg, seed,
                       case_seed=None if detector is None else [seed, crc32(c.entity.encode())])
        r.setdefault("deletion_seconds", 0.0)
        r["seconds"] = time.perf_counter() - t0 - r["deletion_seconds"]  # detection + attribution, as before S1
        dels += [dict(case=c.entity, system=c.system, fault=c.fault, **d) for d in r.pop("deletion", [])]
        true = e.rootcause["target"].iloc[0]
        r |= hits(r["ranked"], true)
        if "z_ranked" in r:
            r |= {f"z_{k}": v for k, v in hits(r["z_ranked"], true).items()}
        rows.append(dict(case=c.entity, system=c.system, fault=c.fault, true_service=true, fault_start=c.fault_start,
                         true_monitored=true in r["monitored"], **r))
    return pd.DataFrame(rows), pd.DataFrame(dels)


def identity(cfg: dict, cases: pd.DataFrame) -> tuple[dict, dict]:
    """(digests for COMPLETE, file checksums for manifest.json): configuration, code (src/ + this script), data."""
    code = code_checksums() | {str(Path(__file__).resolve().relative_to(ROOT)): sha256(Path(__file__).resolve())}
    data = input_checksums("rcaeval", list(cases["entity"])) | {str(CASES.relative_to(ROOT)): sha256(CASES)}
    return {"config": digest_of(cfg), "code": digest_of(code), "data": digest_of(data)}, {"code": code, "data": data}


def run_config(systems: list[str], detector: str, det_cfg: dict, seed: int) -> dict:
    """Everything that can change a run's numbers."""
    return dict(dataset="rcaeval", systems=sorted(systems), detector=detector, detector_args=det_cfg, seed=seed,
                run=RUN, deletion=None if detector == "zscore" else DELETION, torch_threads=1)


def is_complete(run_dir: Path) -> bool:
    """True when run_dir/COMPLETE matches its manifest's configuration and today's code and data."""
    marker, manifest = run_dir / "COMPLETE", run_dir / "manifest.json"
    if not (marker.exists() and manifest.exists()):
        return False
    cfg = json.loads(manifest.read_text())["config"]
    cases = load_cases(cfg["systems"])
    return json.loads(marker.read_text()) == identity(cfg, cases)[0]


def load_cases(systems: list[str]) -> pd.DataFrame:
    cases = pd.read_csv(CASES, parse_dates=["fault_start"])
    return cases[cases.kept & cases.system.isin(systems)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", default=["OB", "SS", "TT"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--detectors", nargs="+", default=["iforest", "conv_ae", "zscore"],
                   help="zscore is deterministic and runs once, as seed 0")
    p.add_argument("--results-root", default="results")
    p.add_argument("--force", action="store_true", help="rerun runs that are already complete")
    a = p.parse_args()
    torch.set_num_threads(1)  # one core: other jobs share the machine
    out_root = ROOT / a.results_root / "rcaeval"
    cases = load_cases(a.systems)
    dcfg = yaml.safe_load((ROOT / "configs/detectors.yaml").read_text())
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                                text=True).stdout.strip())
    jobs = [(d, s, dcfg[d] | ({"device": "cpu"} if d == "conv_ae" else {}))
            for d in a.detectors if d != "zscore" for s in a.seeds]
    if "zscore" in a.detectors:
        jobs.append(("zscore", 0, {}))
    for d, seed, det_cfg in jobs:
        out = out_root / d / f"seed{seed}"
        cfg = run_config(a.systems, d, det_cfg, seed)
        ident, files = identity(cfg, cases)
        if not a.force and is_complete(out) and json.loads((out / "COMPLETE").read_text()) == ident:
            print(f"complete, skipped: {out}")
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "COMPLETE").unlink(missing_ok=True)
        t0 = time.perf_counter()
        df, dels = run_cases(cases, None if d == "zscore" else d, det_cfg, seed)
        wall = round(time.perf_counter() - t0, 1)
        df.to_parquet(out / "cases.parquet", index=False)
        if d == "zscore":
            (out / "deletion.parquet").unlink(missing_ok=True)
        else:
            dels.to_parquet(out / "deletion.parquet", index=False)
        (out / "config.yaml").write_text(yaml.safe_dump(cfg | dict(
            git_commit=commit, git_dirty=dirty, n_cases=len(df), wall_seconds=wall), sort_keys=False))
        (out / "manifest.json").write_text(json.dumps(dict(
            config=cfg, identity=ident, **files, git_commit=commit, git_dirty=dirty, n_cases=len(df),
            wall_seconds=wall), indent=1, default=str) + "\n")
        (out / "COMPLETE").write_text(json.dumps(ident) + "\n")  # last: the run is finished
        print(f"{d} seed{seed}: {len(df)} cases, {wall:.0f} s", flush=True)
    summarise(out_root)


def summarise(out_root: Path):
    frames = [pd.read_parquet(f).assign(method=f.parts[-3], seed=int(f.parts[-2][4:]))
              for f in sorted(out_root.glob("*/seed*/cases.parquet"))]
    df = pd.concat(frames)
    cols = ["hit1", "hit3", "alarm"] + [c for c in ("z_hit1", "z_hit3") if c in df]
    per_seed = df.groupby(["system", "method", "seed"])[cols + ["seconds"]].mean()
    s = per_seed.groupby(["system", "method"]).agg(["mean", "min", "max"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.insert(0, "cases", df.groupby(["system", "method", "seed"]).size().groupby(["system", "method"]).first())
    s.to_csv(out_root / "summary.csv")
    print(s.round(3).to_string())
    dels = [pd.read_parquet(f).assign(method=f.parts[-3], seed=int(f.parts[-2][4:]))
            for f in sorted(out_root.glob("*/seed*/deletion.parquet"))]
    if dels:  # mean over alarmed case-seed pairs; descriptive only, intervals belong to analysis/make_all.py
        d = pd.concat(dels)
        d["cleared"] = d["cleared"].astype(float)
        t = d.groupby(["system", "method", "ranking", "k"]).agg(
            n=("drop_top", "size"), drop_top=("drop_top", "mean"), drop_random=("drop_random", "mean"),
            rel_drop_top=("rel_drop_top", "median"), rel_drop_random=("rel_drop_random", "median"),
            cleared=("cleared", "mean"), cleared_random=("cleared_random", "mean"), share_beaten=("share_beaten", "mean"), same_top_set=("same_top_set", "mean"))
        t.to_csv(out_root / "deletion_summary.csv")
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()
