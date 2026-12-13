"""Run the grid of analysis/grid.yaml, one process per run, or project how long it will take.

    .venv/bin/python scripts/run_all.py run --shard exathlon --workers 4 --mps-slots 1 [--dry-run]
    .venv/bin/python scripts/run_all.py project --workers 4 --mps-slots 1 [--pilot results]

--shard takes dataset names (default: all); --study takes studies of the grid (default: the required ones).
Resumable: runs finished with the same configuration, code and data are skipped; failed ones are retried.
A failure is saved as results/_failures/{run}.json and the rest goes on; exit status 1 if any run failed.
A config with policy.gate_threshold (post-hoc study thr50) goes to scripts/run_variant.py instead.
At most --mps-slots runs whose detector device is "mps" are active at once, within --workers.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq
import yaml
from joblib import Parallel, delayed

from scripts import run_experiment as rx
from scripts import run_variant as rv

GRID = ROOT / "analysis/grid.yaml"
RUNNER = [sys.executable, str(ROOT / "scripts/run_experiment.py")]
VARIANT_RUNNER = [sys.executable, str(ROOT / "scripts/run_variant.py")]  # configs with policy.gate_threshold
ONE_THREAD = {v: "1" for v in rx.THREAD_VARS}


# ---------- the grid ----------
def load_grid(path: Path = GRID) -> dict:
    grid = yaml.safe_load(path.read_text())
    for name, study in grid["studies"].items():
        if study.get("set") and study["variant"] == "main":
            raise ValueError(f"study {name!r} changes settings, so it needs its own variant name")
    return grid


def expand(grid: dict, shards: list[str] | None = None, studies: list[str] | None = None,
           results_root: str | None = None) -> tuple[list[dict], list[str]]:
    """(run configs, problems). A run that several studies share appears once. A method or drift scenario that
    does not exist is a problem, not a crash, so that one missing piece does not stop the others."""
    if unknown := set(shards or []) - set(grid["datasets"]):
        raise ValueError(f"unknown shards {sorted(unknown)}; known: {sorted(grid['datasets'])}")
    base = yaml.safe_load((ROOT / grid["base"]).read_text())
    configs, problems = {}, {}
    for name in studies or grid["required"]:
        study = grid["studies"][name]
        # a study may narrow the grid (e.g. rq4_cputime: one dataset, drift scenario and seed)
        datasets = [d for d in shards or grid["datasets"] if d in study.get("datasets", grid["datasets"])]
        for method in study["methods"]:
            for dataset in datasets:
                for detector in study.get("detectors", grid["detectors"]):
                    for drift in study.get("drift", grid["drift"]):
                        for seed in study.get("seeds", grid["seeds"]):
                            c = json.loads(json.dumps(base))
                            c.update(dataset=dataset, method=method, detector=detector, drift=drift, seed=seed,
                                     variant=study["variant"])
                            if results_root:
                                c["results_root"] = results_root
                            for key, value in (study.get("set") or {}).items():
                                *parents, leaf = key.split(".")
                                node = c
                                for p in parents:
                                    node = node.setdefault(p, {})
                                node[leaf] = value
                            try:
                                r = rx.resolve(c)
                            except (ValueError, KeyError, FileNotFoundError) as e:
                                problems[f"{name}/{method}/{drift}: {e}"] = None
                                continue
                            configs.setdefault(rx.run_dir(r), c)
    return list(configs.values()), list(problems)


@lru_cache(maxsize=None)
def _digests(dataset: str, entities: tuple[str, ...], variant: bool = False) -> tuple[str, str]:
    code = rv.code_checksums() if variant else rx.code_checksums()
    return rx.digest_of(code), rx.digest_of(rx.input_checksums(dataset, list(entities)))


def is_complete(cfg: dict, list_entities) -> bool:
    """Finished with the same configuration, code and data (the rule of run_experiment.run)."""
    r = rx.resolve(cfg)
    marker = rx.run_dir(r) / "COMPLETE"
    if not marker.exists():
        return False
    names = list_entities(r["dataset"]) if r["entities"] == "all" else r["entities"]
    code, data = _digests(r["dataset"], tuple(names), rv.uses_variant(r))
    return json.loads(marker.read_text()) == {"config": rx.config_hash(r), "code": code, "data": data}


def uses_mps(cfg: dict) -> bool:
    return rx.resolve(cfg)["detector_args"].get("device") == "mps"


# ---------- running ----------
class Queue:
    """Hands out jobs so that at most `mps_slots` MPS jobs are active."""

    def __init__(self, jobs: list[dict], mps_slots: int, is_mps=uses_mps):
        self.pending = [(j, is_mps(j)) for j in jobs]
        self.free, self.cond = mps_slots, threading.Condition()
        if mps_slots < 1 and any(m for _, m in self.pending):
            raise ValueError("MPS jobs need --mps-slots of at least 1")

    def take(self):
        with self.cond:
            while self.pending:
                # MPS jobs first: they are the scarce resource.
                ready = [k for k, (_, mps) in enumerate(self.pending) if not mps or self.free > 0]
                if ready:
                    k = max(ready, key=lambda i: self.pending[i][1])
                    job, mps = self.pending.pop(k)
                    self.free -= mps
                    return job, mps
                self.cond.wait()
        return None

    def done(self, mps: bool) -> None:
        with self.cond:
            self.free += mps
            self.cond.notify_all()


def failure_file(cfg: dict) -> Path:
    out = rx.run_dir(rx.resolve(cfg))
    root = ROOT / cfg.get("results_root", rx.DEFAULTS["results_root"])
    return root / "_failures" / ("__".join(out.relative_to(root).parts) + ".json")


def run_one(cfg: dict, runner: list[str] = RUNNER) -> bool:
    """Run in a separate process, so a crash cannot take the others down and memory is measured per run."""
    record = failure_file(cfg)
    if rv.uses_variant(cfg) and runner == RUNNER:
        runner = VARIANT_RUNNER
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.yaml"
        path.write_text(yaml.safe_dump(cfg))
        t0 = time.time()
        p = subprocess.run([*runner, str(path)], capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, **ONE_THREAD})
    if p.returncode == 0:
        record.unlink(missing_ok=True)
        return True
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(dict(config=cfg, returncode=p.returncode, seconds=time.time() - t0,
                                      time=time.strftime("%Y-%m-%dT%H:%M:%S"), error=p.stderr[-4000:]), indent=1))
    return False


def run_jobs(jobs: list[dict], workers: int, mps_slots: int, runner: list[str] = RUNNER,
             is_mps=uses_mps) -> list[dict]:
    """Returns the jobs that failed."""
    queue, failed, t0, count = Queue(jobs, mps_slots, is_mps), [], time.time(), [0]

    def worker():
        while (item := queue.take()) is not None:
            job, mps = item
            try:
                ok = run_one(job, runner)
            finally:
                queue.done(mps)
            with queue.cond:
                count[0] += 1
                if not ok:
                    failed.append(job)
                spent = time.time() - t0
                print(f"[{count[0]}/{len(jobs)}] {'ok    ' if ok else 'FAILED'} "
                      f"{failure_file(job).stem}  {spent / 60:.1f} min, about "
                      f"{spent / count[0] * (len(jobs) - count[0]) / 60:.0f} left", flush=True)

    Parallel(n_jobs=workers, backend="threading")(delayed(worker)() for _ in range(workers))
    return failed


# ---------- timing projection ----------
ASSUMPTIONS = """Assumptions:
- Seconds are proportional to the number of windows (training + calibration + stream), at the rate measured
  for the same method and detector. Pilot runs are pooled: total seconds / total windows.
- A dataset without its own pilot uses the SLOWEST rate seen on any piloted dataset, marked "borrowed": cost
  also grows with the number of metrics, which is not modelled. No rate is invented for a method that has no pilot.
- Retraining is as frequent per window as in the pilot.
- A run costs the same with other runs beside it. If the pilot ran alone, the grid will be slower.
- Every run also pays the start-up time given by --startup (interpreter and imports), an assumption.
- Wall time: longest job first onto free workers, at most --mps-slots MPS jobs at once, no shared machine."""


def pilot_rates(results: Path) -> pd.DataFrame:
    """Seconds per window of every finished run: one row per (method, detector, dataset)."""
    rows = []
    for marker in results.glob("*/*/*/*/seed*/COMPLETE"):
        m = json.loads((marker.parent / "manifest.json").read_text())
        dataset, method, detector, *_ = marker.parent.relative_to(results).parts
        windows = sum(e[k] for e in m["entities"].values()
                      for k in ("train_windows", "calibration_windows", "stream_windows"))
        rows.append(dict(method=method, detector=detector, dataset=dataset, seconds=m["seconds_total"],
                         windows=windows, device=m["device"]))
    if not rows:
        raise SystemExit(f"no finished pilot run under {results}")
    t = pd.DataFrame(rows).groupby(["method", "detector", "dataset"], as_index=False).agg(
        runs=("seconds", "size"), seconds=("seconds", "sum"), windows=("windows", "sum"),
        device=("device", lambda d: "+".join(sorted(set(d)))))
    t["seconds_per_window"] = t["seconds"] / t["windows"]
    return t


def count_windows(dataset: str, stream: dict, processed: Path) -> int | None:
    """Windows of all entities long enough to run, from the row counts alone; None if not prepared."""
    files = sorted((processed / dataset / "series.parquet").glob("*.parquet"))
    if not files:
        return None
    total = 0
    for f in files:
        n = pq.read_metadata(f).num_rows
        a, b = int(n * stream["train_frac"]), int(n * stream["cal_frac"])
        parts = [max(0, (rows - stream["window"]) // stream["stride"] + 1) if rows >= stream["window"] else 0
                 for rows in (a, b, n - a - b)]
        if parts[0] >= stream["min_fit"] and parts[1] >= stream["min_clean"] and parts[2]:
            total += sum(parts)
    return total


def makespan(seconds: list[tuple[float, bool]], workers: int, mps_slots: int) -> float:
    """Wall time when the longest jobs start first; (seconds, uses MPS)."""
    pending = sorted(seconds, reverse=True)
    running, now, mps = [], 0.0, 0
    while pending or running:
        started = False
        for k, (s, m) in enumerate(pending):
            if len(running) < workers and (not m or mps < mps_slots):
                heapq.heappush(running, (now + s, m))
                mps += m
                pending.pop(k)
                started = True
                break
        if not started:
            now, m = heapq.heappop(running)
            mps -= m
    return now


def project(configs: list[dict], rates: pd.DataFrame, processed: Path, startup: float) -> tuple[pd.DataFrame, list[str]]:
    """One row per (method, detector, dataset): runs, windows, rate, hours. Second: what cannot be projected."""
    rows, unknown, jobs = [], {}, {}
    for c in configs:
        jobs.setdefault((c["method"], c["detector"], c["dataset"]), []).append(rx.resolve(c))
    for (method, detector, dataset), cs in jobs.items():
        known = rates[(rates["method"] == method) & (rates["detector"] == detector)]
        windows = count_windows(dataset, cs[0]["stream"], processed)
        if windows is None:
            unknown[f"{dataset}: not prepared"] = None
            continue
        if known.empty:
            unknown[f"{method} + {detector}: no pilot run"] = None
            continue
        own = known[known["dataset"] == dataset]
        rate = (own if len(own) else known)["seconds_per_window"].max()
        device = cs[0]["detector_args"].get("device", "cpu")
        if device not in set(known["device"]):
            unknown[f"{detector}: piloted on {set(known['device'])}, grid uses {device}"] = None
        per_run = rate * windows + startup
        rows.append(dict(method=method, detector=detector, dataset=dataset, runs=len(cs), windows=windows,
                         seconds_per_window=rate, rate="own pilot" if len(own) else "borrowed", device=device,
                         seconds_per_run=per_run, cpu_hours=per_run * len(cs) / 3600))
    return pd.DataFrame(rows), list(unknown)


# ---------- command line ----------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "project"):
        p = sub.add_parser(name)
        p.add_argument("--shard", nargs="*", help="dataset names")
        p.add_argument("--study", nargs="*", help="studies of the grid")
        p.add_argument("--grid", type=Path, default=GRID)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--mps-slots", type=int, default=1)
        if name == "run":
            p.add_argument("--dry-run", action="store_true", help="list what would run")
        else:
            p.add_argument("--pilot", type=Path, default=ROOT / "results", help="folder with the pilot's results")
            p.add_argument("--startup", type=float, default=10.0, help="seconds per run before any work")
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    configs, problems = expand(load_grid(a.grid), a.shard, a.study)
    for p in problems:
        print("cannot run:", p, file=sys.stderr)

    if a.command == "project":
        table, unknown = project(configs, pilot_rates(a.pilot), ROOT / "data/processed", a.startup)
        if len(table):
            print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
            jobs = [(r.seconds_per_run, r.device == "mps") for r in table.itertuples() for _ in range(r.runs)]
            print(f"\n{len(jobs)} of {len(configs)} runs projected: {table['cpu_hours'].sum():.1f} run-hours, "
                  f"{makespan(jobs, a.workers, a.mps_slots) / 3600:.1f} h of wall time with {a.workers} workers")
        for u in unknown:
            print("NOT PROJECTED:", u)
        print("\n" + ASSUMPTIONS)
        return 1 if unknown or problems else 0

    from src.loaders import list_entities
    todo = []
    for c in configs:
        try:
            finished = is_complete(c, list_entities)
        except FileNotFoundError:  # dataset not prepared: let the run fail and be recorded
            finished = False
        if not finished:
            todo.append(c)
    print(f"{len(configs)} runs, {len(configs) - len(todo)} complete, {len(todo)} to do")
    if a.dry_run:
        for c in todo:
            print(" ", failure_file(c).stem, "(mps)" if uses_mps(c) else "")
        return 1 if problems else 0
    failed = run_jobs(todo, a.workers, a.mps_slots)
    print(f"{len(todo) - len(failed)} finished, {len(failed)} failed"
          + (f"; see {rx.DEFAULTS['results_root']}/_failures/" if failed else ""))
    return 1 if failed or problems else 0


if __name__ == "__main__":
    sys.exit(main())
