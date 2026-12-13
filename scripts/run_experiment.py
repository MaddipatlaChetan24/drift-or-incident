"""Run one dataset x method x detector x seed and save it under

    results/{dataset}/{method}/{detector}/{drift}-{variant}/seed{n}/

    .venv/bin/python scripts/run_experiment.py configs/runs/example.yaml [--set key=value ...] [--force]

Example: --set method=periodic --set seed=3 --set policy.decision_delay=12

Files (all tables have an `entity` column): windows.parquet, episodes.parquet, decisions.parquet,
runtime.parquet, faithfulness.parquet, alerts.jsonl, config.yaml, manifest.json, and COMPLETE written last.
COMPLETE holds the hashes of the settings, the code and the input data. A finished run is skipped only if all
three still match; otherwise it is refused unless --force. A crash leaves FAILED.txt with the traceback.
"""
from __future__ import annotations

import os

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _v in THREAD_VARS:  # must be set before numpy and torch are imported
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import hashlib
import json
import platform
import re
import resource
import subprocess
import sys
import time
import traceback
from importlib import import_module, metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml

from src.adapt import GATES
from src.baselines import BASELINES
from src.detectors import make_detector
from src.interfaces import Entity
from src.stream import DOWNTIME, Stream, StreamConfig, TooShort, change_effect, horizon_of, overlaps

METHODS = {**BASELINES, **GATES}
PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "shap", "torch", "river")
TRUTH = {(True, True): "both", (True, False): "incident", (False, True): "drift", (False, False): "neither"}
REQUIRED = {"dataset", "method", "detector", "seed"}
DEFAULTS = dict(drift="none", variant="main", entities="all", threads=1, stream={}, policy={},
                detector_args={}, results_root="results")


# ---------- configuration ----------
def load_config(path: Path, overrides: list[str] = ()) -> dict:
    cfg = {**DEFAULTS, **yaml.safe_load(path.read_text())}
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return resolve(cfg)


def resolve(cfg: dict) -> dict:
    """Fill in every default, so the saved config alone defines the run."""
    cfg = {**DEFAULTS, **cfg}
    if missing := REQUIRED - set(cfg):
        raise ValueError(f"run config lacks {sorted(missing)}")
    if unknown := set(cfg) - REQUIRED - set(DEFAULTS):
        raise ValueError(f"unknown run settings: {sorted(unknown)}")
    if cfg["method"] not in METHODS:
        raise ValueError(f"unknown method {cfg['method']!r}; known: {sorted(METHODS)}")
    shared = yaml.safe_load((ROOT / "configs/detectors.yaml").read_text())
    ep = shared["episodes"]
    cfg["stream"] = dataclasses.asdict(StreamConfig(
        **{**{k: ep[k] for k in ("episode_gap", "decision_delay", "change_horizon")}, **(cfg["stream"] or {})}))
    cfg["policy"] = dict(cfg["policy"] or {})
    if cfg["method"] in GATES:
        cfg["policy"].setdefault("decision_delay", cfg["stream"]["decision_delay"])
        cfg["stream"]["decision_delay"] = cfg["policy"]["decision_delay"]
        cfg["policy"]["episode_gap"] = cfg["stream"]["episode_gap"]
    # Overrides on configs/detectors.yaml, e.g. --set detector_args.device=cpu for RQ4 timing (C7).
    cfg["detector_args"] = {**(shared[cfg["detector"]] or {}), **(cfg["detector_args"] or {})}
    cfg["drift_args"] = None if cfg["drift"] == "none" else drift_entry(cfg["drift"])
    return cfg


def drift_entry(name: str) -> dict:
    entries = yaml.safe_load((ROOT / "configs/drift.yaml").read_text())
    found = entries.get(name) or entries.get("scenarios", {}).get(name)
    if found is None:
        raise ValueError(f"no entry {name!r} in configs/drift.yaml")
    return found


def config_hash(cfg: dict) -> str:
    """Identity of the run: everything that can change its numbers (not where they are written)."""
    c = {k: v for k, v in cfg.items() if k != "results_root"}
    return digest_of(c)


def run_dir(cfg: dict) -> Path:
    parts = [cfg["dataset"], cfg["method"], cfg["detector"], f"{cfg['drift']}-{cfg['variant']}", f"seed{cfg['seed']}"]
    for p in parts:
        if not re.fullmatch(r"[\w.-]+", p):
            raise ValueError(f"{p!r} cannot be used in a path")
    return ROOT / cfg["results_root"] / Path(*parts)


# ---------- provenance ----------
def git_state() -> dict:
    def git(*args):
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    status = git("status", "--porcelain", "--", "src", "scripts", "configs")
    return {"hash": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def input_checksums(dataset: str, entities: list[str]) -> dict[str, str]:
    """Processed data files of this run."""
    base = ROOT / "data/processed" / dataset
    files = [p for p in base.glob("*.parquet") if p.is_file()]
    files += [p for p in base.glob("series.parquet/*.parquet") if p.stem in entities]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def code_checksums() -> dict[str, str]:
    """All code a run executes. src/metrics.py only reads finished results."""
    files = [p for p in (ROOT / "src").rglob("*.py") if p.name != "metrics.py"] + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def digest_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def hardware() -> dict:
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return dict(chip=chip or platform.processor(), cores=os.cpu_count(), os=platform.platform(),
                ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30))


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


# ---------- evaluation labels, joined only after the stream has finished ----------
def truth_class(incident: bool, drift: bool, downtime: bool) -> str:
    """A downtime (C12) is never drift: downtime, or incident+downtime."""
    if downtime:
        return "incident+downtime" if incident else "downtime"
    return TRUTH[incident, drift]


def join_truth(episodes: pd.DataFrame, entity: Entity, cfg: StreamConfig) -> pd.DataFrame:
    """truth: drift | incident | both | neither | downtime | incident+downtime. See `episodes` in
    configs/detectors.yaml. truth_drift counts changes other than downtimes; truth_downtime the downtimes."""
    effect = change_effect(entity.changes, horizon_of(entity, cfg))
    down = (entity.changes["change_type"] == DOWNTIME).to_numpy(bool)
    out = episodes.copy()
    def at_decision(a, b):
        on = overlaps(a, b, effect)
        return truth_class(overlaps(a, b, entity.labels).any(), (on & ~down).any(), (on & down).any())
    # What an observer could be judged on when the verdict was due; a long episode may meet other events later.
    early = [at_decision(a, b) for a, b in zip(out["start"], out["judged_end"])]
    out["truth_at_decision"] = pd.Series(early, dtype="str", index=out.index)
    inc, chg, dts = [], [], []
    for start, end in zip(out["start"], out["end"]):
        on = overlaps(start, end, effect)
        inc.append(entity.labels.loc[overlaps(start, end, entity.labels), "label_id"].astype(str).tolist())
        chg.append(entity.changes.loc[on & ~down, "change_id"].astype(str).tolist())
        dts.append(entity.changes.loc[on & down, "change_id"].astype(str).tolist())
    out["label_ids"], out["change_ids"], out["downtime_ids"] = inc, chg, dts
    for col, ids in (("truth_incident", inc), ("truth_drift", chg), ("truth_downtime", dts)):
        out[col] = np.array([bool(i) for i in ids], dtype=bool)
    out["truth"] = pd.Series([truth_class(*x) for x in zip(out["truth_incident"], out["truth_drift"],
                                                            out["truth_downtime"])], dtype="str", index=out.index)
    return out


# ---------- the run ----------
def run(cfg: dict, load_entity, list_entities, force: bool = False) -> Path:
    out = run_dir(cfg)
    known = list_entities(cfg["dataset"])
    names = known if cfg["entities"] == "all" else list(cfg["entities"])
    if bad := set(names) - set(known):
        raise ValueError(f"unknown entities: {sorted(bad)}")
    inputs, code = input_checksums(cfg["dataset"], names), code_checksums()
    identity = {"config": config_hash(cfg), "code": digest_of(code), "data": digest_of(inputs)}
    marker, saved = out / "COMPLETE", out / "config.yaml"
    if not force:
        old = {}
        if marker.exists():
            old = json.loads(marker.read_text())
        elif saved.exists():  # unfinished: only another configuration is worth protecting
            old = {**identity, "config": yaml.safe_load(saved.read_text())["config_hash"]}
        changed = [k for k in identity if old and old.get(k) != identity[k]]
        if changed:
            raise SystemExit(f"{out} was made with different {', '.join(changed)}: "
                             "set another `variant` or use --force")
        if marker.exists():
            print(f"complete, skipped: {out}")
            return out
    out.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    for f in out.iterdir():  # leftovers of an unfinished or replaced run
        f.unlink()
    saved.write_text(yaml.safe_dump({**cfg, "config_hash": identity["config"]}, sort_keys=False))
    try:
        _run(cfg, names, out, load_entity, {"identity": identity, "inputs": inputs, "code": code})
    except BaseException:
        (out / "FAILED.txt").write_text(traceback.format_exc())
        raise
    marker.write_text(json.dumps(identity) + "\n")
    print(f"done: {out}")
    return out


def _run(cfg: dict, names: list[str], out: Path, load_entity, provenance: dict) -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(cfg["threads"])
    scfg = StreamConfig(**cfg["stream"])
    tables = {k: [] for k in ("windows", "episodes", "decisions", "faithfulness", "runtime")}
    alerts, info, skipped, streams = [], {}, {}, {}
    # All detectors first: the gate pools the calibration periods of the whole dataset.
    for name in names:
        entity = load_entity(cfg["dataset"], name, drift=cfg["drift_args"], seed=cfg["seed"])
        try:
            streams[name] = Stream(entity, lambda: make_detector(cfg["detector"], cfg["detector_args"]), scfg,
                                   cfg["seed"])
        except TooShort as e:
            skipped[name] = str(e)
            print(f"skipped {e}")
    for name, stream in streams.items():
        policy = METHODS[cfg["method"]](dict(cfg["policy"]))
        r = stream.run(policy, list(streams.values()))
        r.episodes = join_truth(r.episodes, stream.entity, scfg)
        runtime = pd.DataFrame([{**r.runtime, "peak_rss_mb_process": peak_rss_mb()}])
        for k, df in [(k, getattr(r, k)) for k in ("windows", "episodes", "decisions", "faithfulness")] + [("runtime", runtime)]:
            df.insert(0, "entity", pd.Series([name] * len(df), dtype="str", index=df.index))
            tables[k].append(df)
        alerts += [{"entity": name, **a} for a in r.alerts]
        info[name] = r.info
    if not info:
        raise RuntimeError(f"no entity could be run: {skipped}")
    for k, dfs in tables.items():
        full = [d for d in dfs if len(d)]  # an empty frame would spoil the column types
        pd.concat(full or dfs[:1], ignore_index=True).to_parquet(out / f"{k}.parquet", index=False)
    (out / "alerts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in alerts))
    manifest = dict(
        config_hash=provenance["identity"]["config"], **provenance, git=git_state(), python=platform.python_version(),
        packages={p: metadata.version(p) for p in PACKAGES}, hardware=hardware(),
        device=cfg["detector_args"].get("device", "cpu"),
        threads={**{v: os.environ.get(v) for v in THREAD_VARS}, "torch": torch.get_num_threads()},
        seconds_total=time.perf_counter() - t0,
        peak_rss_mb=peak_rss_mb(), skipped=skipped, entities=info)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    ap.add_argument("--force", action="store_true", help="replace an existing run")
    a = ap.parse_args()
    loaders = import_module("src.loaders")
    run(load_config(a.config, a.set), loaders.load_entity, loaders.list_entities, a.force)


if __name__ == "__main__":
    main()
