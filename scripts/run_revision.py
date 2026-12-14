"""Revision runner (external review 2026-12-14): three settings the hashed code does not know, each fixed before any
of these runs was seen. Like scripts/run_variant.py it imports scripts/run_experiment.py unchanged and patches it in
this process only.

    .venv/bin/python scripts/run_revision.py RUN.yaml [--set key=value ...] [--force]
    .venv/bin/python scripts/run_revision.py --grid [--workers 8 --mps-slots 3] [--dry-run]

Settings (under `policy`, removed before the policy sees it; they stay in config.yaml and so in the config hash):
  tuning_groups: entity   The gate's tuning objective uses folds grouped by calibration period (this entity's own,
                          and one per pooled entity), stratified by class (StratifiedGroupKFold), instead of
                          StratifiedKFold in pool order (Major 5). A fold whose fitting part lacks a class is
                          skipped; its held-out episodes count as not accepted, as in src/adapt.py.
  threshold_thin: 4       Every threshold (calibration and each refit) is the same order statistic over every 4th
                          score only. Windows are 32 rows at stride 8, so these do not overlap where the scored
                          windows are contiguous (Major 2).
  rawsig_stats: 4         RawSig's per-metric value is the mean absolute z-shift of the window's mean, standard
                          deviation, minimum and maximum (the four statistics the Isolation Forest sees), each
                          standardized on the reference windows, instead of the mean alone (Major 8).

--grid runs the studies in REVISION below into results/revision/, plus IBM Console with 8-row windows at stride 2
(40 minutes, a new window every 10 minutes; Major 14), which needs no patch: every setting counted in windows
(decision delay, episode gap, change horizon, refit buffer) keeps its count, so its time span shrinks fourfold.
"""
from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_experiment as rx  # noqa: E402

KEYS = ("tuning_groups", "threshold_thin", "rawsig_stats")
THIS = Path(__file__).resolve()
_base_checksums = rx.code_checksums
LEAD = ["exathlon", "ibmconsole"]
REVISION = {  # variant: (methods, settings, datasets)
    "main-groupfolds": (["adig"], {"policy.tuning_groups": "entity"}, LEAD),
    "frozen-noalign-groupfolds": (["adig", "rawsig"], {"stream.frozen": True, "policy.tuning_groups": "entity",
                                             "policy.features": ["spread", "coherence", "persistence", "kswin"]}, LEAD),
    "main-thin4": (["no_retrain", "adig"], {"policy.threshold_thin": 4}, LEAD),
    "frozen-noalign-thin4": (["adig", "rawsig"], {"stream.frozen": True, "policy.threshold_thin": 4,
                                                  "policy.features": ["spread", "coherence", "persistence", "kswin"]},
                             LEAD),
    "frozen-noalign-rawsig4": (["rawsig"], {"stream.frozen": True, "policy.rawsig_stats": 4,
                                            "policy.features": ["spread", "coherence", "persistence", "kswin"]}, LEAD),
    "main-w8": (["no_retrain", "adig"], {"stream.window": 8, "stream.stride": 2}, ["ibmconsole"]),
    "frozen-noalign-w8": (["adig", "rawsig"], {"stream.window": 8, "stream.stride": 2, "stream.frozen": True,
                                               "policy.features": ["spread", "coherence", "persistence", "kswin"]},
                          ["ibmconsole"]),
}


def settings(cfg: dict) -> dict:
    return {k: v for k, v in ((cfg or {}).get("policy") or {}).items() if k in KEYS}


def code_checksums() -> dict[str, str]:
    return {**_base_checksums(), str(THIS.relative_to(ROOT)): rx.sha256(THIS)}


def patch_groups() -> None:
    from sklearn.model_selection import StratifiedGroupKFold
    from src import adapt
    sizes: list[int] = []
    replay, calibrate = adapt.ADIG._replay, adapt.ADIG.calibrate

    def replay_counted(self, *a, **k):
        out = replay(self, *a, **k)
        sizes.append(len(out["is_drift"]))
        return out

    def calibrate_counted(self, cal):
        sizes.clear()
        return calibrate(self, cal)

    class Grouped:
        def __init__(self, n_splits):
            self.n_splits = n_splits

        def split(self, X, y):
            groups = np.repeat(np.arange(len(sizes)), sizes)
            assert len(groups) == len(y), "episode groups do not match the tuning set"
            n = min(self.n_splits, len(np.unique(groups)))
            if n < 2:
                return
            for fit, held in StratifiedGroupKFold(n).split(X, y, groups):
                if len(np.unique(y[fit])) == 2:
                    yield fit, held

    adapt.ADIG._replay, adapt.ADIG.calibrate, adapt.StratifiedKFold = replay_counted, calibrate_counted, Grouped


def patch_thin(k: int) -> None:
    from src import stream
    base = stream.conformal_threshold
    stream.conformal_threshold = lambda scores, q: base(np.asarray(scores)[::k], q)


def patch_rawsig4() -> None:
    from src import signature
    E = signature.SignatureExtractor
    stats = lambda x: np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0)])
    set_reference, value = E._set_reference, E.value

    def set_reference4(self, obs):
        if self.cfg["signature_input"] == "raw":
            V = np.array([stats(o.x) for o in obs])
            sd = V.std(0)
            self.s_centre, self.s_scale = V.mean(0), np.where(sd > 1e-9, sd, 1.0)
        set_reference(self, obs)

    def value4(self, obs):
        if self.cfg["signature_input"] != "raw":
            return value(self, obs)
        z = np.abs(stats(obs.x) - self.s_centre) / self.s_scale
        return z.reshape(4, -1).mean(0)

    E._set_reference, E.value = set_reference4, value4


def patch(cfg: dict) -> None:
    s = settings(cfg)
    if s.get("tuning_groups") == "entity":
        patch_groups()
    if s.get("threshold_thin"):
        patch_thin(int(s["threshold_thin"]))
    if s.get("rawsig_stats") == 4:
        patch_rawsig4()
    rx.METHODS = {name: (lambda c, cls=cls: cls({k: v for k, v in c.items() if k not in KEYS}))
                  for name, cls in rx.METHODS.items()}
    rx.code_checksums = code_checksums
    original_run = rx._run

    def run_recorded(cfg, names, out, load_entity, provenance):
        original_run(cfg, names, out, load_entity, provenance)
        path = out / "manifest.json"
        m = json.loads(path.read_text())
        m["variant_patch"] = {"runner": str(THIS.relative_to(ROOT)), "sha256": rx.sha256(THIS), "settings": s,
                              "post_hoc": "external review 2026-12-14"}
        path.write_text(json.dumps(m, indent=1, default=str))

    rx._run = run_recorded


def grid_jobs() -> list[dict]:
    import yaml
    base = yaml.safe_load((ROOT / "configs/runs/example.yaml").read_text())
    jobs = []
    for variant, (methods, sets, datasets) in REVISION.items():
        for method in methods:
            for dataset in datasets:
                for detector in ("iforest", "conv_ae"):
                    for seed in range(5):
                        c = json.loads(json.dumps(base))
                        c.update(dataset=dataset, method=method, detector=detector, drift="mixed", seed=seed,
                                 variant=variant, results_root="results/revision")
                        for key, val in sets.items():
                            *parents, leaf = key.split(".")
                            node = c
                            for p in parents:
                                node = node.setdefault(p, {})
                            node[leaf] = val
                        jobs.append(c)
    return jobs


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mps-slots", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.grid:
        from scripts import run_all as RA
        jobs = grid_jobs()  # a finished run with the same identity is skipped by rx.run itself
        if a.dry_run:
            print(len(jobs), "jobs")
            return
        failed = RA.run_jobs(jobs, a.workers, a.mps_slots, runner=[sys.executable, str(THIS)])
        print(f"{len(jobs) - len(failed)} ok, {len(failed)} failed")
        sys.exit(1 if failed else 0)
    cfg = rx.load_config(a.config, a.set)
    if settings(cfg):
        patch(cfg)
    rx.run(cfg, import_module("src.loaders").load_entity, import_module("src.loaders").list_entities, a.force)


if __name__ == "__main__":
    main()
