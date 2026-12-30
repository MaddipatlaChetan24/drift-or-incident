"""Runs for the journal revision (Reviewer 2, 2026-12-30). The design below was fixed before any of these runs; the
margins were chosen from the alarm share of the never-retrained detector alone (seeds 0 and 1), not from any outcome.

    .venv/bin/python scripts/run_revision2.py RUN.yaml [--set key=value ...] [--force]
    .venv/bin/python scripts/run_revision2.py --grid [--workers 12 --mps-slots 3] [--dry-run]

Settings under `policy` that the hashed code does not know (kept in config.yaml, removed before the policy sees them):
  threshold_margin: k   Every threshold (calibration and each refit) becomes t + k * (t - median), with t the usual
                        order statistic and the median taken over the same scores. k = 0 is the paper's rule. Uses
                        calibration (or hold-out) scores only.
  gate_threshold: 0.5   The fitted gate calls drift above this value instead of max(0.5, highest pool incident).
`min_per_class` (5 in the paper) is an ordinary setting of the gate. Drift scenario `coupled`: scripts/coupled_drift.py.
Results: results/revision2/.
"""
from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import coupled_drift  # noqa: E402
from scripts import run_experiment as rx  # noqa: E402

KEYS = ("threshold_margin", "gate_threshold")
FILES = [Path(__file__).resolve(), Path(coupled_drift.__file__).resolve()]
_base_checksums = rx.code_checksums
FROZEN = {"stream.frozen": True, "policy.features": ["spread", "coherence", "persistence", "kswin"]}
OTHERS = ["every_alarm", "periodic", "kswin_raw", "k_window_page"]
GRID = []  # (drift, variant, methods, settings)
for k, name in ((0.5, "m05"), (1, "m1"), (2, "m2")):
    GRID += [("mixed", f"main-{name}", ["no_retrain", "adig"] + (OTHERS if k == 1 else []), {"policy.threshold_margin": k}),
             ("mixed", f"frozen-noalign-{name}", ["adig", "rawsig"], {**FROZEN, "policy.threshold_margin": k})]
for c in (3, 2):
    GRID += [("mixed", f"main-min{c}", ["adig"], {"policy.min_per_class": c}),
             ("mixed", f"frozen-noalign-min{c}", ["adig", "rawsig"], {**FROZEN, "policy.min_per_class": c})]
GRID += [("mixed", "main-min2-thr50", ["adig"], {"policy.min_per_class": 2, "policy.gate_threshold": 0.5}),
         ("coupled", "main", ["no_retrain", "adig"] + OTHERS, {}),
         ("coupled", "frozen-noalign", ["adig", "rawsig"], FROZEN),
         # added after a trial run showed no fitted gate at 5 episodes per class on Exathlon with the autoencoder
         ("coupled", "main-min2", ["adig"], {"policy.min_per_class": 2}),
         ("coupled", "frozen-noalign-min2", ["adig", "rawsig"], {**FROZEN, "policy.min_per_class": 2}),
         ("coupled", "main-m1", ["no_retrain", "adig"], {"policy.threshold_margin": 1}),
         ("coupled", "frozen-noalign-m1", ["adig", "rawsig"], {**FROZEN, "policy.threshold_margin": 1})]


def code_checksums() -> dict[str, str]:
    return {**_base_checksums(), **{str(f.relative_to(ROOT)): rx.sha256(f) for f in FILES}}


def patch(cfg: dict) -> None:
    s = {k: v for k, v in (cfg.get("policy") or {}).items() if k in KEYS}
    if s.get("threshold_margin"):
        from src import stream
        base, k = stream.conformal_threshold, float(s["threshold_margin"])

        def with_margin(scores, q):
            t = base(scores, q)
            return t + k * (t - float(np.median(scores)))

        stream.conformal_threshold = with_margin
    if "gate_threshold" in s:
        from src import gate
        fit = gate.Gate.fit

        def fit_fixed(self, *a, **kw):
            fit(self, *a, **kw)
            if self.path == "logistic":
                self.threshold = float(s["gate_threshold"])
            return self

        gate.Gate.fit = fit_fixed
    rx.METHODS = {name: (lambda c, cls=cls: cls({k: v for k, v in c.items() if k not in KEYS}))
                  for name, cls in rx.METHODS.items()}
    rx.code_checksums = code_checksums


def grid_jobs() -> list[dict]:
    base = rx.yaml.safe_load((ROOT / "configs/runs/example.yaml").read_text())
    jobs = []
    for drift, variant, methods, sets in GRID:
        for method in methods:
            for dataset in ("exathlon", "ibmconsole"):
                for detector in ("iforest", "conv_ae"):
                    for seed in range(5):
                        c = json.loads(json.dumps(base))
                        c.update(dataset=dataset, method=method, detector=detector, drift=drift, seed=seed,
                                 variant=variant, results_root="results/revision2")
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
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mps-slots", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    coupled_drift.install()
    if a.grid:
        from scripts import run_all as RA
        jobs = grid_jobs()  # a finished run with the same identity is skipped by rx.run itself
        if a.dry_run:
            print(len(jobs), "jobs")
            return
        failed = RA.run_jobs(jobs, a.workers, a.mps_slots, runner=[sys.executable, str(FILES[0])])
        print(f"{len(jobs) - len(failed)} ok, {len(failed)} failed")
        sys.exit(1 if failed else 0)
    cfg = rx.load_config(a.config, a.set)
    patch(cfg)
    loaders = import_module("src.loaders")
    rx.run(cfg, loaders.load_entity, loaders.list_entities, a.force)


if __name__ == "__main__":
    main()
