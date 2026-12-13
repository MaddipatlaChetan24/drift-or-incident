"""Post-hoc variant runner (internal review M4, decided after the grid-v1 results were seen).

    .venv/bin/python scripts/run_variant.py RUN.yaml [--set key=value ...] [--force]

Same as scripts/run_experiment.py, which it imports unchanged, plus one setting the hashed code does not know:

    policy.gate_threshold: 0.5   the logistic gate calls drift when p_drift > this value, instead of
                                 max(0.5, highest in-sample incident score) (src/gate.py). The rule path is
                                 untouched (it never calls drift). Every Gate fitted in the run uses it,
                                 including the cross-validated tuning objective of src/adapt.py.

Without that key this script behaves exactly like run_experiment.py. With it, the key stays in config.yaml (and
so in the config hash), this file joins the code checksums, and manifest.json gets a `variant_patch` entry.
"""
from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_experiment as rx
from src import gate

KEY = "gate_threshold"
THIS = Path(__file__).resolve()
_base_checksums = rx.code_checksums  # unpatched, so that code_checksums() is stable after patch()


def uses_variant(cfg: dict) -> bool:
    return KEY in ((cfg or {}).get("policy") or {})


def code_checksums() -> dict[str, str]:
    """The code of a variant run: run_experiment's files and this one."""
    return {**_base_checksums(), str(THIS.relative_to(ROOT)): rx.sha256(THIS)}


def patch(cfg: dict) -> None:
    """Install the variant into this process. Call only for a config with `policy.gate_threshold`."""
    threshold = float(cfg["policy"][KEY])
    fit = gate.Gate.fit

    def fit_fixed(self, *a, **k):
        fit(self, *a, **k)
        if self.path == "logistic":
            self.threshold = threshold
        return self

    gate.Gate.fit = fit_fixed
    # The policies reject unknown settings, so they get the policy without the variant key.
    rx.METHODS = {name: (lambda c, cls=cls: cls({k: v for k, v in c.items() if k != KEY}))
                  for name, cls in rx.METHODS.items()}
    original_run = rx._run
    rx.code_checksums = code_checksums

    def run_recorded(cfg, names, out, load_entity, provenance):
        original_run(cfg, names, out, load_entity, provenance)
        path = out / "manifest.json"
        m = json.loads(path.read_text())
        m["variant_patch"] = {"runner": str(THIS.relative_to(ROOT)), "sha256": rx.sha256(THIS),
                              "setting": f"policy.{KEY}", "value": threshold,
                              "effect": "logistic Gate.threshold set to this value after fitting",
                              "post_hoc": "internal review round 1 M4"}
        path.write_text(json.dumps(m, indent=1, default=str))

    rx._run = run_recorded


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    ap.add_argument("--force", action="store_true", help="replace an existing run")
    a = ap.parse_args()
    cfg = rx.load_config(a.config, a.set)
    if uses_variant(cfg):
        patch(cfg)
    loaders = import_module("src.loaders")
    rx.run(cfg, loaders.load_entity, loaders.list_entities, a.force)


if __name__ == "__main__":
    main()
