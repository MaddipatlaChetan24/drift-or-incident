"""Coordinated benign drift: metrics move together, along the co-variation seen in the entity's own training part.

  coupled_shift  every movable metric shifts along the first principal component of the standardized training data
                 (the strongest mover by `size` training sd, the others in proportion to their loading)
  rollout        the same per service, along each service's own first component, in stages: one service (canary),
                 a third of the services, then all, `stage_rows` apart

Placement, guards, logging and the split into calibration (temporary events) and stream are those of
src/drift_inject.py. A temporary rollout is rolled back everywhere at once. Never injects incidents.
"""
import json
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.drift_inject import CALIBRATION, TRAIN, _cycle, _envelope, _place
from src.interfaces import Entity


SCENARIOS = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/drift_coupled.yaml").read_text())


def loading(Z: np.ndarray) -> np.ndarray:
    """First principal direction, largest absolute entry 1, sign chosen so that most of its mass is positive."""
    v = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]
    v = v if v.sum() >= 0 else -v
    return v / np.abs(v).max()


def inject_coupled(entity: Entity, cfg: dict, seed: int, frozen_metrics=(), bounds=None) -> Entity:
    key = zlib.crc32(json.dumps([entity.dataset, entity.name, cfg], sort_keys=True).encode())
    rng = np.random.default_rng([seed, key])
    X = entity.series.astype("float64").copy()
    n = len(X)
    n_train, n_cal = int(TRAIN * n), int(CALIBRATION * n)
    train = X.iloc[:n_train].ffill().bfill()
    sd, mean = train.std(ddof=0), train.mean().abs()
    movable = [c for c in X.columns if c not in frozen_metrics and sd[c] > 1e-6 * max(1.0, mean[c])]
    Z = ((train[movable] - train[movable].mean()) / sd[movable]).to_numpy()
    pos = {m: i for i, m in enumerate(movable)}
    services: dict[str, list[str]] = {}
    for m in movable:
        services.setdefault(entity.services.get(m, m), []).append(m)
    whole = dict(zip(movable, loading(Z)))
    within = {m: v for ms in services.values() for m, v in zip(ms, loading(Z[:, [pos[m] for m in ms]]))}

    guard_before, guard_after = cfg["guard_before"], cfg["guard_after"]
    blocked = np.zeros(n, bool)
    for table in (entity.labels, entity.changes):
        for s, e in zip(table["start"], table["end"]):
            a, b = X.index.searchsorted([s, s if pd.isna(e) else e], side="left")
            blocked[max(0, a - guard_before): b + guard_before + 1] = True

    log, placement = [], {}
    for part, lo, hi in (("calibration", n_train, n_cal), ("streaming", n_cal, n)):
        c = {**cfg["common"], **cfg[part]}
        placement[part] = {"requested": c["events"], "placed": 0}
        plan = {k: _cycle(rng, c[k], c["events"]) for k in ("types", "persistence", "sign")}
        for kind, persistence, sign in zip(plan["types"], plan["persistence"], plan["sign"]):
            temporary = persistence == "temporary"
            ramp, gap = (int(rng.integers(*c[k], endpoint=True)) for k in ("ramp_rows", "stage_rows"))
            hold = int(rng.integers(*c["hold_rows"], endpoint=True))
            stages = 2 * gap if kind == "rollout" else 0
            length = stages + (2 * ramp + hold if temporary else ramp)
            after = guard_before if temporary else guard_after
            start = _place(rng, blocked, lo + guard_before, hi, length + after)
            if start is None:
                continue
            placement[part]["placed"] += 1
            blocked[max(0, start - guard_before): start + length + after] = True
            size, s = float(rng.uniform(*c["shift_sd"])), {"up": 1, "down": -1}[sign]
            order = [list(services)[i] for i in rng.permutation(len(services))]
            third = max(2, round(len(order) / 3))
            stage = {m: (0 if i < 1 else 1 if i < third else 2) if kind == "rollout" else 0
                     for i, g in enumerate(order) for m in services[g]}
            load = within if kind == "rollout" else whole
            for m in movable:
                late = stage[m] * gap
                w = _envelope(n, start + late, ramp, hold + stages - late if temporary else None)
                x = X[m].to_numpy()
                y = x + s * size * load[m] * sd[m] * w
                if bounds is not None and m in bounds.index:
                    b = bounds.loc[m].astype(float).fillna({"lower": -np.inf, "upper": np.inf})
                    y = np.where(w > 0, np.clip(y, min(b["lower"], np.nanmin(x)), max(b["upper"], np.nanmax(x))), x)
                X[m] = y
            log.append(dict(
                entity=entity.name, change_id=f"inj{len(log)}", start=X.index[start],
                end=X.index[min(start + length, n - 1)] if temporary else pd.NaT, change_type=kind, source="injected",
                part=part, row=start, ramp_rows=ramp, hold_rows=hold if temporary else 0, persistence=persistence,
                sign=sign, breadth="all", n_metrics=len(movable), share=len(movable) / len(X.columns),
                magnitude=size, metrics=json.dumps(movable)))
    changes = entity.changes.copy()
    if log:
        new = pd.DataFrame(log)
        new["end"] = pd.to_datetime(new["end"])
        changes = new if changes.empty else pd.concat([changes, new], ignore_index=True)
    changes.attrs["drift_placement"] = placement
    return replace(entity, series=X.astype("float32"), changes=changes)


def install() -> None:
    """Make the scenarios of configs/drift_coupled.yaml known; every other scenario is untouched."""
    from scripts import run_experiment as rx
    from src import loaders
    base = loaders.inject
    if getattr(base, "coupled", False):
        return

    def inject(entity, cfg, seed, exclude_types=(), frozen_metrics=(), bounds=None):
        if cfg.get("kind") == "coupled":
            return inject_coupled(entity, cfg, seed, frozen_metrics, bounds)
        return base(entity, cfg, seed, exclude_types=exclude_types, frozen_metrics=frozen_metrics, bounds=bounds)

    entry = rx.drift_entry
    rx.drift_entry = lambda name: SCENARIOS.get(name) or entry(name)
    inject.coupled = True
    loaders.inject = inject
