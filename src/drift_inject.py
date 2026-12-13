"""Injects benign drift into an entity, and logs each event in Entity.changes with source = "injected".

Types: level_shift (adds a multiple of the metric's training sd), scaling (multiplies), new_load (multiplies
upwards by one common factor, weighted per metric, with a long ramp). Incidents are never injected.

Placement, deterministic for (scenario, seed, entity):
  calibration part  temporary events only: a permanent one would leak into the whole stream
  streaming part    permanent or temporary events
The logged interval plus a guard never overlaps a labelled incident, a documented change or another event.
A PERMANENT event is kept clear of incidents for `guard_after` rows only; its shift then stays to the end of
the series, so it is still present during later incidents, as after a real deployment.
"""
import json
import logging
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd

from src.interfaces import Entity

TRAIN, CALIBRATION = 0.30, 0.40  # ends of the two parts, as in src/stream.py
COLUMNS = ["entity", "change_id", "start", "end", "change_type", "source"]


def inject(entity: Entity, cfg: dict, seed: int, exclude_types=(), frozen_metrics=(),
           bounds: pd.DataFrame | None = None) -> Entity:
    """`exclude_types` are never injected and `frozen_metrics` never moved, in either part.

    An event that finds no room is not placed: it is warned about and counted in
    changes.attrs["drift_placement"] = {part: {"requested": int, "placed": int}}.
    """
    key = zlib.crc32(json.dumps([entity.dataset, entity.name, cfg], sort_keys=True).encode())
    rng = np.random.default_rng([seed, key])
    X = entity.series.astype("float64").copy()
    n = len(X)
    n_train, n_cal = int(TRAIN * n), int(CALIBRATION * n)
    sd = X.iloc[:n_train].std(ddof=0)
    mean = X.iloc[:n_train].mean().abs()
    movable = [c for c in X.columns if c not in frozen_metrics and sd[c] > 1e-6 * max(1.0, mean[c])]  # constant metrics have no scale
    if not movable:
        raise ValueError(f"{entity.dataset}/{entity.name}: no metric may be moved")

    guard_before, guard_after = cfg["guard_before"], cfg["guard_after"]
    blocked = np.zeros(n, bool)
    for table in (entity.labels, entity.changes):
        for s, e in zip(table["start"], table["end"]):
            a, b = X.index.searchsorted([s, s if pd.isna(e) else e], side="left")
            blocked[max(0, a - guard_before): b + guard_before + 1] = True

    log, placement = [], {}
    for part, lo, hi in (("calibration", n_train, n_cal), ("streaming", n_cal, n)):
        c = {**cfg["common"], **cfg[part]}
        types = [t for t in c["types"] if t not in exclude_types]
        if not types:
            raise ValueError(f"{entity.dataset}: every {part} drift type of this scenario is excluded")
        placement[part] = {"requested": c["events"], "placed": 0}
        plan = {k: _cycle(rng, c[k], c["events"]) for k in ("breadth", "sign", "persistence")}
        plan["type"] = _cycle(rng, types, c["events"])
        for i in range(c["events"]):
            p = {k: v[i] for k, v in plan.items()}
            ramp = int(rng.integers(*c["new_load_ramp_rows" if p["type"] == "new_load" else "ramp_rows"], endpoint=True))
            temporary = p["persistence"] == "temporary"
            hold = int(rng.integers(*c["hold_rows"], endpoint=True)) if temporary else 0
            length = 2 * ramp + hold if temporary else ramp
            after = guard_before if temporary else guard_after
            start = _place(rng, blocked, lo + guard_before, hi, length + after)
            if start is None:
                logging.getLogger(__name__).warning(
                    "%s/%s seed %s: no room for a %s %s in the %s part (%d rows)", entity.dataset, entity.name, seed,
                    p["persistence"], p["type"], part, length + after)
                continue
            placement[part]["placed"] += 1
            blocked[max(0, start - guard_before): start + length + after] = True
            chosen = _choose(rng, p["breadth"], movable, entity.services)
            sign = {"up": 1, "down": -1}.get(p["sign"]) or int(rng.choice([-1, 1]))
            signs = np.full(len(chosen), sign)
            if p["type"] == "new_load":
                signs[:], p["sign"] = 1, "up"
            elif p["sign"] == "mixed":
                signs = rng.choice([-1, 1], len(chosen))
            w = _envelope(n, start, ramp, hold if temporary else None)
            magnitude = _apply(rng, X, chosen, signs, w, p["type"], sd, c, bounds)
            log.append(dict(
                entity=entity.name, change_id=f"inj{len(log)}", start=X.index[start],
                end=X.index[min(start + length, n - 1)] if temporary else pd.NaT,
                change_type=p["type"], source="injected", part=part, row=start, ramp_rows=ramp, hold_rows=hold,
                persistence=p["persistence"], sign=p["sign"], breadth=p["breadth"], n_metrics=len(chosen),
                share=len(chosen) / len(X.columns), magnitude=magnitude, metrics=json.dumps(chosen)))
    changes = entity.changes.copy()
    if log:
        new = pd.DataFrame(log)
        new["end"] = pd.to_datetime(new["end"])
        changes = new if changes.empty else pd.concat([changes, new], ignore_index=True)
    changes.attrs["drift_placement"] = placement
    return replace(entity, series=X.astype("float32"), changes=changes)


def _cycle(rng, options, k):
    """k values that use every option as evenly as possible, in random order."""
    options = list(options)
    out = []
    while len(out) < k:
        out += [options[i] for i in rng.permutation(len(options))]
    return out[:k]


def _place(rng, blocked, lo, hi, length):
    """A random start in [lo, hi - length) with `length` unblocked rows, or None."""
    if hi - length <= lo:
        return None
    busy = np.concatenate([[0], np.cumsum(blocked)])
    starts = np.arange(lo, hi - length)
    free = starts[busy[starts + length] == busy[starts]]
    return int(rng.choice(free)) if len(free) else None


def _choose(rng, breadth, metrics, services):
    """`breadth` is a share of metrics, "one_metric" or "one_service"."""
    if breadth == "one_service":
        groups = sorted({services[m] for m in metrics if m in services})
        if groups:
            g = groups[rng.integers(len(groups))]
            return [m for m in metrics if services.get(m) == g]
        breadth = "one_metric"
    k = 1 if breadth == "one_metric" else max(1, round(breadth * len(metrics)))
    keep = set(rng.choice(len(metrics), k, replace=False))
    return [m for i, m in enumerate(metrics) if i in keep]


def _envelope(n, start, ramp, hold):
    """0 before the event, 1 at full effect; linear ramps; hold=None means permanent."""
    t = np.arange(n) - start
    w = np.clip((t + 1) / (ramp + 1), 0, 1)
    if hold is not None:
        w = np.minimum(w, np.clip((2 * ramp + hold - t) / (ramp + 1), 0, 1))
    return w


def _apply(rng, X, chosen, signs, w, kind, sd, c, bounds):
    lo, hi = c["shift_sd"] if kind == "level_shift" else c["scale"]
    common = rng.uniform(lo, hi)
    per_metric = common * rng.uniform(*c["metric_weight"], len(chosen))
    for m, s, a in zip(chosen, signs, per_metric):
        x = X[m].to_numpy()
        y = x + s * a * sd[m] * w if kind == "level_shift" else x * np.maximum(0.05, 1 + s * a * w)
        if bounds is not None and m in bounds.index:
            b = bounds.loc[m].astype(float).fillna({"lower": -np.inf, "upper": np.inf})
            y = np.where(w > 0, np.clip(y, min(b["lower"], np.nanmin(x)), max(b["upper"], np.nanmax(x))), x)
        X[m] = y
    return float(common)
