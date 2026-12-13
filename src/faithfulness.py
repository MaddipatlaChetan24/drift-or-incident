"""Deletion test: does removing the top attributed metrics lower the score more than removing random ones?

A metric is "deleted" by replacing its values in the window, all other metrics staying as observed:
  background  the same metric's values in each of `n_background` windows drawn from the current detector's own
              fitting data; the score is averaged over them. Keeps realistic shapes. (default)
  mean        that metric's mean over those background windows: a flat line, possibly unlike any real window.
For each k the k top-attributed metrics are compared with at least 20 random k-subsets of all metrics.
For the autoencoder the test is partly circular: attribution and score are the same reconstruction error.
"""
from __future__ import annotations

import numpy as np

MIN_RANDOM = 20


def _score_without(detector, x: np.ndarray, metrics: np.ndarray, background: np.ndarray) -> float:
    W = np.repeat(x[None], len(background), axis=0)
    W[:, :, metrics] = background[:, :, metrics]
    return float(detector.score(W).mean())


def deletion_test(detector, x: np.ndarray, attribution: np.ndarray, background: np.ndarray, ks: list[int],
                  n_random: int, rng: np.random.Generator, replacement: str = "background") -> list[dict]:
    """One row per k. Drops are NaN (undefined) when k is not smaller than the number of metrics."""
    if n_random < MIN_RANDOM:
        raise ValueError(f"n_random must be at least {MIN_RANDOM}")
    if replacement == "mean":
        background = np.broadcast_to(background.mean((0, 1)), (1, *x.shape))
    elif replacement != "background":
        raise ValueError(f"unknown replacement {replacement!r}")
    m = x.shape[1]
    score = float(detector.score(x[None])[0])
    order = np.argsort(-attribution, kind="stable")
    rows = []
    for k in ks:
        row = dict(k=k, n_metrics=m, replacement=replacement, score=score, drop_top=np.nan, drop_random=np.nan,
                   drop_random_std=np.nan, share_beaten=np.nan)
        if k < m:
            drop = lambda metrics: score - _score_without(detector, x, metrics, background)
            top, rand = drop(order[:k]), np.array([drop(rng.choice(m, k, replace=False)) for _ in range(n_random)])
            row.update(drop_top=top, drop_random=float(rand.mean()), drop_random_std=float(rand.std()),
                       share_beaten=float((top > rand).mean()))
        rows.append(row)
    return rows
