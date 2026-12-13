"""Window summary features, TreeSHAP attributions and grouping of metrics into services."""
from __future__ import annotations

import numpy as np

N_STATS = 4  # mean, std, min, max


def summary_features(W: np.ndarray) -> np.ndarray:
    """(n, window_len, n_metrics) -> (n, n_metrics * N_STATS); the stats of one metric are adjacent."""
    stats = np.stack([W.mean(1), W.std(1), W.min(1), W.max(1)], axis=-1)
    return stats.reshape(len(W), -1).astype(np.float32)


def iforest_attribution(explainer, F: np.ndarray) -> np.ndarray:
    """TreeSHAP summed over each metric's summary features, higher = more anomalous.

    For an IsolationForest, shap explains the expected path length, which is SHORT for anomalies, so a
    feature that isolates the window gets a negative SHAP value. We flip the sign.
    """
    shap = np.asarray(explainer.shap_values(F, check_additivity=False))
    return -shap.reshape(len(F), -1, N_STATS).sum(-1)


class Groups:
    """Maps metrics to services. A metric without a service is its own group."""

    def __init__(self, metrics: list[str], services: dict[str, str]):
        names = []
        for m in metrics:
            s = services.get(m)
            # `s != s` catches NaN read from parquet
            names.append(f"metric:{m}" if s is None or s != s else f"service:{s}")
        self.names = list(dict.fromkeys(names))
        pos = {g: i for i, g in enumerate(self.names)}
        self.index = np.array([pos[g] for g in names], dtype=int)

    def __len__(self) -> int:
        return len(self.names)

    def sum(self, a: np.ndarray) -> np.ndarray:
        return np.bincount(self.index, weights=a, minlength=len(self))

    def top_services(self, a: np.ndarray, k: int = 3) -> list[str]:
        """Services by summed attribution; empty when none are defined."""
        total = self.sum(a)
        ranked = [self.names[i] for i in np.argsort(-total, kind="stable")]
        return [n.removeprefix("service:") for n in ranked if n.startswith("service:")][:k]


def top_k(attribution: np.ndarray, metrics: list[str], k: int = 3) -> list[str]:
    return [metrics[i] for i in np.argsort(-attribution, kind="stable")[:k]]
