"""Drift-vs-incident gate. Fitted and thresholded on the calibration period only.

Two paths, recorded in `info()["path"]`:
  logistic  at least `min_per_class` calibration episodes of each class: logistic regression on the
            signature. An episode is drift only if p_drift exceeds 0.5 and every calibration incident.
  rule      otherwise (C8): too few labelled episodes in the pool, so the gate never calls drift and the
            entity is never adapted (`mode` "no_adaptation"). p_drift is still reported as a rank: the share of
            defined features above their normal calibration level (change_alignment and kswin vote with their
            own value). No defined feature gives 0.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class Gate:
    def __init__(self, features: list[str], min_per_class: int = 5, rule_quantile: float = 0.95,
                 C: float = 1.0):
        self.features, self.min_per_class, self.rule_quantile, self.C = features, min_per_class, rule_quantile, C

    def fit(self, signatures: list[dict], is_drift: list[bool], normal: dict[str, list[float]]) -> "Gate":
        """signatures/is_drift: labelled calibration episodes. normal: feature -> values without an event."""
        y = np.array(is_drift, dtype=int)
        self.n_drift, self.n_incident = int(y.sum()), int((1 - y).sum())
        self.path = "logistic" if min(self.n_drift, self.n_incident) >= self.min_per_class else "rule"
        if self.path == "logistic":
            X = self._matrix(signatures)
            self.used = np.isfinite(X).any(0)
            self.fill = np.nanmedian(X[:, self.used], axis=0)
            X = self._impute(X)
            self.scaler = StandardScaler().fit(X)
            self.model = LogisticRegression(class_weight="balanced", C=self.C).fit(self.scaler.transform(X), y)
            p = self.model.predict_proba(self.scaler.transform(X))[:, 1]
            self.threshold = max(0.5, float(p[y == 0].max()))
        else:
            self.levels = {}
            for f in self.features:
                v = np.array(normal.get(f, []), dtype=float)
                v = v[np.isfinite(v)]
                if f in ("change_alignment", "kswin"):
                    self.levels[f] = 0.5  # these two are 0/1 flags
                elif len(v):
                    self.levels[f] = float(np.quantile(v, self.rule_quantile))
            self.threshold = 1.0
        return self

    def _matrix(self, signatures: list[dict]) -> np.ndarray:
        return np.array([[s[f] for f in self.features] for s in signatures], dtype=float)

    def _impute(self, X: np.ndarray) -> np.ndarray:
        X = X[:, self.used]
        return np.where(np.isfinite(X), X, self.fill)

    def p_drift(self, signature: dict) -> float:
        if self.path == "logistic":
            X = self._impute(self._matrix([signature]))
            return float(self.model.predict_proba(self.scaler.transform(X))[0, 1])
        votes = [signature[f] > level for f, level in self.levels.items() if np.isfinite(signature[f])]
        return float(np.mean(votes)) if votes else 0.0

    def is_drift(self, p: float) -> bool:
        return self.path == "logistic" and p > self.threshold

    def info(self) -> dict:
        out = dict(path=self.path, mode="decide" if self.path == "logistic" else "no_adaptation", threshold=self.threshold, calibration_drift_episodes=self.n_drift,
                   calibration_incident_episodes=self.n_incident)
        if self.path == "logistic":
            used = [f for f, u in zip(self.features, self.used) if u]
            out["coefficients"] = dict(zip(used, map(float, self.model.coef_[0])))
        else:
            out["levels"] = self.levels
        return out
