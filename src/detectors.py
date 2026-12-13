"""Base anomaly detectors behind the Detector interface (src/interfaces.py)."""
from __future__ import annotations

import numpy as np
import shap
import torch
from sklearn.ensemble import IsolationForest
from torch import nn

from src.attributions import iforest_attribution, summary_features


class IForest:
    name = "iforest"

    def __init__(self, n_estimators: int = 100, max_samples: int = 256):
        self.n_estimators, self.max_samples = n_estimators, max_samples

    def fit(self, W: np.ndarray, seed: int) -> "IForest":
        F = summary_features(W)
        self.model = IsolationForest(n_estimators=self.n_estimators,
                                     max_samples=min(self.max_samples, len(F)), random_state=seed).fit(F)
        self.explainer = shap.TreeExplainer(self.model)
        return self

    def score(self, W: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(summary_features(W))

    def attribute(self, W: np.ndarray) -> np.ndarray:
        return iforest_attribution(self.explainer, summary_features(W))


class _Net(nn.Module):
    def __init__(self, m: int, hidden: int, latent: int, kernel: int):
        super().__init__()
        pad = kernel // 2
        self.enc = nn.Sequential(nn.Conv1d(m, hidden, kernel, stride=2, padding=pad), nn.ReLU(),
                                 nn.Conv1d(hidden, latent, kernel, stride=2, padding=pad))
        self.dec = nn.Sequential(nn.Conv1d(latent, hidden, kernel, padding=pad), nn.ReLU(),
                                 nn.Upsample(scale_factor=4),
                                 nn.Conv1d(hidden, m, kernel, padding=pad))

    def forward(self, x):
        return self.dec(self.enc(x))[..., : x.shape[-1]]


class ConvAE:
    """Score = mean squared reconstruction error; attribution = each metric's share, so it sums to the score."""
    name = "conv_ae"

    def __init__(self, hidden: int = 32, latent: int = 8, kernel: int = 5, epochs: int = 50, batch: int = 64,
                 lr: float = 1e-3, clip: float = 20.0, device: str = "cpu"):
        self.hidden, self.latent, self.kernel = hidden, latent, kernel
        self.epochs, self.batch, self.lr, self.clip = epochs, batch, lr, clip
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("device 'mps' requested but not available")
        self.device = torch.device(device)

    def _tensor(self, W: np.ndarray) -> torch.Tensor:
        Z = np.clip((W - self.mean) / self.std, -self.clip, self.clip)
        return torch.from_numpy(np.ascontiguousarray(Z.transpose(0, 2, 1), dtype=np.float32))

    def fit(self, W: np.ndarray, seed: int) -> "ConvAE":
        self.mean = W.mean((0, 1))
        std = W.std((0, 1))
        self.std = np.where(std > 1e-6, std, 1.0)
        X = self._tensor(W)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = _Net(W.shape[2], self.hidden, self.latent, self.kernel).to(self.device)
            opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
            order = torch.Generator().manual_seed(seed)
            for _ in range(self.epochs):
                for b in torch.randperm(len(X), generator=order).split(self.batch):
                    x = X[b].to(self.device)
                    loss = ((self.net(x) - x) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        self.net.eval()
        return self

    def attribute(self, W: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for x in self._tensor(W).split(256):
                x = x.to(self.device)
                out.append(((self.net(x) - x) ** 2).mean(-1).cpu().numpy())
        return np.concatenate(out).astype(np.float64) / W.shape[2]

    def score(self, W: np.ndarray) -> np.ndarray:
        return self.attribute(W).sum(1)


DETECTORS = {"iforest": IForest, "conv_ae": ConvAE}


def make_detector(name: str, cfg: dict | None = None):
    return DETECTORS[name](**(cfg or {}))
