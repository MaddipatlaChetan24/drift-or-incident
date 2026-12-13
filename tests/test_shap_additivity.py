"""The attributions call shap with check_additivity=False for speed; this checks additivity does hold."""
import numpy as np

from src.detectors import IForest
from src.attributions import summary_features


def test_treeshap_on_iforest_is_additive():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(300, 32, 6))
    W[-5:, :, 2] += 4  # a few anomalous windows
    det = IForest(n_estimators=50).fit(W[:250], seed=0)
    F = summary_features(W[-50:])
    det.explainer.shap_values(F, check_additivity=True)  # raises if SHAP values do not sum to the model output
