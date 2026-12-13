"""scripts/run_variant.py (post-hoc thr50, internal review M4): changes only the logistic threshold, only when enabled."""
import numpy as np
import pytest

from scripts import run_all as ra
from scripts import run_experiment as rx
from scripts import run_variant as rv
from src import gate
from src.adapt import ADIG

FEATURES = ["spread", "coherence", "persistence"]


def labelled(seed=0, n=12):
    rng = np.random.default_rng(seed)
    y = [True] * n + [False] * n
    sigs = [dict(zip(FEATURES, rng.normal(0.6 if d else 0.4, 0.3, 3))) for d in y]
    return sigs, y, {f: list(rng.normal(0, 1, 50)) for f in FEATURES}


def state(g):
    d = {k: v for k, v in vars(g).items() if k not in ("threshold", "model", "scaler")}
    if g.path == "logistic":
        d.update(coef=g.model.coef_.tolist(), intercept=g.model.intercept_.tolist(), mean=g.scaler.mean_.tolist())
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


@pytest.fixture
def restore(monkeypatch):
    """patch() edits module globals; monkeypatch puts them back after the test."""
    for obj, name in [(gate.Gate, "fit"), (rx, "METHODS"), (rx, "code_checksums"), (rx, "_run")]:
        monkeypatch.setattr(obj, name, getattr(obj, name))


def test_import_leaves_the_standard_runner_alone():
    import importlib
    fit, methods, checksums, run = gate.Gate.fit, rx.METHODS, rx.code_checksums, rx._run
    importlib.reload(rv)
    assert (gate.Gate.fit, rx.METHODS, rx.code_checksums, rx._run) == (fit, methods, checksums, run)
    assert "scripts/run_variant.py" not in rx.code_checksums()
    with pytest.raises(ValueError, match="gate_threshold"):   # the standard runner refuses the key
        ADIG({"gate_threshold": 0.5})


def test_patch_changes_only_the_logistic_threshold(restore):
    sigs, y, normal = labelled()
    before = {p: gate.Gate(FEATURES, min_per_class=m).fit(sigs, y, normal) for p, m in [("logistic", 5), ("rule", 50)]}
    assert before["logistic"].path == "logistic" and before["rule"].path == "rule"
    rv.patch({"policy": {"gate_threshold": 0.5}})
    after = {p: gate.Gate(FEATURES, min_per_class=m).fit(sigs, y, normal) for p, m in [("logistic", 5), ("rule", 50)]}
    assert after["logistic"].threshold == 0.5
    assert state(after["logistic"]) == state(before["logistic"])
    probe = dict(zip(FEATURES, [0.5, 0.5, 0.5]))
    assert after["logistic"].p_drift(probe) == before["logistic"].p_drift(probe)
    assert after["rule"].threshold == before["rule"].threshold == 1.0 and state(after["rule"]) == state(before["rule"])
    # the policy gets the config without the variant key, and the run's code identity includes the patch
    assert isinstance(rx.METHODS["adig"]({"gate_threshold": 0.5, "mask": False}), ADIG)
    assert "scripts/run_variant.py" in rx.code_checksums()


def test_run_all_routes_only_variant_configs():
    configs, problems = ra.expand(ra.load_grid(), ["exathlon"], ["main", "thr50", "thr50_nomask"])
    assert not problems
    variant = [c for c in configs if rv.uses_variant(c)]
    assert {c["variant"] for c in variant} == {"thr50", "thr50-nomask"}
    assert all(c["variant"] not in ("thr50", "thr50-nomask") for c in configs if not rv.uses_variant(c))
    assert rv.code_checksums().keys() - rx.code_checksums().keys() == {"scripts/run_variant.py"}
