import json

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import run_experiment as rx
from tests.conftest import make_entity

TABLES = ("windows", "episodes", "decisions", "faithfulness", "runtime")


def config(tmp_path, **kw):
    return rx.resolve({"dataset": "toy", "method": "adig", "detector": "iforest", "seed": 0,
                       "results_root": str(tmp_path),
                       "stream": dict(window=16, stride=4, min_fit=30, min_holdout=10, mem_every=50,
                                      faithfulness=dict(k=[1, 2], n_random=20, n_background=3)), **kw})


def load(dataset, name, drift=None, seed=0):
    e = make_entity(n_metrics=1 if name == "uni" else 6)
    e.name = name
    if name == "short":
        e.series = e.series.iloc[:300]
    return e


def go(cfg, names=("a", "uni", "short"), **kw):
    return rx.run(cfg, load, lambda d: list(names), **kw)


@pytest.mark.parametrize("method", sorted(rx.METHODS))
@pytest.mark.parametrize("detector", ["iforest", "conv_ae"])
def test_every_method_runs_and_saves(tmp_path, method, detector):
    cfg = config(tmp_path, method=method, detector=detector)
    cfg["detector_args"] = {"epochs": 2} if detector == "conv_ae" else {"n_estimators": 10}
    out = go(cfg)
    assert out == tmp_path / "toy" / method / detector / "none-main" / "seed0"
    t = {k: pd.read_parquet(out / f"{k}.parquet") for k in TABLES}
    assert all("entity" in df for df in t.values())
    assert set(t["windows"].entity) == {"a", "uni"}
    e = t["episodes"]
    assert set(e.truth) <= {"drift", "incident", "both", "neither", "downtime", "incident+downtime"}
    assert {"page_time", "decision_time", "p_drift", "signature", "top_metrics", "top_values"} <= set(e)
    assert (e.top_metrics.map(len) == e.top_values.map(len)).all()
    assert {"old_threshold", "new_threshold", "masked", "buffer_start", "retrain"} <= set(t["decisions"])
    assert {f"seconds_{k}" for k in ("fit", "score", "attribution", "policy", "refit")} <= set(t["runtime"])
    alerts = [json.loads(line) for line in (out / "alerts.jsonl").read_text().splitlines()]
    assert len(alerts) == e.page_time.notna().sum() and all("entity" in a for a in alerts)
    m = json.loads((out / "manifest.json").read_text())
    assert set(m["skipped"]) == {"short"} and m["config_hash"] == rx.config_hash(cfg)
    assert {"git", "packages", "hardware", "threads", "device", "inputs"} <= set(m)
    assert yaml.safe_load((out / "config.yaml").read_text())["detector"] == detector
    if method == "gate_bench":
        assert len(t["decisions"][t["decisions"].event == "refit"]) == 0
        assert {"p_adig", "p_adig_nochange", "p_rawsig", "p_duration_gate"} <= set(
            json.loads(e.signature[e.verdict != "none"].iloc[0]))
    if method == "adig":
        assert m["entities"]["a"]["policy"]["gate"]["path"] == "rule"


def test_resume_needs_marker_and_same_config(tmp_path, capsys):
    cfg = config(tmp_path, method="no_retrain")
    out = go(cfg, ["a"])
    go(cfg, ["a"])
    assert "skipped" in capsys.readouterr().out
    (out / "COMPLETE").unlink()
    go(cfg, ["a"])
    assert "done" in capsys.readouterr().out
    other = config(tmp_path, method="no_retrain", policy={"min_gap": 5})
    with pytest.raises(SystemExit, match="variant"):
        go(other, ["a"])
    go(other, ["a"], force=True)
    assert json.loads((out / "COMPLETE").read_text())["config"] == rx.config_hash(other) != rx.config_hash(cfg)


@pytest.mark.parametrize("part, source", [("code", "code_checksums"), ("data", "input_checksums")])
def test_results_of_changed_code_or_data_are_not_reused(tmp_path, monkeypatch, part, source):
    cfg = config(tmp_path, method="no_retrain")
    out = go(cfg, ["a"])
    monkeypatch.setattr(rx, source, lambda *a: {"file": "changed"})
    with pytest.raises(SystemExit, match=part):
        go(cfg, ["a"])
    go(cfg, ["a"], force=True)
    assert json.loads((out / "COMPLETE").read_text())[part] == rx.digest_of({"file": "changed"})


def test_code_checksums_cover_the_method_and_the_runner():
    files = rx.code_checksums()
    assert {"src/stream.py", "src/adapt.py", "src/baselines/drift.py", "scripts/run_experiment.py"} <= set(files)


def test_failure_is_recorded(tmp_path):
    cfg = config(tmp_path, policy={"nonsense": 1})
    with pytest.raises(ValueError):
        go(cfg, ["a"])
    out = rx.run_dir(cfg)
    assert "nonsense" in (out / "FAILED.txt").read_text() and not (out / "COMPLETE").exists()


def test_paths_differ_by_every_identity_field(tmp_path):
    base = config(tmp_path)
    changed = [{**base, k: v} for k, v in dict(method="periodic", detector="conv_ae", seed=1, drift="x",
                                               variant="y", dataset="z").items()]
    assert len({rx.run_dir(c) for c in [base, *changed]}) == 7
    with pytest.raises(ValueError):
        rx.run_dir({**base, "variant": "../x"})


def test_truth_can_be_neither_or_both():
    e = make_entity()
    t = e.series.index
    ep = pd.DataFrame({"start": t[[1000, 1300, 1250, 900]], "end": t[[1010, 1310, 1260, 910]]})
    ep["judged_end"] = t[[1010, 1310, 1260, 910]]
    ep.loc[0, "judged_end"] = t[1003]
    e.labels.loc[1, ["start", "end"]] = [t[1000], t[1305]]
    e.changes = e.changes.iloc[:1]
    e.labels = e.labels.iloc[1:]
    out = rx.join_truth(ep, e, rx.StreamConfig())
    assert out.truth.tolist() == ["incident", "both", "incident", "neither"]
    ep.loc[0, "end"] = t[1400]                              # an incident that runs on into a change
    out = rx.join_truth(ep, e, rx.StreamConfig())
    assert (out.truth[0], out.truth_at_decision[0]) == ("both", "incident")


def test_downtime_is_its_own_truth_class_never_drift():
    """C12: IBM downtimes; an injected change stays drift."""
    e = make_entity()
    t = e.series.index
    e.changes["change_type"] = [rx.DOWNTIME, "level_shift"]          # documented downtime at 1300, injected at 1310
    e.changes.loc[1, "start"] = e.changes.loc[1, "end"] = t[1600]
    e.labels.loc[1, ["start", "end"]] = [t[1340], t[1345]]
    ep = pd.DataFrame({"start": t[[1300, 1340, 1600, 900]], "end": t[[1310, 1350, 1610, 910]]})
    ep["judged_end"] = ep["end"]
    out = rx.join_truth(ep, e, rx.StreamConfig())
    assert out.truth.tolist() == ["downtime", "incident+downtime", "drift", "neither"]
    assert out.truth_drift.tolist() == [False, False, True, False]
    assert out.truth_downtime.tolist() == [True, True, False, False]
    assert out.truth_at_decision.tolist() == out.truth.tolist()


def test_example_config_resolves():
    cfg = rx.load_config(rx.ROOT / "configs/runs/example.yaml", ["seed=3", "policy.decision_delay=9"])
    assert cfg["seed"] == 3 and cfg["policy"] == {"decision_delay": 9, "episode_gap": 3}
    assert np.isclose(cfg["stream"]["train_frac"], 0.3)


def test_detector_args_override_the_shared_ones(tmp_path):
    """The grid runs conv_ae on MPS; RQ4 timing overrides the device to CPU (design decision C7)."""
    assert config(tmp_path, detector="conv_ae")["detector_args"]["device"] == "mps"
    cpu = config(tmp_path, detector="conv_ae", detector_args={"device": "cpu"})["detector_args"]
    assert cpu["device"] == "cpu" and cpu["epochs"] == 50
