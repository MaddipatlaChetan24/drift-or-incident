"""ADIG: attribution-guided drift-vs-incident gate with masked retraining, and its control gates.

  adig           attribution signature, change alignment included
  adig_nochange  without change alignment: the headline variant (design decision C1)
  rawsig         adig_nochange with raw metric shifts in place of attributions: the headline control
  duration_gate  episode duration only
  gate_bench     all four side by side on one frozen detector, so they judge exactly the same episodes
"""
from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.attributions import top_k
from src.gate import Gate
from src.interfaces import Calibration, Decision, WindowObs
from src.signature import FEATURES, Episode, EpisodeTracker, SignatureExtractor

DEFAULTS = dict(
    decision_delay=6,        # windows from episode onset (inclusive) to the verdict; earlier if it closes
    episode_gap=3,           # these two are set from `episodes` in configs/detectors.yaml
    page_pending=False,      # page the on-call engineer before the verdict is in?
    features=FEATURES,       # drop entries for the ablations
    signature_input="attribution",   # or "raw"
    mask=True,               # mask incident windows when retraining
    change_lookback=2.0,     # window lengths before onset in which a change still counts as aligned
    shift_quantile=0.99,     # calibration quantile above which a group's attribution counts as shifted
    refresh_windows=30,      # quiet windows after a refit from which reference levels are re-estimated
    reference_windows=50,    # recent normal windows defining "before" for the direction of a shift
    min_clean=20,
    min_per_class=5,
    rule_quantile=0.95,      # fallback rule: calibration quantile a feature must exceed to vote drift
    C=1.0,                   # regression: inverse regularisation
    tune=True,               # choose the settings of GRID below on calibration data
    kswin_alpha=0.01, kswin_window=60, kswin_stat=6,
)

# At most 12 settings, the same budget as the baselines; defaults first. A setting given in the run config is
# not tuned. The third entry depends on which gate path calibration allows.
GRID = dict(shift_quantile=[0.99, 0.975, 0.95, 0.9])
PATH_GRID = dict(logistic=("C", [1.0, 0.1, 0.01]), rule=("rule_quantile", [0.95, 0.9, 0.8]))


class ADIG:
    name = "adig"
    preset: dict = {}

    def __init__(self, cfg: dict):
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown ADIG settings: {sorted(unknown)}")
        self.fixed = set(cfg)
        self.cfg = {**DEFAULTS, **self.preset, **cfg}
        self.tracker = EpisodeTracker(self.cfg["episode_gap"], keep=self.cfg["decision_delay"])
        self.masked: set[int] = set()
        self.spans: dict[int, tuple] = {}     # idx -> (t_start, t_end) of every streamed window
        self.mask_until = None                # end of the latest masked window
        self.adapting: Episode | None = None  # drift episode whose retraining is pending

    # ---------- calibration ----------
    def calibrate(self, cal: Calibration) -> None:
        """Fit and tune the gate on this entity's calibration period and the pooled ones."""
        self.metrics = cal.metrics
        self.extract = SignatureExtractor(cal, self.cfg)
        tune = self.cfg["tune"]
        # Without spread and coherence the shift quantile changes nothing, so it is not varied.
        free = tune and "shift_quantile" not in self.fixed and {"spread", "coherence"} & set(self.cfg["features"])
        quantiles = GRID["shift_quantile"] if free else [self.cfg["shift_quantile"]]
        evidence = [self._replay(cal, self.extract, quantiles)]
        evidence += [self._replay(c, SignatureExtractor(c, self.cfg), quantiles) for c in cal.pool]
        is_drift = [y for e in evidence for y in e["is_drift"]]
        signatures = {q: [s for e in evidence for s in e["signatures"][q]] for q in quantiles}
        normal = {q: {k: [v for e in evidence for v in e["normal"][q][k]] for k in ("spread", "coherence", "persistence")}
                  for q in quantiles}

        enough = min(sum(is_drift), len(is_drift) - sum(is_drift)) >= self.cfg["min_per_class"]
        key, values = PATH_GRID["logistic" if enough else "rule"]
        values = values if tune and key not in self.fixed else [self.cfg[key]]
        self.tuning, best = [], None
        for q, v in product(quantiles, values):
            value = self._objective({key: v}, signatures[q], is_drift, normal[q])
            self.tuning.append({"shift_quantile": q, key: v, "objective": value})
            if best is None or value > best[0]:   # strict: ties keep the earlier setting
                best = (value, q, {key: v})
        _, q, setting = best
        self.extract.q = q
        self.gate = self._gate(setting).fit(signatures[q], is_drift, normal[q])
        self.chosen = {"shift_quantile": q, **setting}
        self.n_pool = len(cal.pool)
        self.n_pool_windows = sum(len(c.obs) for c in cal.pool)
        self.n_own = len(evidence[0]["is_drift"])

    def _gate(self, setting: dict, **kw) -> Gate:
        c = {**self.cfg, **setting, **kw}
        return Gate(c["features"], c["min_per_class"], c["rule_quantile"], c["C"])

    def _replay(self, cal: Calibration, extract: SignatureExtractor, quantiles: list[float]) -> dict:
        """Run one calibration period as if it were streamed and collect the gate's evidence from it."""
        size, first = self.cfg["decision_delay"], cal.obs[0].idx
        tracker = EpisodeTracker(self.cfg["episode_gap"], keep=size)
        signatures, is_drift, run_lengths = {q: [] for q in quantiles}, [], []
        for obs in cal.obs:
            ep = tracker.update(obs)
            extract.observe(obs, ep)
            if ep and self._due(ep, obs):
                ep.verdict = "seen"
                span = slice(ep.onset - first, ep.last_alarm - first + 1)
                incident, drift = cal.incident_mask[span].any(), cal.drift_mask[span].any()
                if not incident and not drift:   # normal = event-free; drift runs would push the level to the cap
                    run_lengths.append(ep.n_alarms)
                if incident or drift:     # neither: a plain false alarm, no evidence for either class
                    is_drift.append(bool(not incident))
                    for q in quantiles:
                        signatures[q].append(extract(ep, obs, q))
        # Normal spread/coherence: the same statistic on event-free blocks as long as a decision.
        normal = {}
        for q in quantiles:
            blocks = [extract.spread_coherence(extract.clean[i:i + size], q) for i in range(0, len(extract.clean), size)]
            normal[q] = {"spread": [x[0] for x in blocks], "coherence": [x[1] for x in blocks],
                         "persistence": run_lengths}
        return {"signatures": signatures, "is_drift": is_drift, "normal": normal}

    def _objective(self, setting: dict, signatures: list[dict], is_drift: list[bool], normal: dict) -> float:
        """Share of calibration drifts accepted minus share of incidents accepted; 5-fold cross-validated for the
        regression, direct for the rule (whose levels come from event-free data)."""
        y = np.array(is_drift, dtype=bool)
        if not len(y):
            return 0.0
        accepted = np.zeros(len(y), dtype=bool)
        def judge(gate, idx):
            accepted[idx] = [gate.is_drift(gate.p_drift(signatures[i])) for i in idx]
        if min(y.sum(), (~y).sum()) >= self.cfg["min_per_class"]:
            folds = min(5, y.sum(), (~y).sum())
            for fit, held in StratifiedKFold(folds).split(y, y):
                judge(self._gate(setting, min_per_class=1).fit([signatures[i] for i in fit], y[fit], normal), held)
        else:
            judge(self._gate(setting).fit(signatures, y, normal), range(len(y)))
        share = lambda a: float(a.mean()) if len(a) else 0.0
        return share(accepted[y]) - share(accepted[~y])

    def info(self) -> dict:
        return {"gate": self.gate.info(), "gate_pool_too_small": self.gate.path != "logistic", "chosen": self.chosen, "tuning": self.tuning, "pool": self.n_pool,
                "pool_windows": self.n_pool_windows, "own_calibration_episodes": self.n_own,
                "signature_reference": self.extract.reference,
                "groups": len(self.extract.groups)}

    # ---------- streaming ----------
    def _step(self, obs: WindowObs) -> Episode | None:
        ep = self.tracker.update(obs)
        self.extract.observe(obs, ep)
        return ep

    def _due(self, ep: Episode, obs: WindowObs) -> bool:
        return ep.verdict == "none" and (ep.closed or obs.idx - ep.onset + 1 >= self.cfg["decision_delay"])

    def _mask(self, first: int, last: int) -> None:
        """Mask windows first..last and every seen window that shares data with them."""
        start, end = self.spans[first][0], self.spans[last][1]
        self.masked.update(range(first, last + 1))
        i = first - 1
        while i in self.spans and self.spans[i][1] >= start:
            self.masked.add(i)
            i -= 1
        self.mask_until = end

    def on_window(self, obs: WindowObs) -> Decision:
        self.spans[obs.idx] = (obs.t_start, obs.t_end)
        if self.mask_until is not None and obs.t_start <= self.mask_until:
            self.masked.add(obs.idx)
        ep = self._step(obs)
        d = Decision(page=False)
        if ep:
            decided_now = self._due(ep, obs)
            if decided_now:
                sig = self.extract(ep, obs)
                d.signature = sig
                # C9: too little evidence to judge: page, never retrain, no score.
                if sum(np.isfinite(sig[f]) for f in self.cfg["features"]) < min(2, len(self.cfg["features"])):
                    ep.verdict = "undecided"
                else:
                    d.p_drift = self.gate.p_drift(sig)
                    ep.verdict = "drift" if self.gate.is_drift(d.p_drift) else "incident"
                value = np.mean([self.extract.value(o) for o in ep.obs], axis=0)
                d.top_metrics = top_k(value, self.metrics)
                d.top_services = self.extract.groups.top_services(value)
                # A drift that is already over needs no new model.
                if ep.verdict == "drift" and not ep.closed:
                    d.retrain, d.retrain_from, self.adapting = True, ep.onset, ep
                if ep.verdict in ("incident", "undecided"):
                    self._mask(ep.onset, obs.idx)
            elif ep.verdict in ("incident", "undecided") and obs.is_alarm:
                self._mask(obs.idx, obs.idx)
            d.verdict = ep.verdict
            # Incident or undecided: page at the verdict (even if the alarm has just stopped) and while it lasts.
            # Drift: never page. No verdict yet: wait, unless page_pending.
            d.page = {"incident": decided_now or obs.is_alarm, "undecided": decided_now or obs.is_alarm, "drift": False,
                      "none": obs.is_alarm and self.cfg["page_pending"]}[ep.verdict]
        if self.adapting and self.cfg["mask"]:
            # While the harness waits for enough data, keep it informed; undecided alarms are masked too.
            undecided = range(ep.onset, obs.idx + 1) if ep and ep.verdict == "none" else ()
            d.exclude = {i for i in self.masked.union(undecided) if i >= self.adapting.onset}
        return d

    def on_retrained(self, idx: int) -> None:
        self.extract.retrained(self.adapting.obs if self.adapting else [])
        self.adapting = None
        self.tracker.reset()


class ADIGNoChange(ADIG):
    name = "adig_nochange"
    preset = {"features": [f for f in FEATURES if f != "change_alignment"]}


class RawSig(ADIG):
    name = "rawsig"
    preset = {**ADIGNoChange.preset, "signature_input": "raw"}


class DurationGate(ADIG):
    name = "duration_gate"
    preset = {"features": ["persistence"]}


class GateBench:
    """Scores every gate on the same episodes. Never retrains, so the detector stays frozen and the episodes
    cannot differ. Each gate's score and verdict are in the signature (p_<gate>, drift_<gate>); pages and the
    verdict are those of adig_nochange. Not for RQ4 timing: it runs four gates."""
    name = "gate_bench"

    def __init__(self, cfg: dict):
        self.gates = {c.name: c(dict(cfg)) for c in (ADIG, ADIGNoChange, RawSig, DurationGate)}

    def calibrate(self, cal: Calibration) -> None:
        for g in self.gates.values():
            g.calibrate(cal)

    def info(self) -> dict:
        # Top-level flag (C8) for the analyst: that of the headline gate, whose verdicts the bench reports.
        return {name: g.info() for name, g in self.gates.items()} | {
            "gate_pool_too_small": self.gates["adig_nochange"].gate.path != "logistic"}

    def on_window(self, obs: WindowObs) -> Decision:
        all_ = {name: g.on_window(obs) for name, g in self.gates.items()}
        head = all_["adig_nochange"]
        sig = {}
        if head.signature:
            sig = dict(all_["adig"].signature)   # the attribution signature, change alignment included
            for name, d in all_.items():
                sig[f"p_{name}"], sig[f"drift_{name}"] = d.p_drift, float(d.verdict == "drift")
        return Decision(verdict=head.verdict, top_metrics=head.top_metrics, top_services=head.top_services,
                        signature=sig, page=head.page, p_drift=head.p_drift)

    def on_retrained(self, idx: int) -> None:
        raise RuntimeError("gate_bench never retrains")


GATES = {c.name: c for c in (ADIG, ADIGNoChange, RawSig, DurationGate, GateBench)}
