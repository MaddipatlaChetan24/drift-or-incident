# Baselines: settings, sources and adaptations

None of these is a faithful reimplementation of a published system. "Verified" = read in the source named.

## Sources
| Source | Read | Verified |
|---|---|---|
| Poenaru-Olaru et al., arXiv 2311.10421 (CAIN 2024) | PDF, methodology sections | Blind retraining once per test batch: one week (Yahoo), one day (NAB, "225 samples"). Sliding window keeps the training size constant. Informed retraining uses **all** data so far, triggered by **FEDD**, on single time series. **It does not evaluate ADWIN, KSWIN or SHAP.** |
| Raab et al., KSWIN, arXiv 2007.05432 | PDF, parts on the test and the detector comparison | r=30, n=300, alpha=0.0001; one test per dimension, drift if **any** dimension rejects; ADWIN delta=0.002. (river's KSWIN defaults differ: n=100, alpha=0.005.) |
| CDDIA: "Addressing Concept Drift in IoT Anomaly Detection: Drift Detection, Interpretation, and Adaptation", IEEE Trans. Sustainable Computing 2024, doi 10.1109/TSUSC.2024.3386667 | **Abstract only (full text closed)** | Abstract: unsupervised drift detection on normal data; search optimisation + SHAP *interpret* drift samples; interpretation filters old/new samples for retraining. |
| Review citing CDDIA: MDPI Algorithms 18(7):443 | One passage | Second-hand: CDDIA *locates* drift by KL divergence between reconstruction-error histograms, and uses SHAP afterwards to explain it. |
| Bifet & Gavaldà, ADWIN (2007) | Not read | delta=0.002 checked only via Raab et al. and river's default. |

## Consequence: do not call `shap_drift` CDDIA
As far as we could verify, CDDIA uses SHAP to explain drift, not to detect it. `shap_drift` triggers on
SHAP importance directly, so it is our own SHAP-importance detector, "motivated by" CDDIA. No CDDIA
threshold, bin count or window length could be found; every number in `shap_drift` is ours.

## Policies
- **no_retrain**: never.
- **periodic**: one day (2311.10421's NAB period), or the calibration period's duration if shorter (ours),
  so that short series retrain at all. Sliding buffer of the training length. Not tuned.
- **every_alarm**: every alarming window, one request each; training-length sliding buffer; verdict "drift". Not tuned.
- **adwin_raw**: river ADWIN per metric, tested at every update (`clock=1`; river's 32 is a speed-up).
  Values are rescaled by the range of the first 30 updates, with one range of margin each side, and clipped
  to [0, 1], because ADWIN's bound assumes that. Buffer starts at detection.
- **kswin_raw**: own vectorised KSWIN, exact p-values checked against scipy; generators seeded from
  `Calibration.seed`, one per metric. Testing starts at 2r values, not n (ours: shortens the blind period
  after a refit). r = min(30, calibration windows / 4). Buffer starts r windows back.
- **shap_drift**: |attribution| as a share of the window's total; per-metric histograms (10 reference-quantile
  bins); mean Jensen-Shannon divergence between the last w windows and the reference (first 100 windows, or
  half the calibration period); z-scored by the same statistic on contiguous reference blocks; fires after 3
  windows with z > k. On one metric the share is always 1, so it **can never fire on univariate data**.

All drift detectors ask for a retrain once, then wait for the harness to refit, and clear their state in
`on_retrained`.

Added after the round-0 review (internal review B4); all ours, none taken from a paper:
- **recalibrate_only**: `periodic`'s schedule and buffer, but only the threshold is reset. `periodic` minus this
  one is the effect of refitting.
- **k_alarms**: k consecutive alarming windows mean drift; retrain from the first of them.
- **k_window_page**: never retrains; pages from the k-th consecutive alarming window on.
- **kswin_masked**, **periodic_masked**: `kswin_raw` / `periodic` plus the masking rule below.

k = ADIG's `decision_delay` (6) in all four rules that use it; not tuned. A sweep over ADIG's
`decision_delay` must set `policy.decision_delay` for these methods too. Only `k_window_page` suppresses pages; every
other baseline leaves `page=None` (page = alarm).

## Masking rule
Uses only the detector's own alarms: no labels (not even calibration labels) and no ADIG verdicts.
1. A run of consecutive alarming windows that ends before k windows is treated as an incident and masked for good.
2. A run that reaches k is treated as the new normal and is not masked.
3. While a run is still shorter than k, it is masked provisionally.
4. Windows sharing rows with a masked window are masked too, before and after it.
5. Alarms in the calibration period count; training windows have no alarms, so they are never masked.

Why not mask every alarm: after a real change every window alarms, so nothing recent would be left to train on.
Weaknesses: an incident lasting k windows or more is absorbed; a change whose alarms flicker is partly masked; and
windows masked provisionally stay masked for a request that is already waiting, because the harness accumulates masks.

## Raw values, many metrics
- Input per metric: mean of the rows not shown by an earlier window. At window 32 / stride 8, consecutive
  windows share 75 % of rows; reusing them made KSWIN fire 5.8-6.3 times per 1000 stationary white-noise windows
  (untuned; toy data). Seeing each row once brought this to 0.0. A pure change of variance is less visible in a mean.
- Multiplicity: each metric is tested at level/m (Bonferroni).
- Vote: drift if at least max(1, ceil(vote*m)) metrics reject (KSWIN: same window; ADWIN: within 10 updates).
  vote=0 means any metric, as in Raab et al.
- **Not corrected:** repeated testing over time, and autocorrelation. See "Limits".

## Tuning budget
12 settings per drift detector, `kswin_masked` included (it has the grid of `kswin_raw`) (fewer when settings coincide, e.g. vote with few metrics), calibration period only.
Each is replayed over the calibration windows of this entity and of `Calibration.pool` (the information ADIG's gate gets), resetting after a trigger. Objective: drift runs caught (within
30 windows after the run) minus all other triggers. Ties keep the earlier, i.e. default, setting. Labels used:
`drift_mask`. The log is in manifest.json (`info()`).

| | grid (default first) |
|---|---|
| adwin_raw | vote {0, .1, .25} x delta {.002, 1e-4, 1e-6, 1e-8} |
| kswin_raw | vote {0, .1, .25} x alpha {1e-4, 1e-6, 1e-8, .005} |
| shap_drift | w {30, 20, 50} x k {3, 4, 6, 8} |

Without drift in calibration the objective can only pick quieter settings. ADIG may use the same 12-setting budget.

## Drift scores (`p_drift`)
kswin_raw: -log10 of the Bonferroni-corrected p-value that decides the vote. shap_drift: the z-score. Neither is
a probability. kswin_masked has the score of kswin_raw. None while warming up, and always None for the rest (ADWIN has no continuous score).

## Limits
- Measured false-trigger rates are in status/baselines-engineer.md: KSWIN fires often
  on strongly autocorrelated data, where its i.i.d. assumption fails.
