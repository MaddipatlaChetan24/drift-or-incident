# Prepared data

Layout and columns: `src/interfaces.py`. Sources, versions and SHA-256: `{dataset}/SOURCES.json`.
Licences and counts: `results/datasets.csv`.

## exathlon (`scripts/prepare_exathlon.py`)

**Data licence: CC BY-NC-SA 4.0.** Do not commit the `.parquet` files unless the repository accepts those terms.

1. Only the long disturbed traces (about 12 h) without load bursts, listed in `configs/datasets.yaml`. Raised load is a
   labelled anomaly in Exathlon, so bursty traces would contradict "more load is benign"; `new_load` drift is off here too.
2. 60 of the 2283 metrics, chosen by hand before any detection result: streaming delays, records, executor work, node
   CPU, run queue and network. Metrics seen in under 10% of the rows (executors that never ran) are dropped.
3. Repeated timestamps dropped (first kept), rows sorted, grid of 5 s. Gauges: mean. Counters: increase, restarting at
   zero when the counter falls. Negative readings count as missing (assumed from the data; the wiki was not checked).
4. Gaps: an executor already seen reads 0 while it is absent (a dead executor does no work); driver and node metrics
   carry the last value forward. Values before a metric first appears stay missing.
5. Labels: from `root_cause_start` to `extended_effect_end` (or `root_cause_end` if empty), all types, `unknown` included.
   Two failures may overlap. Times are the raw Unix seconds, without a time zone.
6. `service` is a resource group (driver, executor, node), not a microservice. No documented changes and no
   metric-level or service-level root causes exist, so `changes` and `rootcause` are empty.
7. All 10 traces of `configs/datasets.yaml` are prepared (2026-12-12). Adding 8_4, 9_3, 9_4 left the 7 earlier series
   files byte-identical and their label and metric rows unchanged. Incidents per split: `prepare_report.csv`; drift
   placement: `drift_placement.csv`; the two load metrics are never moved (`drift_frozen_metrics`).

## ibmconsole (`scripts/prepare_ibmconsole.py`)

**Data licence: CC BY 4.0** (Zenodo 14062900 v1.0). Only `pivoted_data_all.parquet` is used (the unpivoted table holds
the same data); its MD5 must match the Zenodo record or the script stops.

1. One entity per data centre (`datacenter1` ... `datacenter7`); `service` = component. Metric names stay anonymised.
2. Raw columns are `{dc}_{CLIENT|SERVER}_{component}_{method}_{status}_{endpoint}_{stat}`. Only `count` and `avg` are
   read. Per component and side (client, server), every 5 minutes: `requests` (sum of counts), `latency_avg`
   (count-weighted mean of `avg`), `5xx_share` (5xx counts / requests) and `nostatus_share` (status -1 / requests),
   the shares only if that side has such endpoints. Rules fixed before any detection result.
3. An empty endpoint cell means no request (count 0). A whole row absent from the table is a platform-wide recording gap:
   every metric is missing there (filled forward by the harness), not zero traffic. With no requests, `latency_avg` is
   missing and the shares are 0.
4. Each entity runs from its first to its last interval with any request. **Minimum series length: 70 days**
   (`min_days`), so the calibration 10% covers at least one full week; shorter data centres are left out.
5. A component side is kept if it served requests in at least 50% of the entity's training rows (first 30%;
   `min_train_traffic`). Selection uses training rows only.
6. Labels: `anomaly_windows.csv`, converted to UTC and stored without a time zone. Overlapping windows are merged into one
   event (`label_id` like `a3+a4`); a zero-length window is kept as given (start = end). `kind` = `source{anomaly_source}`.
   **Labels are platform-wide**: every data centre gets the same events, so the data centres are NOT independent;
   they form **one bootstrap unit** (`bootstrap_unit: dataset` in `configs/datasets.yaml` and `SOURCES.json`).
7. Changes: `location_downtime.csv`, per data centre, type `downtime_planned_or_unplanned`. The file mixes planned and
   unplanned downtimes and does not say which is which, so a downtime is **not** assumed benign.
8. No metric-level or component-level root causes exist: `rootcause` is empty. Per-entity counts per split:
   `prepare_report.csv`.

## nab (`scripts/prepare_nab.py`)

**Data licence: MIT** (NAB `LICENSE.txt`; no separate data licence). Secondary dataset: univariate, RQ2/RQ4 only (C2).
The tarball's SHA-256 must match `nab/SOURCES.json` or the script stops.

1. `realKnownCause` only: 7 files, one entity each, one metric `value`. `cloud_data` in `metrics.parquet` marks the two
   cloud series (`cpu_utilization_asg_misconfiguration`, `ec2_request_latency_system_failure`, both AWS); temperatures,
   taxi passengers and keystroke timings are not cloud data.
2. Rows sorted by time (stable); rows sharing a timestamp collapsed into one, value = mean. This removes 23 rows:
   11 in `ec2_request_latency_system_failure` (12 readings at 2014-03-09 03:00, the US daylight-saving switch) and 12 in
   `machine_temperature_system_failure` (the hour 2014-01-07 02:00-02:55 appears twice). No value is missing.
   Gaps in time are left as they are (the harness streams by rows).
3. **Minimum series length: 4000 rows** (`min_rows`, after step 2): the stream (60%) must hold the 6 streaming drift events
   of `configs/drift.yaml`, each followed by `guard_after` = 400 rows (6 x 400 / 0.6). Drops 1 of 7:
   `rogue_agent_key_hold` (1882 rows, 2 windows). A series whose training 30% is constant is also dropped (none here).
4. Labels: `labels/combined_windows.json`, NAB's scoring windows (`kind = nab_window`), as given. A window is wider than the
   event and starts before it (the event points are in `combined_labels.json`), so detection delay measured from the window
   start is longer than from the event.
5. **Labels kept as incidents even where they clash with "change = benign"**: `cpu_utilization_asg_misconfiguration`
   (an AWS configuration change), `nyc_taxi` (marathon, holidays, snow storm: demand shifts) and the first window of
   `machine_temperature_system_failure` (a planned shutdown, per NAB `data/README.md`). They are not relabelled.
6. Univariate: spread and coherence of the drift signature are degenerate (one metric, no services). No documented changes,
   no metric- or service-level root causes: `changes` and `rootcause` are empty. Per-entity counts: `prepare_report.csv`;
   drift placement: `drift_placement.csv`.
7. No injected `new_load` drift (design decision C11, `drift_exclude_types`); only level shifts and scaling.

## mscloud (`scripts/prepare_mscloud.py`)

**Data licence: MIT** (repository `LICENSE`; no separate data licence). Secondary dataset: univariate, RQ2/RQ4 only (C2).
The tarball's SHA-256 must match `mscloud/SOURCES.json` or the script stops.

1. 60 CSV files in 9 folders (the README says 67); one entity per file, named by the file stem; the folder is `domain` in
   `metrics.parquet`. One metric `value`; all are Microsoft production telemetry (`cloud_data` = true; the crash rates are
   client-side Windows telemetry).
2. Timestamps: `api-01` carries a trailing `Z` and is stored as naive UTC; the others carry no zone and are stored as given.
3. **Duplicate timestamps (241 extra rows, as counted in `results/datasets.csv`)**: rows sharing a timestamp are collapsed into
   one, value = mean, label = 1 if any copy is labelled. 240 of the 241 are exact copies of the value (all in the hourly
   crash-rate series, 8 to 13 per file); in 2 of them (`app1-04` 2018-06-25 14:00, `app1-08` 2018-07-14 20:00) one copy is
   labelled and the other is not, so the row is labelled. The only repeat with differing values is `api-01` 2017-11-05
   01:00 (74.57 and 70.60; the US daylight-saving fall-back hour), averaged. Gaps in time are left as they are.
4. Missing values (42, all in `app1-04/05/06`) stay missing; the harness fills them forward. Those series are dropped in step 5.
5. **Minimum series length: 4000 rows**, same rule as nab. Drops 48 of 60 (all hourly series: crash rates, purchases,
   outbound latency; 1248 rows at most). A series whose training 30% is constant (no scale to standardise or to size
   drift) is dropped too: `ingress-02` (all zero in training; 2 labelled runs) and `unavail-01` (2 non-zero points in
   15840; no label). 10 series remain, 9 at 1 min and `api-01` hourly.
6. Labels: each run of consecutive labelled rows is one incident from its first to its last labelled timestamp
   (`kind = expert_points`). The labels mark unusual increases or drops chosen by experts; a lasting level change can be
   labelled, which again clashes with "new normal = benign". Kept as given.
7. Univariate: spread and coherence are degenerate. No documented changes, no root causes: `changes` and `rootcause` are
   empty. Per-entity counts per split: `prepare_report.csv`; drift placement: `drift_placement.csv`.
8. No injected `new_load` drift (design decision C11, `drift_exclude_types`); only level shifts and scaling.

## rcaeval (`scripts/prepare_rcaeval.py`)

**Data licence: CC BY 4.0** on Zenodo 14590730 (MIT on GitHub). RE1-OB, RE1-SS and RE1-TT; each zip's MD5 must match the
Zenodo record or the script stops (MD5 and SHA-256 in `rcaeval/SOURCES.json`). Root-cause benchmark only (RQ3), scored
case by case (C2): no drift injection, no streaming split.

1. One entity per failure case: `{system}_{service}_{fault}_{rep}` from the path `RE1-{system}/{service}_{fault}/{rep}/`.
   125 cases per system, 375 in all; 5 services x 5 faults (cpu, mem, disk, delay, loss) x 5 repetitions.
2. Table: OB ships only `data.csv` (cpu, mem, load, latency, error per service). SS and TT use `simple_data.csv`, the
   authors' rates in the same families (cpu, mem, workload, error, latency-50, latency-90); their `data.csv` holds raw
   cumulative counters and node metrics without a service. Disk metrics are absent from both tables, so disk faults can
   show only through their effects.
3. OB `data.csv` has a second `time` column before its error metrics. Where it equals `time` the error metrics are kept;
   where it differs (`OB_productcatalogservice_cpu_3`: offset 582 s, and its error columns name Sock Shop services) they
   are dropped.
4. Rows without a `time` are removed (6 cases: OB adservice_cpu_5 8, checkoutservice_cpu_4 262, productcatalogservice_cpu_4
   14; SS catalogue_disk_3 74, user_mem_1 114; TT ts-order-service_mem_3 113; `no_time_rows` in `prepare_report.csv`).
   No timestamp repeats otherwise (a repeat would keep its first row). Rows sorted; no gaps in the 1 s grid.
5. **Sparse metrics**: a metric with values in under 10% of the PRE-FAULT rows is dropped (the exathlon rule, decided
   before the fault so no fault data chooses metrics). Drops metrics in 91 cases (OB 3, SS 11, TT 77): latency-50/90
   73 each (TT services rarely called), error 54, load 17. In `OB_productcatalogservice_cpu_3` it removes the whole load
   family (values in 63 of 4201 rows, inside the misaligned span), leaving 34 metrics. In 20 cases (SS 9, TT 11; an
   earlier count of 21 was wrong) it removes the root-cause service's own `error` metric, because errors appear only after the fault (assumption not taken: missing
   error = 0 errors; RCAEval does not say). Per case: `dropped_metrics` and `root_error_dropped` in `prepare_report.csv`. Other missing values
   stay missing (the scorer fills forward).
6. Times: `time` and `inject_time.txt` are Unix seconds, stored as naive UTC. Label: one per case, from the inject time to
   the last row, `kind` = fault type. Raw lengths: OB 12 min (delay, disk, loss), 70 min (cpu, mem; one 47 min);
   SS 12 min; TT 16 min (12 min for disk). The fault starts halfway in every case.
7. **Metric -> service**: every column is `{service}_{family}` with exactly one `_` (counted in all 375 cases), so the
   service is the text before `_`. **Root cause -> metrics**: the folder's service matched to that prefix by exact string
   equality, so `carts` does not match `carts-db` and `ts-auth-service` does not match `ts-auth-mongo`. Every case has
   3-6 metrics of its root-cause service (`root_metrics` in `prepare_report.csv`). `rootcause.parquet`: level `service`.
   Services that only receive traffic (e.g. `PassthroughCluster`, `frontend-external`) are services too.
8. **Minimum length** (C2): at least 240 rows before the fault and 1 after; all 375 cases pass (shortest pre-fault 360
   rows). `changes` is empty (no documented changes in RCAEval).
