# Attribution-Guided Adaptive Anomaly Detection for Distinguishing Concept Drift from Operational Incidents in Cloud Systems: An Operational Evaluation

Code, configurations and analysis for the paper of the same name (Frontiers in Big Data).
Every number in the paper comes from files written by the commands below.

Code licence: MIT (see `LICENSE`). Dataset licences are listed at the end; they bind the derived files too. Archived on Zenodo: https://doi.org/10.5281/zenodo.25142091 (all versions; latest v1.3.0).

All commands run from the repository root. The folder name may contain a space, so keep paths quoted.

## 1. Environment

Python 3.11 on macOS (Apple silicon) or Linux; CPU is enough, MPS is used for the autoencoder grid if present.

```bash
uv venv -p 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# without uv:
python3.11 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q                       # unit and data tests (data tests need section 3 done)
```

`requirements.txt` pins every package (it equals `uv pip freeze` of the environment that made the results);
`requirements.in` lists the direct dependencies. Other tools: `tectonic` for the paper (section 6).

## 2. Data downloads (manual)

Raw files go under `data/raw/` (gitignored). Each `data/processed/{dataset}/SOURCES.json` records the URL and the
SHA-256 of every file used. Check them after downloading (section 2.6) before running any `prepare_*` script.

### 2.1 Exathlon (git commit 4101f6087f902fa150e392b65c957976faa84e40)

```bash
mkdir -p data/raw/exathlon/zips && cd data/raw/exathlon
U=https://raw.githubusercontent.com/exathlonbenchmark/exathlon/4101f6087f902fa150e392b65c957976faa84e40/data/raw
for t in 1_4_1000000_80 2_5_1000000_87 5_5_1000000_91 6_3_200000_76 8_3_200000_73 8_4_1000000_77 \
         9_3_500000_74 9_4_1000000_78 10_3_1000000_75 10_4_1000000_79; do
  curl -fL -o "zips/$t.zip" "$U/app${t%%_*}/$t.zip"
done
curl -fL -o ground_truth.zip "$U/ground_truth.zip" && unzip -o ground_truth.zip -d x   # -> x/data/raw/ground_truth.csv
cd -
```
About 0.75 GB (10 traces; `configs/datasets.yaml` names them).

### 2.2 IBM Console (Zenodo record 14062900, v1.0)

```bash
mkdir -p data/raw/ibmconsole && cd data/raw/ibmconsole
for f in pivoted_data_all.parquet anomaly_windows.csv location_downtime.csv demo.ipynb; do
  curl -fL -o "$f" "https://zenodo.org/records/14062900/files/$f"
done
cd -
```
2.7 GB. `prepare_ibmconsole.py` also checks the MD5 of the Zenodo record.

### 2.3 NAB (git commit ea702d75cc2258d9d7dd35ca8e5e2539d71f3140)

```bash
mkdir -p data/raw/nab/x
curl -fL -o data/raw/nab/nab.tar.gz https://codeload.github.com/numenta/NAB/tar.gz/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140
tar xzf data/raw/nab/nab.tar.gz -C data/raw/nab/x --strip-components 1
```

### 2.4 Microsoft Cloud Monitoring (git commit 6a07a53c2fac495fb6831811df4c980d6c04bd10)

```bash
mkdir -p data/raw/mscloud/x
curl -fL -o data/raw/mscloud/ms.tar.gz https://codeload.github.com/microsoft/cloud-monitoring-dataset/tar.gz/6a07a53c2fac495fb6831811df4c980d6c04bd10
tar xzf data/raw/mscloud/ms.tar.gz -C data/raw/mscloud/x --strip-components 1
```

The NAB and Microsoft tarballs were first fetched from the branch head (`refs/heads/master`) at these commits.
The commit URLs above give the same files under another top folder name, so other tarball bytes. SOURCES.json
records both SHA-256 values (`sha256`, `pinned_sha256`). The extracted files were checked identical on 2026-12-12.
GitHub does not promise byte-stable archives. If the hash ever differs, compare the extracted files instead.

### 2.5 RCAEval RE1 (Zenodo record 14590730, https://doi.org/10.5281/zenodo.14590730)

```bash
mkdir -p data/raw/rcaeval && cd data/raw/rcaeval
for s in OB SS TT; do curl -fL -o "RE1-$s.zip" "https://zenodo.org/records/14590730/files/RE1-$s.zip"; done
cd -
```
0.39 GB. `prepare_rcaeval.py` checks the MD5 of the Zenodo record.

### 2.6 Check every download against SOURCES.json

```bash
.venv/bin/python -I - <<'EOF'
import hashlib, json, pathlib
for d in ("exathlon", "ibmconsole", "nab", "mscloud", "rcaeval"):
    for f in json.loads(pathlib.Path(f"data/processed/{d}/SOURCES.json").read_text())["files"]:
        p = next(pathlib.Path(f"data/raw/{d}").rglob(f["file"]), None)
        h = p and hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
        print("ok " if h in (f["sha256"], f.get("pinned_sha256")) else "BAD", d, f["file"])
EOF
```
Every line must start with `ok`.

## 3. Prepare the data

```bash
.venv/bin/python -I scripts/check_datasets.py         # -> results/datasets.csv (access, licence, label types)
.venv/bin/python -I scripts/prepare_exathlon.py
.venv/bin/python -I scripts/prepare_ibmconsole.py     # reads the 2.7 GB parquet; the slowest step
.venv/bin/python -I scripts/prepare_nab.py
.venv/bin/python -I scripts/prepare_mscloud.py
.venv/bin/python -I scripts/prepare_rcaeval.py
for d in exathlon ibmconsole nab mscloud; do .venv/bin/python -I scripts/prepare_drift_report.py $d; done
.venv/bin/python -m pytest -q tests/test_data_*.py
```
Output: `data/processed/{dataset}/` (series, labels, changes, rootcause, metrics parquet files, `prepare_report.csv`,
`drift_placement.csv`). Every cleaning step is in `data/processed/README.md`. Benign drift is injected at load time
(`src/drift_inject.py`, `configs/drift.yaml`, seeded), never written to disk. RCAEval is never drift-injected.

## 4. Experiment grid

`analysis/grid.yaml` defines the grid: 4 datasets x 2 detectors x drift {none, mixed} x 5 seeds x methods.
One runner per dataset; run them at the same time in separate terminals. Runs are resumable: a run whose
`COMPLETE` file matches the current configuration, code and data is skipped.

```bash
# required studies (main, frozen, headline): 380 runs per shard
nice .venv/bin/python -I scripts/run_all.py run --shard exathlon   --workers 4 --mps-slots 1
nice .venv/bin/python -I scripts/run_all.py run --shard ibmconsole --workers 7 --mps-slots 4
nice .venv/bin/python -I scripts/run_all.py run --shard mscloud    --workers 3 --mps-slots 1
nice .venv/bin/python -I scripts/run_all.py run --shard nab        --workers 2 --mps-slots 1

# optional studies (ablations and threshold sensitivity): 880 runs over all shards
nice .venv/bin/python -I scripts/run_all.py run --workers 4 --mps-slots 1 --study ablation_mask \
    drop_spread drop_coherence drop_persistence drop_kswin sens_q95 sens_q995 sens_delay3 sens_delay12

# post-hoc gate threshold (internal review round 1 M4), Exathlon and IBM; run through scripts/run_variant.py
nice .venv/bin/python -I scripts/run_all.py run --workers 4 --mps-slots 1 --study thr50 thr50_nomask

# RQ4 timing: on an otherwise IDLE machine, one run at a time, autoencoder on CPU (24 runs)
.venv/bin/python -I scripts/run_all.py run --shard exathlon --study rq4_cputime rq4_cputime_iforest \
    --workers 1 --mps-slots 0
```
Add `--dry-run` to any of them to see what would run. `scripts/run_all.py project --workers 4 --mps-slots 1`
projects the run time from finished runs. Single run: `scripts/run_experiment.py configs/runs/example.yaml --set key=value`.

Output: `results/{dataset}/{method}/{detector}/{drift}-{variant}/seed{n}/` with `windows.parquet`, `episodes.parquet`,
`decisions.parquet`, `runtime.parquet`, `faithfulness.parquet`, `alerts.jsonl`, `config.yaml`, `manifest.json` and
`COMPLETE` (written last: hashes of configuration, code and data). A failed run leaves `FAILED.txt` and
`results/_failures/{run}.json`.
The record of which code made a run is the file checksums in `manifest.json` and `COMPLETE`, not its `git` field: runs made before tag `paper-r2` show an earlier commit with dirty=true, but their checksums match the files at `paper-r2`.

### RQ3 on RCAEval (scored case by case)

```bash
nice .venv/bin/python -I scripts/run_rcaeval.py                 # = --systems OB SS TT --seeds 0 1 2 3 4
                                                                #   --detectors iforest conv_ae zscore --results-root results
```
Output: `results/rcaeval/{iforest,conv_ae}/seed{0-4}/` and `results/rcaeval/zscore/seed0/` (deterministic), each with
`cases.parquet` (hit@1/@3 of the attribution ranking and of the same-window |z| ranking), `deletion.parquet`
(deletion test of the alarmed window: top-k attributed vs top-k |z| vs random metrics, k = 1, 3; not for zscore),
`config.yaml`, `manifest.json` and `COMPLETE`; plus `summary.csv` and `deletion_summary.csv`. Complete runs are
skipped (`--force` reruns them). Single-threaded; several processes with different `--detectors`/`--seeds` can run
at once.

## 5. Analysis

```bash
nice .venv/bin/python -m analysis.make_all          # refuses while required runs are missing or stale
.venv/bin/python -I paper/tables/build.py           # analysis/tables/*.csv -> paper/tables/*.tex
.venv/bin/python -I -m analysis.reviewer_checks     # extra figures for the revision -> analysis/tables/reviewer_checks.csv
```
`make_all` writes `analysis/tables/*.csv`, `analysis/figures/*.pdf` and `coverage.csv` (state of every run). With
`--partial` or `--draft DIR` it writes marked provisional outputs instead.

Version 1.1.0 fixes how RQ1 reads a baseline's verdict when the window at the decision age is quiet: the
verdict of the episode's last alarmed window is kept (`src/metrics.py:episode_scores`). This changes only the accuracy
columns of `rq1_drift_vs_incident*.csv`; AUCs and all other tables are unchanged.

Version 1.2.0 adds the analyses requested in the external review (Supplementary Section S4 of the paper):

```bash
PYTHONPATH=. .venv/bin/python -m analysis.revision_extras --jobs 8       # reanalyses of saved runs -> analysis/tables/revision_*.csv
PYTHONPATH=. .venv/bin/python -m analysis.rcaeval_normalized --jobs 8    # RCAEval, services ranked by mean (about 20 min)
.venv/bin/python scripts/run_revision.py --grid --workers 6 --mps-slots 2  # 200 reruns -> results/revision/ (about 1.5 h)
PYTHONPATH=. .venv/bin/python -m analysis.revision_runs --jobs 8         # -> analysis/tables/revision_runs_rq{1,2}.csv
```
`scripts/run_revision.py` patches the released code in its own process only (grouped tuning folds, thresholds over
every 4th window, RawSig on four window statistics) and records the patch in each run's `manifest.json`; the
short-window IBM runs need no patch. The main grid and its identities are unchanged.

Version 1.3.0 adds further operating conditions (Supplementary Section S4.3 of the paper): stricter alarm thresholds,
smaller gate minimums, and coordinated or staged benign drift (`configs/drift_coupled.yaml`, `scripts/coupled_drift.py`):

```bash
.venv/bin/python scripts/run_revision2.py --grid --workers 14 --mps-slots 5   # 760 runs -> results/revision2/ (about 2.5 h)
PYTHONPATH=. .venv/bin/python -m analysis.revision2 --jobs 14                 # -> analysis/tables/revision2_*.csv (about 1 min)
.venv/bin/python -I paper/tables/build.py                                      # the tables (also reads results/rcaeval/, section 4)
```
`analysis.revision2` also needs the main grid and the version 1.2.0 reruns, and refuses to run if one of the 760 runs is
missing. The settings and what was known when they were chosen are listed in `scripts/run_revision2.py` and in
Supplementary Section S1. The main grid is again unchanged.

VUS-PR (`src/metrics.py:vus_pr`) uses a buffer of up to window/stride = 4 windows and trapezoids; its values are
not comparable with those of the TSB-UAD code.

## 6. Paper

```bash
cd paper && tectonic main.tex && tectonic supplementary.tex && cd -
```

## 7. Expected run time and disk (Apple M5 Pro, 18 cores, 64 GB, measured 2026-12-12)

| Step | Wall time | Notes |
|---|---|---|
| Required grid, 4 shards in parallel | about 5.5 h | per log: exathlon 192 min (4 workers), nab 178 min (2), mscloud 264 min (3); ibmconsole restarted once, the last part 151 min |
| Optional studies | 58-140 min per shard group | run beside each other |
| RQ4 timing, idle CPU | 24 runs, one at a time | |
| RCAEval, all jobs | see `wall_seconds` in each `results/rcaeval/*/seed*/manifest.json` | |
| `make_all` | about 40 min | single process |

Disk: `data/raw/` 4.2 GB, `data/processed/` 0.16 GB, `results/` 7.4 GB (IBM 5.6 GB), `.venv` 1.2 GB.

## 8. `episodes.parquet`: one row per alarm episode

An episode is a run of alarmed windows; it closes after `episode_gap` (3) windows without an alarm.

| Column | Meaning |
|---|---|
| `entity`, `episode_id` | entity name; episode number within the entity |
| `onset`, `last_alarm` | window index of the first and of the last alarm |
| `start`, `onset_time`, `end` | start of the onset window; end of the onset window; end of the last alarmed window |
| `n_alarms` | alarmed windows in the episode |
| `decision_idx`, `decision_time` | window and time at which the policy gave its verdict |
| `page_time` | first time the episode paged an operator (NaT: never paged) |
| `verdict` | `drift`, `incident`, `undecided` or `none` (no verdict) |
| `p_drift`, `signature` | gate probability of drift; the signature features as JSON (spread, coherence, persistence, change_alignment, kswin) |
| `top_metrics`, `top_values`, `top_services`, `top_source` | top-3 attributed metrics, their attribution, top services; `onset_window` or `policy` (mean over the episode at decision) |
| `judged_end` | end of the window `decision_delay` (6) windows after onset: the last data a verdict may use |
| `score`, `threshold`, `model_version` | onset window score, threshold in force, detector version (0 = before any refit) |
| `closed_by` | `gap`, `refit` (closed when the detector was refitted) or `end_of_stream` |
| `label_ids`, `change_ids`, `downtime_ids` | incident labels, benign changes (documented or injected) and downtimes overlapping the WHOLE episode |
| `truth_incident`, `truth_drift`, `truth_downtime` | the three lists above, non-empty |
| `truth` | class over the whole episode, `start` to `end`: drift, incident, both, neither, downtime, incident+downtime |
| `truth_at_decision` | the same class, over `start` to `judged_end` only: what was true when the verdict was due |

The headline (RQ1, design decision C1) uses `truth_at_decision`, fixed beforehand as primary: a long episode can
meet later events that the gate could not have seen. `truth` is reported as a sensitivity row (`truth_basis` in
`analysis/tables/rq1_headline.csv`). Truth columns are joined after the stream has finished; no policy reads them.

## 9. Dataset licences

| Dataset | Licence | Consequence |
|---|---|---|
| Exathlon | data CC BY-NC-SA 4.0 (code Apache-2.0) | derived files (`data/processed/exathlon`, `results/exathlon`) only non-commercially, with credit, under the same licence; parquet files are not committed |
| IBM Console | CC BY 4.0 (Zenodo) | redistribution with credit |
| NAB | MIT (no separate data licence) | with the MIT notice |
| Microsoft Cloud Monitoring | MIT (no separate data licence) | with the MIT notice |
| RCAEval | CC BY 4.0 on Zenodo; MIT on GitHub | with credit |

Details and sources: `results/datasets.csv`.

## About this release

This repository holds the code, configurations, analysis tables and figures behind the paper. Internal planning notes
and review notes are not included. Comments that pointed to those notes were reworded, so a few files (among them
`src/adapt.py` and `scripts/run_variant.py`) differ from the versions recorded in the run manifests by comments and one metadata label only:
no computation changed, but their SHA-256 differs from the checksum in a manifest. The run identities named in this
README (tags `grid-v1`, `paper-r2`) refer to the author's working repository; this release corresponds to `paper-r2`.
