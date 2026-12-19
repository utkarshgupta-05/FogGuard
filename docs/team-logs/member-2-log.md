# Member 2 Work Log

- **Member Number:** Member 2
- **Role:** AI/ML Prediction Engine
- **Assigned Task IDs:** `FG-011` to `FG-017`
- **Assigned Branch:** `feature/member-2-ml`
- **Last Updated:** 2026-12-19

---

## Tasks Completed
- None yet.

## Tasks in Progress
- Not started (awaiting backend foundation `FG-006`–`FG-010` and `feature/member-2-ml` branch setup).

## Files Created or Modified
- None yet.

## Tests Executed and Actual Results
- None executed yet.

## Git Commits and Pull Request Links
- None yet.

## Technical Decisions
- None recorded yet. Will implement `2_hist_segment_adj_persistence` for validated horizons `H1`, `H3`, `H6` (`H12` remains experimental) without weather features in v1 delay regression.

## Proposed Decisions Awaiting Approval
- Review and confirm `Contract 3 — Delay Prediction` in `docs/TEAM_API_CONTRACTS.md`.

## Blockers
- Waiting for `FG-006`–`FG-010` backend foundation and data loading structure before integrating prediction modules.

## Dependencies on Other Members
- **Member 1:** Python environment (`FG-007`), dataset loader (`FG-009`), and API contract alignment.
- **Member 3:** Ordered route sequence & historical replay boundaries (`FG-018`–`FG-021`).

## Next Steps
1. Clone repository, track `origin/feature/fogguard-mvp`, and create branch `feature/member-2-ml` using `docs/TEAM_MEMBER_SETUP.md`.
2. Review `FogGuard-Data-Audit/task4_report.md` and `FogGuard-Data-Audit/scripts/16_task4_experiments.py`.
3. Review draft `Contract 3 — Delay Prediction` in `docs/TEAM_API_CONTRACTS.md`.

---

## FG-011 Audit & Review Update — 2026-12-19

- **Status:** `FG-011` = **`IN PROGRESS`** *(inspection-only audit complete; not yet closed pending formal team sign-off and dataset strategy).*
- **Branch:** `feature/member-2-ml` (base commit `ef5c53a`)
- **Tests Executed:** None (inspection-only audit; no code executed, no packages installed).
- **Files Modified:** `docs/team-logs/member-2-log.md` only. No source code, central documentation, or API contracts modified. No commits or pushes performed.

### 1. FG-011 Task 4 Implementation Audit Findings
- **Audit Scope Completed:** Inspected project docs (`IMPLEMENTATION_PLAN.md`, `IMPLEMENTATION_LOG.md`, `GITHUB_WORKFLOW.md`, `TEAM_COLLABORATION.md`, `TEAM_MEMBER_SETUP.md`, `TEAM_API_CONTRACTS.md`, `DATA_SETUP.md`, `backend/README.md`, `FogGuard-Data-Audit/README.md`), Task 4 reports (`task4_report.md`, `task3_prediction_time_audit.md`), scripts (`14_build_task4_multihorizon_dataset.py`, `16_task4_experiments.py`, `common.py`), audit JSON (`audit_task4_multihorizon.json`), and tracked Task 4 CSV outputs.
- **Validated Model:** `2_hist_segment_adj_persistence` (`curr_dep_delay_min + hist_horizon_delta_median`), using `(horizon, train_number, curr_station, target_station)` delta history with minimum sample threshold `dpos >= 3` and zero weather features.
- **Validated MVP Horizons:** `H1`, `H3`, `H6`.
- **Experimental Horizon:** `H12` remains experimental only and must not be exposed as a validated v1 production horizon.
- **Task 4 Benchmark Results (`2_hist_segment_adj_persistence`, chronological 3-fold rolling-origin test set):**
  - `H1` *(after origin fix, `n=4,651`, 80 journeys)*: MAE `4.53` min (`RMSE 10.19`, `MedAE 2.00`, `Bias -1.88`)
  - `H3` *(`n=4,012`, 80 journeys)*: MAE `11.87` min (`RMSE 22.11`, `MedAE 6.00`, `Bias -4.69`)
  - `H6` *(`n=2,898`, 79 journeys)*: MAE `18.66` min (`RMSE 29.75`, `MedAE 12.00`, `Bias -6.14`)
- **Historical Leakage Prevention Findings:**
  - `np.searchsorted(dts, t_ns, side="left")` strictly enforces `prior.target_actual_arrival_utc < prediction_issue_time_utc` (`t_pred_utc = curr_station.actual_departure_utc`), preventing multi-day overlap and self-leakage.
  - Zero intermediate actuals between `curr_station` and `target_station` are used.
  - 3 chronological rolling-origin folds (`Nov 16–23`, `Nov 24–Dec 2`, `Dec 3–12`) with deterministic station/train ID mappings (no target encoding).
  - Weather leakage audit confirmed `noaa_negative_age_count == 0` and `genuine_archived_forecast_matched_rows == 0`; `retro_era5_*` is flagged `is_retrospective_only=True` and excluded from v1 live/replay predictions.
  - Runtime leakage assertions/guards remain to be implemented in `FG-016`.
- **Sparse-History Gap Identified:** Task 4 evaluation (`core_req`) dropped rows with `NaN` `hist_horizon_delta_median` (`dpos < 3`) and other required columns (including `retro_era5_temp_c`), so sparse-history fallback was not implemented or benchmarked in Task 4.
- **Minor Reference Discrepancy Noted (preserved untouched):** `task4_report.md` line 92 lists `43.26 (-20.91)` for `H12 FG/BR` retro-ERA5 XGB; in `task4_weather_comparison.csv` line 63, `-20.91` is `mae_diff_vs_persistence` while actual `bias_min` is `-20.87`. Also `audit_task4_multihorizon.json` recorded `forecast_snapshot_files_found: 1` prior to the second sample snapshot.

### 2. Missing Dataset Dependencies & Environment Notes (Fresh Clone)
- Excluded ~280 MB datasets (`.gitignore`) are **not present** in this fresh clone: `indian_railway_data/{stations.json, trains.json}`, `rstgcn/*`, `india_geodata/*`, `hf_delays/*` (including `ntes_up_bihar_candidates.parquet`), `era5_grid/*`, `noaa_ghcnh/noaa_oct_dec_2026_cleaned.parquet`, `task3_causal_dataset.parquet`, `task4_multihorizon_dataset.parquet`, and `improved_joined_dataset.csv`.
- Root `README.md` is not present yet (deferred to `FG-045`).
- Setup docs (`DATA_SETUP.md`, `TEAM_MEMBER_SETUP.md`, `GITHUB_WORKFLOW.md`, `FogGuard-Data-Audit/README.md`) use Windows PowerShell examples, whereas Member 2 is working on Ubuntu Linux.
- Backend foundation (`FG-007`–`FG-010`) is not yet merged to `feature/fogguard-mvp`.

### 3. Integration Lead Engineering Review Received — Approved-in-Principle Refinements
*(Engineering review received; formal team sign-off still pending.)*
- Organize ML modules under `backend/app/services/ml/` (with mirrored tests under `backend/tests/ml/`).
- Add internal `types.py` defining typed ML request/response structures decoupled from `app/schemas/`.
- Inject historical completed-run data into `history_index.py` (no hardcoded paths to `FogGuard-Data-Audit/data_cache/`).
- Normalize station codes (uppercase/trim + `STATION_ALIASES` `AYC`/`FD`, `DDU`/`MGS`) and train identifiers (`clean_train_number`) at the index boundary.
- Sparse-history fallback policy:
  - `3+` strictly prior samples: `2_hist_segment_adj_persistence`.
  - `0–2` strictly prior samples: raw persistence, explicitly labeled `persistence_fallback` with exact sample count and reason in `limitations[]`.
  - Target station out of range or missing current departure delay: return unavailable (`available: false`, `predicted_delay_min: null`, `prediction_method: "unavailable"`).
- Preserve origin-segment handling (`is_origin_segment = 1`, `curr_arr_delay_min = None` allowed when departure delay is reported).
- Separate sparse-history fallback unit tests (`dpos = 0, 1, 2`) from Task 4 CSV parity tests (`core_req`, `dpos >= 3`).

### 4. Pending Decisions Blocking Closure / Integration
- Formal `Contract 3 — Delay Prediction` approval by Members 1, 3, and 4 (currently `DRAFT — NOT YET APPROVED`).
- Final API request/response schema (including mandatory/echoed `prediction_issue_time_utc`, 1-based stop `sequence` vs Task 4's 0-based `seq`, station reference agreement validation, `prediction_method` enum, HTTP `422` for `H12`, and `current_observed_dep_delay_min` nullability).
- Dataset regeneration (scripts `01`–`14`) vs offline archive strategy on Ubuntu Linux for `FG-017` parity testing.
- `FG-011` remains **`IN PROGRESS`** until coordination decisions are finalized and recorded.

---

## FG-012 Implementation Update — 2026-12-19

- **Status:** `FG-012` = **implemented; locally tested; pending integration review** *(local commit authorized by Member 1; not pushed, not merged, not integrated yet).*
- **Branch:** `feature/member-2-ml` (base commit `ef5c53a`)
- **Files Created:**
  - `backend/app/services/ml/__init__.py`
  - `backend/app/services/ml/constants.py`
  - `backend/app/services/ml/history_index.py`
  - `backend/app/services/ml/predictor.py`
  - `backend/app/services/ml/types.py`
  - `backend/tests/ml/__init__.py`
  - `backend/tests/ml/test_h1_predictor.py`
- **Other Files Modified:** `docs/team-logs/member-2-log.md` only (preserving all earlier `FG-011` entries intact). No shared API contracts, dependency manifests, Task 4 scripts/data, or other members' files were modified.

### Implementation Summary
- **Scope (`H1` only):** Implemented `H1Predictor` and causal `HistoryIndex` using the validated Task 4 historical segment-adjusted persistence methodology (`2_hist_segment_adj_persistence`). Rejects `H3`, `H6` (deferred to `FG-013`/`FG-014`), `H12` (with explicit experimental notice), and unknown horizons with `ValueError`.
- **Historical delta formula & grouping:** `target_arr_delay_min - curr_dep_delay_min`, grouped by `(horizon, train_number, curr_station, target_station)`.
- **Strict causal cutoff & timestamp normalization:** Rejects naive or unparseable timestamps and normalizes timezone-aware inputs to UTC `int64` nanoseconds (`as_unit("ns")`, retaining `pd.Timestamp` during `from_dataframe` ingestion). Queries use `np.searchsorted(ts_arr, issue_ns, side="left")` so historical `target_actual_arr_utc` timestamps are strictly earlier than `prediction_issue_time_utc`.
- **Sample threshold & fallback:** Uses median adjustment (`current_observed_dep_delay_min + median(prior_deltas)`) when at least 3 strictly prior samples exist; falls back to raw persistence (`current_observed_dep_delay_min`, labeled `persistence_fallback` with sample count recorded in `limitations[]`) for 0–2 samples.
- **Unavailable results:** Returns `available=False`, `predicted_delay_min=None`, `prediction_method="unavailable"` when `current_observed_dep_delay_min` is missing (`None`) or non-finite (`NaN`, `inf`, `-inf`), or when the target station is unavailable at the final stop (`current_sequence == total_stops`, `target_station=None`).
- **One-based sequence & origin support:** Enforces 1-based stop sequence numbering (`>= 1`), rejects zero/negative/boolean sequences and `current_sequence > total_stops`, rejects `target_station.sequence != current_sequence + 1`, and rejects contradictory non-null `target_station` at the final stop (`current_sequence == total_stops`) with `ValueError`. Origin segments (`current_sequence == 1` or `is_origin_segment=True`) succeed with `current_arr_delay_min=None`.
- **Identifier & duplicate validation:** Rejects `None`, `NaN`, `pd.NA`, `bool`, empty, and whitespace values in `horizon`, `train_number`, `curr_station`, and `target_station` (never producing literal `"NAN"`). Canonicalizes `journey_date` (`str`, `date`, `datetime`, `pd.Timestamp`) to `YYYY-MM-DD`; rejects duplicate `(segment, journey_date)`; allows distinct `journey_date` values sharing the same arrival UTC timestamp; retains conservative timestamp-based duplicate rejection when `journey_date` is missing on either colliding record (in both insertion orders). Boolean departure delays and non-finite historical delays raise `ValueError`.
- **Precision, sign & weather exclusion:** Keeps full floating-point precision internally (Task 4 offline parquet builder stores `np.round(..., 2)`); negative predictions (early arrivals) are not clamped to zero; weather columns in injected DataFrames are ignored and `uses_weather_features` is always `False`.
- **Architectural independence:** Uses only stdlib, `numpy`, and `pandas` (no FastAPI, Pydantic, repository, Member 3 replay, or `FogGuard-Data-Audit/scripts/common.py` imports).

### Tests Executed and Actual Results
- Command: `python3 -m pytest backend/tests/ml/test_h1_predictor.py -v` (`Python 3.14.4`, `pytest 9.2.0`)
- Result: **`74 passed, 0 failed`** (synthetic unit tests only; includes one unrelated `PytestDeprecationWarning` from globally installed `pytest_asyncio` regarding unset `asyncio_default_fixture_loop_scope`).

### Limitations & Deferred Work
- `FG-009` repository integration and upstream completed/reported-row filtering (`status == "completed"`, `departure_reported == True`, `arrival_reported == True`) remain to be checked against the finalized backend interfaces.
- `FG-016` same-journey clock-skew/self-leakage defense-in-depth guard remains deferred.
- `FG-017` parity validation against the Task 4 dataset remains pending local dataset and `pyarrow` availability.
- Station alias merging (`AYC`/`FD`, `DDU`/`MGS`) remains pending shared Member 1 / Member 3 approval; aliases are not activated.
- `Contract 3 — Delay Prediction` remains unapproved; no shared contract changes were made.
- The predictor does not claim report-availability-aware historical causality.

---

## FG-012 Integration Hardening Update — 2026-12-19

- **Status:** `FG-012` = **implemented; full `backend/.venv` suite passing (`105 passed`); local commit only; pending personal fork verification & PR authorization** *(not pushed, not merged).*
- **Branch:** `feature/member-2-ml` (preserving `130bf6d`, merge `d63f5c8`, and `445b218` untouched).

### 1. Direct Runtime Dependencies (`backend/requirements.txt`)
- Added compatible-release pins matching `backend/requirements.txt` conventions (no duplicate declarations, no unrelated version changes):
  - `numpy~=2.5.5`
  - `pandas~=3.1.2`
- **Rationale:** `numpy` and `pandas` are direct runtime dependencies of `backend/app/services/ml/history_index.py` (nanosecond UTC timestamp handling, `np.searchsorted`, `np.median`, DataFrame ingestion) and `adapter.py` (transitive via `history_index.py`); neither was installed directly or transitively by `FG-007` packages (`pyarrow==23.0.1` does not pull them in).
- **Installed & verified in `backend/.venv` (`CPython 3.14.4`):** `fastapi==0.168.3`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `pytest==9.2.0`, `httpx==0.29.0`, `pyarrow==23.0.1`, `numpy==2.5.5`, `pandas==3.1.2` (plus transitive `python-dateutil==4.0.0`, `tzdata==2026.6`).
- `python -m pip check`: **`No broken requirements found.`**

### 2. Repeated Directed Segment Handling
- **Internal schema adjustment only:** Added optional `curr_seq: int | None = None` and `target_seq: int | None = None` fields to internal dataclass `HistoricalSegmentRecord` in `backend/app/services/ml/types.py`. **No canonical `FG-009` schemas (`backend/app/schemas/railway.py`) or shared API contracts were modified.**
- **Occurrence uniqueness vs prediction grouping:**
  - Prediction aggregation key (`SegmentKey`) remains `(horizon, train_number, curr_station, target_station)`. Occurrence identity is strictly for uniqueness, **not** a new grouping dimension.
  - `(curr_seq, target_seq)` must be supplied together or both omitted; for `H1`, `target_seq` must equal `curr_seq + 1` (1-based integers `>= 1`).
  - Same segment + canonical `journey_date` with **distinct** `(curr_seq, target_seq)` pairs are retained separately and both contribute to historical median aggregation when strictly earlier than `prediction_issue_time_utc`.
  - Same segment + `journey_date` + `(curr_seq, target_seq)` is rejected as a true duplicate (`ValueError`).
  - Conservative guards preserved when `curr_seq`/`target_seq` or `journey_date` are omitted on either colliding record (symmetric in both insertion orders).
  - `HistoryIndex.from_dataframe` reads optional `curr_seq`/`target_seq` columns without changing `REQUIRED_HISTORY_COLUMNS`.
  - `adapter.py` forwards `curr_seq=curr.sequence` and `target_seq=target.sequence`.

### 3. Regression Tests Added
- `backend/tests/ml/test_h1_predictor.py`: `test_history_index_occurrence_identity_and_true_duplicates` (distinct occurrences retained in one segment bucket, DataFrame parity with optional sequence columns, true duplicate rejection, sequenced-vs-unsequenced collision in both orders, partial sequence pair and non-H1 sequence delta rejection).
- `backend/tests/ml/test_journey_adapter.py`:
  - `test_repeated_directed_segment_in_same_journey_retained_and_aggregated`
  - `test_repeated_directed_segment_strict_cutoff_and_threshold`

### 4. Exact Verification Results (`backend/.venv` from `backend/`, exit status `0` on all commands)
- `.venv/bin/python -m pytest tests/ml/test_h1_predictor.py -q`: **`75 passed in 0.86s`** (exit `0`)
- `.venv/bin/python -m pytest tests/ml/test_journey_adapter.py -q`: **`23 passed in 0.76s`** (exit `0`)
- `.venv/bin/python -m pytest tests/test_health.py -q`: **`3 passed, 1 warning in 0.21s`** (exit `0`; `StarletteDeprecationWarning` on `httpx` with `starlette.testclient`)
- `.venv/bin/python -m pytest tests/test_repositories.py -q`: **`4 passed in 0.37s`** (exit `0`)
- `.venv/bin/python -m pytest -v`: **`105 passed, 1 warning in 1.51s`** (exit `0`; `0` failed, `0` skipped, `0` errors)
- `.venv/bin/python -m compileall -q app tests`: **exit `0`**
- `.venv/bin/python -m pip check`: **`No broken requirements found.`** (exit `0`)

### 5. Remaining Limitations, Remote Status & Deferred Work
- `FG-016` (same-journey clock-skew / self-leakage defense-in-depth guard) remains **outstanding**.
- `FG-017` (full Task 4 dataset parity validation) remains **outstanding** (dataset absent locally).
- `Contract 3 — Delay Prediction` remains **`DRAFT — NOT YET APPROVED`**.
- Station alias merging (`AYC`/`FD`, `DDU`/`MGS`) remains inactive pending shared M1/M3 approval.
- Personal fork (`Pushkar881/FogGuard`) returned HTTP `404` on unauthenticated probe and HTTPS auth is not configured on this machine; only upstream `origin` (`https://github.com/utkarshgupta-05/FogGuard.git`) is configured. No push or PR created.
- No `FG-013`, `FG-014`, or `FG-015` work started.
- No report-availability-aware historical causality claim is made.

---

## FG-016 Leakage Safeguards Update — 2026-12-19

- **Status:** `FG-016` = **implemented; locally tested (`112 passed`); committed locally; pending integration review** *(not pushed, not merged).*
- **Branch:** `feature/member-2-ml` (preserving `130bf6d`, `d63f5c8`, `445b218`, and `f32b47b`).

### Safeguards Implemented
- **Same-journey self-leakage protection:** `HistoryIndex` now stores canonical `YYYY-MM-DD` `journey_date` values alongside arrival timestamps and deltas; `query_prior_deltas(..., exclude_journey_date=...)` filters out observations from the current journey, and `H1Predictor.predict()` passes `exclude_journey_date=journey_date`.
- **Clock-skew protection:** Added optional `curr_actual_dep_utc` to `HistoricalSegmentRecord` (forwarded by `adapter.py`) and rejected `target_actual_arr_utc < curr_actual_dep_utc` in both `HistoryIndex.from_records()` and `adapter.py`.
- **Leakage guard module:** Added `backend/app/services/ml/leakage_guard.py` (`validate_issue_time_utc`, `assert_strictly_prior_arrival`, `assert_no_clock_skew`, `is_same_journey`) with zero FastAPI/Pydantic imports.
- **Preserved invariants:** `searchsorted(..., side="left")` strict `<` cutoff, UTC nanosecond precision, 3-sample threshold, `persistence_fallback` for 0–2 samples, sequence-aware repeated-segment identity, unclamped negatives, and weather exclusion (`uses_weather_features=False`).
- **Causal limitation:** NTES Parquet lacks report publication timestamps; causality is strictly timestamp-based and does **not** claim report-availability-aware causality.

### Verification (`backend/.venv` from `backend/`)
- `tests/ml/test_h1_predictor.py`: **`75 passed in 0.84s`** (exit `0`)
- `tests/ml/test_journey_adapter.py`: **`23 passed in 0.72s`** (exit `0`)
- `tests/ml/test_leakage_guard.py`: **`7 passed in 0.75s`** (exit `0`)
- `tests/test_health.py`: **`3 passed, 1 warning in 0.20s`** (exit `0`; `StarletteDeprecationWarning`)
- `tests/test_repositories.py`: **`4 passed in 0.36s`** (exit `0`)
- Full suite (`python -m pytest -q`): **`112 passed, 1 warning in 1.92s`** (exit `0`)
- `python -m compileall -q app tests`: **exit `0`**
- `python -m pip check`: **`No broken requirements found.`** (exit `0`)

### Deferred
- `FG-017` Task 4 dataset parity validation remains outstanding pending dataset availability.
- `Contract 3` remains `DRAFT`; station alias merging remains inactive pending M1/M3 approval.

---

## FG-017 Task 4 Parity Validation Update — 2026-12-19

- **Status:** `FG-017` = **real dataset parity BLOCKED / UNVERIFIED** (excluded ~280 MB datasets absent locally); **synthetic formula & rounding-tolerance parity PASSED (`113 passed` total)**.
- **Dataset discovery:** `task4_multihorizon_dataset.parquet` and `ntes_up_bihar_candidates.parquet` are absent in this clone (excluded via `.gitignore`); only Task 4 scripts, `task4_report.md`, `task4_*.csv`, `audit_task4_multihorizon.json`, and 2 small forecast snapshot parquets exist locally.
- **Artifacts added:**
  - `backend/tests/ml/fixtures/synthetic_task4_h1_reference.json` *(labeled `SYNTHETIC_REFERENCE_FIXTURE`)*
  - `backend/tests/ml/test_task4_parity_synthetic.py`
  - `docs/FG-017_TASK4_PARITY_REPORT.md`
- **Verification (`backend/.venv` from `backend/`):**
  - `.venv/bin/python -m pytest -q`: **`113 passed, 1 warning in 1.96s`** (exit `0`; `StarletteDeprecationWarning`)
  - `.venv/bin/python -m compileall -q app tests`: **exit `0`**
  - `.venv/bin/python -m pip check`: **`No broken requirements found.`** (exit `0`)

---

## Integration Readiness Audit Update — 2026-12-19

- **Deliverable:** Created `docs/ML_INTEGRATION_READINESS.md` covering Member 3's 9 predictor questions, `H1`/`H3`/`H6` horizon semantics, `FG-016` same-day journey identity audit, replay/weather ownership boundaries, `FG-009` schema compatibility, and required M1/M3 approvals.
- **Verification (`backend/.venv` from `backend/`):** `113 passed, 1 warning in 1.94s`, `compileall` exit `0`, `pip check` exit `0`.
- **Status:** `Contract 3` remains `DRAFT`; `FG-013`/`FG-014`/`FG-015` not started; real `FG-017` dataset parity remains unverified.
