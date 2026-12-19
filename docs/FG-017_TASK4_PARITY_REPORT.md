# FogGuard FG-017 — Task 4 H1 Parity Validation Report

**Date:** 2026-12-19  
**Branch:** `feature/member-2-ml`  
**Status:** **Real dataset parity BLOCKED / UNVERIFIED** (excluded ~280 MB datasets absent in clone); **SYNTHETIC formula & rounding-tolerance parity PASSED**.

---

## 1. Reference Dataset Availability

- **Searched:** `FogGuard-Data-Audit/`, `data_cache/`, and all project subdirectories.
- **Present:** Task 4 scripts (`14_build_task4_multihorizon_dataset.py`, `16_task4_experiments.py`), `task4_report.md`, `audit_task4_multihorizon.json`, 6 `task4_*.csv` metric summaries, and 2 small Open-Meteo forecast snapshot parquets (`forecast_snapshot_20261218T043402Z.parquet`, `forecast_snapshot_20261218T044447Z.parquet`).
- **Missing (excluded by `.gitignore`):** `task4_multihorizon_dataset.parquet` (~2.1 MB), `ntes_up_bihar_candidates.parquet` (~17.1 MB), `stations.json`, `trains.json`, `era5_grid/`, `noaa_ghcnh/`.
- **Conclusion:** True Task 4 dataset parity against the 11,355 H1 supervised rows (`4,651` test rows) **remains unverified** until `task4_multihorizon_dataset.parquet` is regenerated or supplied locally.

---

## 2. Reference Methodology & Tolerance Policy

- **Method:** `2_hist_segment_adj_persistence` (`curr_dep_delay_min + median(prior_deltas)`), where `delta = target_arr_delay_min - curr_dep_delay_min`.
- **Grouping key:** `(horizon, train_number, curr_station, target_station)`.
- **Cutoff:** Strict `prior.target_actual_arr_utc < prediction_issue_time_utc` (`np.searchsorted(..., side="left")`) plus `FG-016` same-journey `exclude_journey_date` protection.
- **Threshold & fallback:** Minimum `3` eligible samples; `0–2` samples fall back to raw persistence (`persistence_fallback`).
- **Rounding tolerance policy:** Task 4 parquet stores `np.round(hist_delta_med, 2)`, whereas `H1Predictor` preserves full float precision internally. Parity comparisons allow `<= 0.005` min against rounded Task 4 parquet outputs and `<= 1e-12` against unrounded formula outputs.

---

## 3. Synthetic Parity Fixture & Results

- **Fixture:** `backend/tests/ml/fixtures/synthetic_task4_h1_reference.json` (explicitly labeled `SYNTHETIC_REFERENCE_FIXTURE`).
- **Test:** `backend/tests/ml/test_task4_parity_synthetic.py`
  - `15274` (`LKO->BBK`, `3` samples, fractional deltas): exact `34.222` min vs Task 4 rounded `34.22` min (`diff = 0.002 <= 0.005`).
  - `13010` (`MB->BE`, `3` samples, negative adjustment): exact `-7.0` min (unclamped).
  - `13020` (`GKP->SV`, `2` samples): `persistence_fallback` (`18.0` min).

---

## 4. Integration Risks & Decisions Requiring M1/M3 Approval

1. **Sequence numbering:** Task 4 uses `0`-based `seq`; `FG-012`/`FG-016` require `1`-based contiguous `sequence >= 1` (adapter skips sequence gaps).
2. **Station aliases (`AYC`/`FD`, `DDU`/`MGS`):** Inactive pending M1/M3 approval.
3. **Contract 3:** Remains `DRAFT — NOT YET APPROVED`.
4. **Report-availability causality:** NTES Parquet lacks report publication timestamps; causality is strictly timestamp-based.
