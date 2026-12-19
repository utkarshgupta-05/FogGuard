# FogGuard — ML Integration Readiness & Interface Audit

**Date:** 2026-12-19  
**Owner:** Member 2 (AI/ML Prediction Engine)  
**Branch:** `feature/member-2-ml`  
**Contract Status:** `Contract 3 — Delay Prediction` remains **`DRAFT — NOT YET APPROVED`**

---

## 1. Responses to Member 3's Nine Predictor Questions

| # | Question | Status | Evidence & Policy |
| :-: | :--- | :--- | :--- |
| 1 | **Exact required fields for a valid departure-delay anchor** | **CONFIRMED** | `PredictionRequest` (`backend/app/services/ml/types.py`): `train_number`, `journey_date`, `current_station_code`, `current_sequence >= 1`, `total_stops >= 1`, `target_station` (`StationRef` with `sequence == current_sequence + 1`), `current_observed_dep_delay_min` (finite float), and timezone-aware `prediction_issue_time_utc`. `current_arr_delay_min=None` is permitted (origin segment). |
| 2 | **Deriving departure delay from scheduled/actual timestamps when source delay is missing** | **PROPOSED — REQUIRES TEAM APPROVAL** | `H1Predictor` does **not** derive delays from timestamps; if `current_observed_dep_delay_min` is `None` or non-finite, it returns `available=False`, `prediction_method="unavailable"`. **Proposal:** Replay/API layer may derive `(actual_departure - scheduled_departure)` in minutes only when `departure_reported is True` and both timestamps are timezone-aware; never derive from unreported/estimated timestamps. |
| 3 | **H1/H3/H6: historical observation positions vs commercial stop positions** | **CONFIRMED** | Task 4 (`14_build_task4_multihorizon_dataset.py`) and `H1Predictor` use **1-based commercial stop positions** (`target_station.sequence == current_sequence + horizon_stops`). |
| 4 | **How missing intermediate stations affect prediction horizons** | **CONFIRMED (H1) / PROPOSED (H3/H6)** | `adapter.py` skips non-adjacent pairs (`target.sequence != curr.sequence + 1`) so an `H2+` gap is never mislabeled as `H1`. **Proposal for `H3`/`H6`:** Resolve `target_station` at `current_sequence + h` along the canonical commercial route; missing/unreported intermediate stops do not block prediction (zero intermediate actuals are used), but if the target stop itself is missing/unreported in historical data, that historical sample is excluded. |
| 5 | **Minimum historical sample requirements & fallback** | **CONFIRMED** | Minimum **`3`** strictly prior eligible observations (`MIN_HIST_SAMPLES = 3`) for `2_hist_segment_adj_persistence`. With **`0–2`** eligible samples, uses raw persistence (`persistence_fallback`, `predicted_delay_min = current_observed_dep_delay_min`). |
| 6 | **Prediction issue-time semantics when a departure report arrives late** | **CONFIRMED (Limitation)** | NTES Parquet has **no** report publication timestamp (`JourneyStopObservation.report_published_at` is `None`). Cutoff is strictly `prior.target_actual_arr_utc < prediction_issue_time_utc`. **No report-availability-aware causality is claimed.** |
| 7 | **Can incomplete journeys contribute historical observations?** | **CONFIRMED** | **No** in `adapter.py`: `journey.status` must equal `"completed"` (stripped, case-insensitive). Any other status returns `[]`. *(Changing this would require explicit M1/M3 approval.)* |
| 8 | **Expected station passage-time ownership for weather matching** | **CONFIRMED** | **Member 3 (Route/Replay layer)** owns station passage-time estimation. ML predictor does not compute passage times or consume weather. |
| 9 | **Availability of frozen prediction input/output fixtures** | **CONFIRMED** | **Synthetic** deterministic fixtures exist at `backend/tests/ml/fixtures/synthetic_task4_h1_reference.json`. **Real** frozen Task 4 fixtures do **not** exist locally (`task4_multihorizon_dataset.parquet` is absent in clone). |

---

## 2. H1 / H3 / H6 Horizon Semantics Policy *(No New Horizons Implemented Yet)*

- **Canonical route order & sequence:** `FG-009` (`HistoricalJourneyRepository`) reads raw Parquet `seq` as-is. `H1Predictor` and `adapter.py` require **1-based contiguous** commercial stop sequences (`>= 1`).
- **Repeated station visits & repeated directed segments:** Distinguished by `(horizon, train_number, journey_date, curr_seq, target_seq)` for uniqueness in `HistoryIndex`, while prediction aggregation remains grouped by `(horizon, train_number, curr_station, target_station)`.
- **Horizon target resolution (`H1`–`H6`):** Direct segment lookup keyed by `(horizon, train_number, curr_station, target_station)` per Task 4 (`14_build_task4_multihorizon_dataset.py`) — **not** multi-segment chaining of `H1` medians.
- **`H12`:** Remains **experimental** and rejected in v1 production endpoints.

---

## 3. `FG-016` Same-Day Journey Identity Audit

- **Current behavior:** `H1Predictor.predict()` passes `exclude_journey_date=journey_date` (`YYYY-MM-DD`) to `HistoryIndex.query_prior_deltas()`, excluding all observations from the same canonical `journey_date`.
- **Potential over-exclusion:** If a train ever ran two independent journeys on the same `start_date`, `exclude_journey_date` would exclude the other independent run. However, `FG-009` (`HistoricalJourneyRepository`) itself keys journeys by `(train_number, start_date)` (1 run per train per date), so no over-exclusion occurs under current `FG-009` semantics.
- **Potential self-leakage risk:** If `journey_date` is `None` on a historical record, `exclude_journey_date` cannot match it; protection relies on `target_actual_arr_utc < prediction_issue_time_utc`.
- **Minimal proposed solution (`PROPOSED — REQUIRES TEAM APPROVAL`):** Keep `(train_number, start_date)` as the canonical journey identity; if multi-run-per-day trains are ever added, introduce an optional `journey_id: str | None = None` on `HistoricalSegmentRecord` and `PredictionRequest`.

---

## 4. Replay & Weather Ownership Boundaries

- **ML predictor:** Consumes operational departure delay + causal historical segment deltas only (`uses_weather_features` is always `False`).
- **Weather advisory (Member 3):** Separate from numerical delay predictions; uses explicit station passage-time estimates owned by the route/replay layer.
- **Post-hoc evaluation (Member 3):** Actual future arrival observations (`arrival_reported is True`) are evaluation-only and never retrospectively invalidate an issued prediction.

---

## 5. Canonical Schema Compatibility (`FG-009` ↔ `FG-012`/`FG-016`)

- `backend/app/services/ml/adapter.py` converts `HistoricalJourneyRecord` / `JourneyStopObservation` (`backend/app/schemas/railway.py`) via duck-typed `Protocol`s without modifying `FG-009` schemas.
- **Verified compatible:** `train_number`, `start_date` (`date`), `status`, `sequence` (when 1-based), `station_code`, `actual_departure`, `departure_reported`, `departure_delay_min`, `actual_arrival`, `arrival_reported`, `arrival_delay_min`, `arrival_observation_type`.
- **Watch items:** `FG-009` does not reject naive datetimes on Parquet load (`adapter.py` enforces timezone-aware UTC and rejects naive timestamps) and does not re-index 0-based `seq` if a future Parquet uses 0-based `seq`.

---

## 6. Required Approvals & Unresolved Blockers

- **M1/M3 approvals needed:** Formal `Contract 3` sign-off; station alias policy (`AYC`/`FD`, `DDU`/`MGS`); confirmation of derived departure-delay policy (Q2) and completed-only history policy (Q7).
- **Blockers:** Real Task 4 dataset (`task4_multihorizon_dataset.parquet`) absent locally (`FG-017` real parity unverified); Member 3 route/replay/weather modules (`FG-018`–`FG-026`) not yet implemented.
