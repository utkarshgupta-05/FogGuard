"""SYNTHETIC Task 4 H1 parity tests for FG-017.

IMPORTANT:
These tests use a deterministic SYNTHETIC fixture derived from the documented
Task 4 formula (scripts 14 & 16) because task4_multihorizon_dataset.parquet and
ntes_up_bihar_candidates.parquet are absent in this clone. They verify formula
and rounding-tolerance parity, NOT real Task 4 dataset parity.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.services.ml import (
    H1Predictor,
    HistoryIndex,
    PredictionRequest,
    StationRef,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "synthetic_task4_h1_reference.json"

# Task 4 parquet stores np.round(hist_delta_med, 2); max rounding diff is 0.005 min.
TASK4_PARQUET_ROUNDING_TOL_MIN = 0.005
EXACT_FLOAT_TOL_MIN = 1e-12


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_synthetic_task4_h1_parity_cases() -> None:
    fixture = _load_fixture()
    assert fixture["_meta"]["label"] == "SYNTHETIC_REFERENCE_FIXTURE"

    df = pd.DataFrame(fixture["history_records"])
    predictor = H1Predictor(HistoryIndex.from_dataframe(df))

    for case in fixture["cases"]:
        req = PredictionRequest(
            train_number=case["train_number"],
            journey_date=case["journey_date"],
            current_station_code=case["curr_station"],
            current_sequence=case["curr_seq"],
            total_stops=case["total_stops"],
            target_station=StationRef(case["target_seq"], case["target_station"]),
            current_observed_dep_delay_min=case["curr_dep_delay_min"],
            prediction_issue_time_utc=pd.Timestamp(case["prediction_issue_time_utc"]).to_pydatetime(),
        )
        res = predictor.predict(req)

        assert res.available is True, case["name"]
        assert res.uses_weather_features is False, case["name"]
        assert res.historical_sample_count == case["expected_sample_count"], case["name"]
        assert res.prediction_method == case["expected_method"], case["name"]

        # Exact internal precision check
        assert res.predicted_delay_min == pytest.approx(
            case["expected_exact_predicted_delay_min"], abs=EXACT_FLOAT_TOL_MIN
        ), case["name"]
        # Task 4 rounded parquet parity check (<= 0.005 min)
        assert res.predicted_delay_min == pytest.approx(
            case["task4_rounded_predicted_delay_min"], abs=TASK4_PARQUET_ROUNDING_TOL_MIN
        ), case["name"]

        if case["expected_exact_delta_median_min"] is None:
            assert res.historical_delta_median_min is None
        else:
            assert res.historical_delta_median_min == pytest.approx(
                case["expected_exact_delta_median_min"], abs=EXACT_FLOAT_TOL_MIN
            )
            assert res.historical_delta_median_min == pytest.approx(
                case["task4_rounded_delta_median_min"], abs=TASK4_PARQUET_ROUNDING_TOL_MIN
            )
