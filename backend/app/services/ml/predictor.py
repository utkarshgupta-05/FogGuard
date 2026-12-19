"""H1 delay predictor implementing validated Task 4 segment-adjusted persistence (FG-012).

Scope:
- H1 only (H3, H6 deferred to FG-013/FG-014; H12 remains experimental).
- Formula:
    * 3+ strictly prior completed observations:
        predicted_delay_min = current_observed_dep_delay_min + median(prior_deltas)
      where each prior_delta = target_arr_delay_min - curr_dep_delay_min.
    * 0–2 strictly prior completed observations:
        predicted_delay_min = current_observed_dep_delay_min (persistence_fallback).
    * Missing/non-finite current departure delay or unavailable target station:
        available = False, predicted_delay_min = None (unavailable).
- Preserves negative predictions (early arrivals) without clamping to zero.
- Preserves full floating-point precision internally (Task 4's offline parquet builder
  stores hist_horizon_delta_median rounded to 2 decimal places; parity checks belong to FG-017).
- Excludes all weather features in v1 (uses_weather_features is always False).
"""

from __future__ import annotations

import math

from .constants import (
    DEFERRED_HORIZONS,
    EXPERIMENTAL_HORIZONS,
    HORIZON_H1,
    METHOD_HIST_ADJ_PERSISTENCE,
    METHOD_PERSISTENCE_FALLBACK,
    METHOD_UNAVAILABLE,
    MIN_HIST_SAMPLES,
)
from .history_index import (
    HistoryIndex,
    normalize_horizon,
    normalize_station_code,
    normalize_train_number,
    to_utc_datetime,
)
from .types import PredictionRequest, PredictionResult, StationRef


def _validate_supported_horizon(horizon: str) -> str:
    norm = normalize_horizon(horizon)
    if norm == HORIZON_H1:
        return norm
    if norm in EXPERIMENTAL_HORIZONS:
        raise ValueError(
            f"Horizon {norm!r} is experimental and not supported in the v1 H1 predictor."
        )
    if norm in DEFERRED_HORIZONS:
        raise ValueError(
            f"Horizon {norm!r} is not yet implemented in FG-012 (H1 only)."
        )
    raise ValueError(f"Unsupported horizon {norm!r}. Only 'H1' is supported in FG-012.")


def _validate_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a 1-based integer >= 1, got {value!r}.")
    return value


def _validate_departure_delay(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"current_observed_dep_delay_min cannot be a boolean: {value!r}.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"current_observed_dep_delay_min must be numeric or None, got {value!r}."
        ) from exc
    if not math.isfinite(numeric):
        return None
    return numeric


class H1Predictor:
    """Stateless H1 delay predictor backed by an injected causal HistoryIndex."""

    def __init__(self, history_index: HistoryIndex) -> None:
        if not isinstance(history_index, HistoryIndex):
            raise TypeError(
                f"Expected HistoryIndex instance, got {type(history_index).__name__}."
            )
        self._history_index = history_index

    def predict(self, request: PredictionRequest) -> PredictionResult:
        """Compute a causal H1 arrival delay prediction for the next commercial stop."""
        horizon = _validate_supported_horizon(request.horizon)
        issue_utc = to_utc_datetime(
            request.prediction_issue_time_utc, "prediction_issue_time_utc"
        )
        train_no = normalize_train_number(request.train_number)
        curr_station = normalize_station_code(request.current_station_code)
        curr_seq = _validate_positive_int(request.current_sequence, "current_sequence")
        total_stops = _validate_positive_int(request.total_stops, "total_stops")
        if curr_seq > total_stops:
            raise ValueError(
                f"current_sequence ({curr_seq}) cannot exceed total_stops ({total_stops})."
            )
        journey_date = str(request.journey_date).strip()
        if not journey_date:
            raise ValueError("journey_date cannot be empty.")

        is_origin = bool(request.is_origin_segment or curr_seq == 1)

        # Reject contradictory target_station supplied at the final stop.
        if curr_seq == total_stops and request.target_station is not None:
            raise ValueError(
                f"target_station must be None at the final stop "
                f"(current_sequence={curr_seq}, total_stops={total_stops})."
            )

        # Target availability check (1-based sequence: H1 targets curr_seq + 1).
        if curr_seq + 1 > total_stops or request.target_station is None:
            return PredictionResult(
                train_number=train_no,
                journey_date=journey_date,
                current_station_code=curr_station,
                current_sequence=curr_seq,
                target_station=None,
                horizon=horizon,
                prediction_issue_time_utc=issue_utc,
                predicted_delay_min=None,
                prediction_method=METHOD_UNAVAILABLE,
                historical_sample_count=0,
                historical_sample_min_required=MIN_HIST_SAMPLES,
                available=False,
                is_origin_segment=is_origin,
                uses_weather_features=False,
                limitations=(
                    "Target station unavailable for H1 (end of route or missing next stop).",
                ),
            )

        target_seq = _validate_positive_int(
            request.target_station.sequence, "target_station.sequence"
        )
        if target_seq != curr_seq + 1:
            raise ValueError(
                f"H1 requires target_station.sequence == current_sequence + 1 "
                f"({curr_seq + 1}), got {target_seq}."
            )

        target_code = normalize_station_code(request.target_station.station_code)
        target_station = StationRef(
            sequence=target_seq,
            station_code=target_code,
            station_name=request.target_station.station_name,
        )

        # Missing or non-finite current departure delay -> unavailable (never coerce to 0.0).
        # Note: current_arr_delay_min=None is intentionally permitted (origin segment fix).
        curr_dep_delay = _validate_departure_delay(request.current_observed_dep_delay_min)
        if curr_dep_delay is None:
            return PredictionResult(
                train_number=train_no,
                journey_date=journey_date,
                current_station_code=curr_station,
                current_sequence=curr_seq,
                target_station=target_station,
                horizon=horizon,
                prediction_issue_time_utc=issue_utc,
                predicted_delay_min=None,
                prediction_method=METHOD_UNAVAILABLE,
                historical_sample_count=0,
                historical_sample_min_required=MIN_HIST_SAMPLES,
                available=False,
                is_origin_segment=is_origin,
                uses_weather_features=False,
                limitations=(
                    "Current station departure delay is missing or non-finite; "
                    "cannot issue H1 prediction.",
                ),
            )

        sample_count, median_delta = self._history_index.query_prior_deltas(
            horizon=horizon,
            train_number=train_no,
            curr_station=curr_station,
            target_station=target_code,
            prediction_issue_time_utc=issue_utc,
            exclude_journey_date=journey_date,
        )

        limitations: list[str] = []
        if sample_count >= MIN_HIST_SAMPLES and median_delta is not None:
            predicted_delay = curr_dep_delay + median_delta
            method = METHOD_HIST_ADJ_PERSISTENCE
            limitations.append(
                "En-route causal H1 prediction anchored at current departure; "
                "weather features excluded in v1."
            )
        else:
            predicted_delay = curr_dep_delay
            method = METHOD_PERSISTENCE_FALLBACK
            limitations.append(
                f"Only {sample_count} strictly prior completed observations found "
                f"(minimum {MIN_HIST_SAMPLES} required); used {METHOD_PERSISTENCE_FALLBACK}."
            )
            limitations.append("Weather features excluded in v1.")

        if is_origin:
            limitations.append(
                "Origin segment: arrival delay at origin is naturally absent and not required."
            )

        return PredictionResult(
            train_number=train_no,
            journey_date=journey_date,
            current_station_code=curr_station,
            current_sequence=curr_seq,
            target_station=target_station,
            horizon=horizon,
            prediction_issue_time_utc=issue_utc,
            predicted_delay_min=predicted_delay,
            prediction_method=method,
            historical_sample_count=sample_count,
            historical_sample_min_required=MIN_HIST_SAMPLES,
            available=True,
            is_origin_segment=is_origin,
            uses_weather_features=False,
            limitations=tuple(limitations),
            historical_delta_median_min=median_delta,
        )
