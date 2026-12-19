"""Framework-agnostic dataclasses for the FogGuard H1 delay predictor (FG-012)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

PredictionMethod = Literal[
    "2_hist_segment_adj_persistence",
    "persistence_fallback",
    "unavailable",
]


@dataclass(frozen=True)
class StationRef:
    """Reference to a commercial halt using 1-based sequence numbering."""

    sequence: int
    station_code: str
    station_name: str | None = None


@dataclass(frozen=True)
class HistoricalSegmentRecord:
    """Single completed historical observation injected into HistoryIndex.

    Represents one completed segment pair (curr_station -> target_station)
    whose arrival at target_station is confirmed.
    """

    horizon: str
    train_number: str
    curr_station: str
    target_station: str
    curr_dep_delay_min: float
    target_arr_delay_min: float
    target_actual_arr_utc: datetime
    journey_date: str | None = None
    curr_seq: int | None = None
    target_seq: int | None = None
    curr_actual_dep_utc: datetime | None = None


@dataclass(frozen=True)
class PredictionRequest:
    """Causal H1 prediction request anchored at current station departure."""

    train_number: str
    journey_date: str
    current_station_code: str
    current_sequence: int
    total_stops: int
    target_station: StationRef | None
    current_observed_dep_delay_min: float | None
    prediction_issue_time_utc: datetime
    horizon: str = "H1"
    current_arr_delay_min: float | None = None
    is_origin_segment: bool = False


@dataclass(frozen=True)
class PredictionResult:
    """Immutable H1 prediction output aligned with draft Contract 3 fields."""

    train_number: str
    journey_date: str
    current_station_code: str
    current_sequence: int
    target_station: StationRef | None
    horizon: str
    prediction_issue_time_utc: datetime
    predicted_delay_min: float | None
    prediction_method: PredictionMethod
    historical_sample_count: int
    historical_sample_min_required: int
    available: bool
    is_origin_segment: bool
    uses_weather_features: bool
    limitations: tuple[str, ...]
    historical_delta_median_min: float | None = None
