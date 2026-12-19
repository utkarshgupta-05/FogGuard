"""FogGuard ML prediction engine package (FG-012: H1 delay predictor)."""

from .constants import (
    DEFERRED_HORIZONS,
    EXPERIMENTAL_HORIZONS,
    HORIZON_H1,
    METHOD_HIST_ADJ_PERSISTENCE,
    METHOD_PERSISTENCE_FALLBACK,
    METHOD_UNAVAILABLE,
    MIN_HIST_SAMPLES,
    REQUIRED_HISTORY_COLUMNS,
    STATION_ALIASES_PENDING_APPROVAL,
    SUPPORTED_HORIZONS,
)
from .history_index import (
    HistoryIndex,
    normalize_horizon,
    normalize_station_code,
    normalize_train_number,
    to_utc_datetime,
    to_utc_ns,
    to_utc_timestamp,
)
from .predictor import H1Predictor
from .types import (
    HistoricalSegmentRecord,
    PredictionRequest,
    PredictionResult,
    StationRef,
)

__all__ = [
    "DEFERRED_HORIZONS",
    "EXPERIMENTAL_HORIZONS",
    "H1Predictor",
    "HORIZON_H1",
    "HistoricalSegmentRecord",
    "HistoryIndex",
    "METHOD_HIST_ADJ_PERSISTENCE",
    "METHOD_PERSISTENCE_FALLBACK",
    "METHOD_UNAVAILABLE",
    "MIN_HIST_SAMPLES",
    "PredictionRequest",
    "PredictionResult",
    "REQUIRED_HISTORY_COLUMNS",
    "SUPPORTED_HORIZONS",
    "STATION_ALIASES_PENDING_APPROVAL",
    "StationRef",
    "normalize_horizon",
    "normalize_station_code",
    "normalize_train_number",
    "to_utc_datetime",
    "to_utc_ns",
    "to_utc_timestamp",
]
