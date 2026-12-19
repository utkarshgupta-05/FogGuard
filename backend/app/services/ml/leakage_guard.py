"""Causal leakage and clock-skew safeguards for the FogGuard ML engine (FG-016).

Enforces:
- Strict UTC-aware timestamp validation (naive timestamps rejected).
- Strict causal cutoff: prior.target_actual_arr_utc < prediction_issue_time_utc.
- Clock-skew protection: target_actual_arr_utc >= curr_actual_dep_utc.
- Same-journey self-leakage protection via canonical YYYY-MM-DD journey_date.

Note: NTES Parquet does not provide a report publication timestamp; this module
enforces timestamp-based causality only and does NOT claim report-availability-aware causality.
"""

from __future__ import annotations

from datetime import datetime

from .history_index import (
    _normalize_optional_journey_date,
    to_utc_datetime,
    to_utc_ns,
)


def validate_issue_time_utc(value: object) -> datetime:
    """Validate prediction_issue_time_utc is timezone-aware and normalize to UTC."""
    return to_utc_datetime(value, "prediction_issue_time_utc")


def assert_strictly_prior_arrival(
    target_actual_arr_utc: object,
    prediction_issue_time_utc: object,
) -> None:
    """Raise ValueError unless target_actual_arr_utc < prediction_issue_time_utc."""
    arr_ns = to_utc_ns(target_actual_arr_utc, "target_actual_arr_utc")
    issue_ns = to_utc_ns(prediction_issue_time_utc, "prediction_issue_time_utc")
    if arr_ns >= issue_ns:
        raise ValueError(
            "Causal leakage detected: target_actual_arr_utc must be strictly earlier "
            "than prediction_issue_time_utc."
        )


def assert_no_clock_skew(
    curr_actual_dep_utc: object,
    target_actual_arr_utc: object,
) -> None:
    """Raise ValueError if target_actual_arr_utc precedes curr_actual_dep_utc."""
    dep_ns = to_utc_ns(curr_actual_dep_utc, "curr_actual_dep_utc")
    arr_ns = to_utc_ns(target_actual_arr_utc, "target_actual_arr_utc")
    if arr_ns < dep_ns:
        raise ValueError(
            "Clock skew / inconsistent timestamps: target_actual_arr_utc "
            "cannot precede curr_actual_dep_utc."
        )


def is_same_journey(
    record_journey_date: object,
    request_journey_date: object,
) -> bool:
    """Return True if both journey dates are present and canonically equal."""
    rec_jd = _normalize_optional_journey_date(record_journey_date)
    req_jd = _normalize_optional_journey_date(request_journey_date)
    if rec_jd is None or req_jd is None:
        return False
    return rec_jd == req_jd
