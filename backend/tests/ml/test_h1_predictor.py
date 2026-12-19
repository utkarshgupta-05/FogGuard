"""Synthetic unit tests for FG-012 (H1 delay predictor)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import math
import subprocess
import sys

import pandas as pd
import pytest

from app.services.ml import (
    H1Predictor,
    HistoricalSegmentRecord,
    HistoryIndex,
    METHOD_HIST_ADJ_PERSISTENCE,
    METHOD_PERSISTENCE_FALLBACK,
    METHOD_UNAVAILABLE,
    MIN_HIST_SAMPLES,
    PredictionRequest,
    REQUIRED_HISTORY_COLUMNS,
    StationRef,
    normalize_horizon,
    normalize_station_code,
    normalize_train_number,
)

ISSUE_TIME = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
IST = timezone(timedelta(hours=5, minutes=30))


def _make_record(
    *,
    day_offset_hours: float = -24.0,
    curr_dep_delay: float = 20.0,
    target_arr_delay: float = 25.0,
    horizon: str = "H1",
    train_number: str = "15274",
    curr_station: str = "LKO",
    target_station: str = "BBK",
    target_actual_arr_utc: datetime | None = None,
    journey_date: str | None = None,
) -> HistoricalSegmentRecord:
    ts = (
        target_actual_arr_utc
        if target_actual_arr_utc is not None
        else ISSUE_TIME + timedelta(hours=day_offset_hours)
    )
    return HistoricalSegmentRecord(
        horizon=horizon,
        train_number=train_number,
        curr_station=curr_station,
        target_station=target_station,
        curr_dep_delay_min=curr_dep_delay,
        target_arr_delay_min=target_arr_delay,
        target_actual_arr_utc=ts,
        journey_date=journey_date,
    )


def _make_request(
    *,
    train_number: str = "15274",
    journey_date: str = "2026-12-10",
    current_station_code: str = "LKO",
    current_sequence: int = 18,
    total_stops: int = 47,
    target_station: StationRef | None = StationRef(19, "BBK", "Barabanki Junction"),
    current_observed_dep_delay_min: float | None = 30.0,
    prediction_issue_time_utc: datetime = ISSUE_TIME,
    horizon: str = "H1",
    current_arr_delay_min: float | None = 28.0,
    is_origin_segment: bool = False,
) -> PredictionRequest:
    return PredictionRequest(
        train_number=train_number,
        journey_date=journey_date,
        current_station_code=current_station_code,
        current_sequence=current_sequence,
        total_stops=total_stops,
        target_station=target_station,
        current_observed_dep_delay_min=current_observed_dep_delay_min,
        prediction_issue_time_utc=prediction_issue_time_utc,
        horizon=horizon,
        current_arr_delay_min=current_arr_delay_min,
        is_origin_segment=is_origin_segment,
    )


@pytest.mark.parametrize("n_samples", [0, 1, 2])
def test_sparse_history_uses_persistence_fallback(n_samples: int) -> None:
    records = [
        _make_record(
            day_offset_hours=-24.0 * (i + 1),
            curr_dep_delay=10.0,
            target_arr_delay=25.0,
            journey_date=f"2026-12-0{9 - i}",
        )
        for i in range(n_samples)
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(_make_request(current_observed_dep_delay_min=37.5))

    assert result.available is True
    assert result.prediction_method == METHOD_PERSISTENCE_FALLBACK
    assert result.predicted_delay_min == 37.5
    assert result.historical_sample_count == n_samples
    assert result.historical_sample_min_required == MIN_HIST_SAMPLES
    assert result.historical_delta_median_min is None
    assert result.uses_weather_features is False
    assert any(f"Only {n_samples}" in msg for msg in result.limitations)


def test_three_and_four_observations_use_hist_adj_persistence() -> None:
    # Deltas: +2, +4, +6 -> median = +4
    records_3 = [
        _make_record(day_offset_hours=-72, curr_dep_delay=10, target_arr_delay=12),
        _make_record(day_offset_hours=-48, curr_dep_delay=15, target_arr_delay=19),
        _make_record(day_offset_hours=-24, curr_dep_delay=20, target_arr_delay=26),
    ]
    p3 = H1Predictor(HistoryIndex.from_records(records_3))
    r3 = p3.predict(_make_request(current_observed_dep_delay_min=30.0))

    assert r3.available is True
    assert r3.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert r3.historical_sample_count == 3
    assert r3.historical_delta_median_min == pytest.approx(4.0)
    assert r3.predicted_delay_min == pytest.approx(34.0)
    assert r3.uses_weather_features is False

    # Add 4th delta: +10 -> sorted deltas [+2, +4, +6, +10] -> median = +5
    records_4 = records_3 + [
        _make_record(day_offset_hours=-12, curr_dep_delay=5, target_arr_delay=15),
    ]
    p4 = H1Predictor(HistoryIndex.from_records(records_4))
    r4 = p4.predict(_make_request(current_observed_dep_delay_min=30.0))

    assert r4.historical_sample_count == 4
    assert r4.historical_delta_median_min == pytest.approx(5.0)
    assert r4.predicted_delay_min == pytest.approx(35.0)


def test_median_outlier_resistance_and_full_precision() -> None:
    # Deltas: +1.111, +1.222, +1.333, +1.444, +500.0 -> median is +1.333 (not mean ~101.02)
    records = [
        _make_record(day_offset_hours=-120, curr_dep_delay=0.0, target_arr_delay=500.0),
        _make_record(day_offset_hours=-96, curr_dep_delay=10.0, target_arr_delay=11.111),
        _make_record(day_offset_hours=-72, curr_dep_delay=10.0, target_arr_delay=11.222),
        _make_record(day_offset_hours=-48, curr_dep_delay=10.0, target_arr_delay=11.333),
        _make_record(day_offset_hours=-24, curr_dep_delay=10.0, target_arr_delay=11.444),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(_make_request(current_observed_dep_delay_min=20.0))

    # Full float precision preserved internally (not rounded to 1.33).
    assert result.historical_delta_median_min == pytest.approx(1.333, abs=1e-9)
    assert result.predicted_delay_min == pytest.approx(21.333, abs=1e-9)


def test_negative_predicted_delay_not_clamped() -> None:
    records = [
        _make_record(day_offset_hours=-72, curr_dep_delay=10.0, target_arr_delay=-5.0),
        _make_record(day_offset_hours=-48, curr_dep_delay=10.0, target_arr_delay=-10.0),
        _make_record(day_offset_hours=-24, curr_dep_delay=10.0, target_arr_delay=-8.0),
    ]
    # Deltas: -15, -20, -18 -> median = -18
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(_make_request(current_observed_dep_delay_min=5.0))

    assert result.available is True
    assert result.predicted_delay_min == pytest.approx(-13.0)


def test_strict_equality_and_future_timestamp_exclusion() -> None:
    # 3 valid prior arrivals, 1 exact equality, 1 future (1 nanosecond after), 1 far future
    issue_ts = pd.Timestamp("2026-12-10T12:00:00.000000000Z")
    records = [
        _make_record(
            target_actual_arr_utc=pd.Timestamp("2026-12-08T12:00:00Z"),
            curr_dep_delay=0.0,
            target_arr_delay=2.0,
        ),
        _make_record(
            target_actual_arr_utc=pd.Timestamp("2026-12-09T12:00:00Z"),
            curr_dep_delay=0.0,
            target_arr_delay=4.0,
        ),
        _make_record(
            # 1 nanosecond strictly before issue time -> INCLUDED
            target_actual_arr_utc=issue_ts - pd.Timedelta(nanoseconds=1),
            curr_dep_delay=0.0,
            target_arr_delay=6.0,
        ),
        _make_record(
            # Exact equality -> EXCLUDED
            target_actual_arr_utc=issue_ts,
            curr_dep_delay=0.0,
            target_arr_delay=999.0,
        ),
        _make_record(
            # 1 nanosecond after issue time -> EXCLUDED
            target_actual_arr_utc=issue_ts + pd.Timedelta(nanoseconds=1),
            curr_dep_delay=0.0,
            target_arr_delay=888.0,
        ),
        _make_record(
            target_actual_arr_utc=issue_ts + timedelta(hours=5),
            curr_dep_delay=0.0,
            target_arr_delay=777.0,
        ),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(
        _make_request(
            current_observed_dep_delay_min=10.0,
            prediction_issue_time_utc=issue_ts,
        )
    )

    assert result.historical_sample_count == 3
    assert result.historical_delta_median_min == pytest.approx(4.0)
    assert result.predicted_delay_min == pytest.approx(14.0)


def test_multiday_overlap_leakage_prevented() -> None:
    # Yesterday's train started earlier (2026-12-09) but arrived at target_station
    # 2 hours AFTER today's issue time -> must be excluded (fixes Task 3 multi-day leak).
    records = [
        _make_record(
            journey_date="2026-12-06",
            target_actual_arr_utc=ISSUE_TIME - timedelta(hours=74),
            curr_dep_delay=0.0,
            target_arr_delay=3.0,
        ),
        _make_record(
            journey_date="2026-12-07",
            target_actual_arr_utc=ISSUE_TIME - timedelta(hours=50),
            curr_dep_delay=0.0,
            target_arr_delay=5.0,
        ),
        _make_record(
            journey_date="2026-12-08",
            target_actual_arr_utc=ISSUE_TIME - timedelta(hours=26),
            curr_dep_delay=0.0,
            target_arr_delay=7.0,
        ),
        _make_record(
            journey_date="2026-12-09",
            target_actual_arr_utc=ISSUE_TIME + timedelta(hours=2),
            curr_dep_delay=0.0,
            target_arr_delay=120.0,
        ),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(_make_request(current_observed_dep_delay_min=20.0))

    assert result.historical_sample_count == 3
    assert result.historical_delta_median_min == pytest.approx(5.0)
    assert result.predicted_delay_min == pytest.approx(25.0)


@pytest.mark.parametrize(
    "missing_delay",
    [None, float("nan"), float("inf"), float("-inf")],
)
def test_missing_or_nonfinite_departure_delay_returns_unavailable(
    missing_delay: float | None,
) -> None:
    records = [
        _make_record(day_offset_hours=-72, curr_dep_delay=0.0, target_arr_delay=5.0),
        _make_record(day_offset_hours=-48, curr_dep_delay=0.0, target_arr_delay=5.0),
        _make_record(day_offset_hours=-24, curr_dep_delay=0.0, target_arr_delay=5.0),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(_make_request(current_observed_dep_delay_min=missing_delay))

    assert result.available is False
    assert result.predicted_delay_min is None
    assert result.prediction_method == METHOD_UNAVAILABLE
    assert result.historical_sample_count == 0
    assert result.uses_weather_features is False


def test_origin_segment_with_missing_arrival_delay_succeeds() -> None:
    records = [
        _make_record(
            day_offset_hours=-72,
            curr_station="DLI",
            target_station="DSA",
            curr_dep_delay=10.0,
            target_arr_delay=12.0,
        ),
        _make_record(
            day_offset_hours=-48,
            curr_station="DLI",
            target_station="DSA",
            curr_dep_delay=10.0,
            target_arr_delay=14.0,
        ),
        _make_record(
            day_offset_hours=-24,
            curr_station="DLI",
            target_station="DSA",
            curr_dep_delay=10.0,
            target_arr_delay=16.0,
        ),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(
        _make_request(
            current_station_code="DLI",
            current_sequence=1,
            total_stops=47,
            target_station=StationRef(2, "DSA", "Delhi Shahdara"),
            current_observed_dep_delay_min=15.0,
            current_arr_delay_min=None,
            is_origin_segment=False,
        )
    )

    assert result.available is True
    assert result.is_origin_segment is True
    assert result.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert result.predicted_delay_min == pytest.approx(19.0)
    assert any("Origin segment" in msg for msg in result.limitations)


def test_end_of_route_and_missing_target_return_unavailable() -> None:
    predictor = H1Predictor(HistoryIndex.empty())

    end_res = predictor.predict(
        _make_request(current_sequence=47, total_stops=47, target_station=None)
    )
    assert end_res.available is False
    assert end_res.predicted_delay_min is None
    assert end_res.prediction_method == METHOD_UNAVAILABLE
    assert end_res.target_station is None

    missing_tgt_res = predictor.predict(
        _make_request(current_sequence=10, total_stops=47, target_station=None)
    )
    assert missing_tgt_res.available is False
    assert missing_tgt_res.predicted_delay_min is None
    assert missing_tgt_res.prediction_method == METHOD_UNAVAILABLE

    with pytest.raises(ValueError, match="target_station.sequence"):
        predictor.predict(
            _make_request(
                current_sequence=10,
                total_stops=47,
                target_station=StationRef(12, "GD", "Gonda Junction"),
            )
        )


def test_final_stop_with_non_null_target_station_rejected() -> None:
    records = [
        _make_record(day_offset_hours=-72, curr_dep_delay=10.0, target_arr_delay=12.0),
        _make_record(day_offset_hours=-48, curr_dep_delay=10.0, target_arr_delay=14.0),
        _make_record(day_offset_hours=-24, curr_dep_delay=10.0, target_arr_delay=16.0),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))

    # Contradictory non-null target_station at final stop -> ValueError.
    with pytest.raises(ValueError, match="target_station must be None at the final stop"):
        predictor.predict(
            _make_request(
                current_sequence=47,
                total_stops=47,
                target_station=StationRef(48, "RXL", "Raxaul Junction"),
            )
        )

    # Same check for degenerate single-stop route.
    with pytest.raises(ValueError, match="target_station must be None at the final stop"):
        predictor.predict(
            _make_request(
                current_sequence=1,
                total_stops=1,
                target_station=StationRef(2, "DSA", "Delhi Shahdara"),
            )
        )

    # Final stop with target_station=None remains unavailable.
    final_res = predictor.predict(
        _make_request(current_sequence=47, total_stops=47, target_station=None)
    )
    assert final_res.available is False
    assert final_res.predicted_delay_min is None
    assert final_res.prediction_method == METHOD_UNAVAILABLE
    assert final_res.target_station is None

    # Valid non-final stop with next target continues to predict normally.
    ok_res = predictor.predict(_make_request(current_observed_dep_delay_min=30.0))
    assert ok_res.available is True
    assert ok_res.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert ok_res.predicted_delay_min == pytest.approx(34.0)


@pytest.mark.parametrize("bad_horizon", ["H3", "H6", "H12", "h12", "H2", "INVALID"])
def test_unsupported_horizons_rejected(bad_horizon: str) -> None:
    predictor = H1Predictor(HistoryIndex.empty())
    with pytest.raises(ValueError) as exc_info:
        predictor.predict(_make_request(horizon=bad_horizon))

    if bad_horizon.upper() == "H12":
        assert "experimental" in str(exc_info.value).lower()


def test_naive_timestamps_rejected() -> None:
    naive_dt = datetime(2026, 12, 10, 12, 0, 0)
    predictor = H1Predictor(HistoryIndex.empty())

    with pytest.raises(ValueError, match="naive"):
        predictor.predict(_make_request(prediction_issue_time_utc=naive_dt))

    with pytest.raises(ValueError, match="naive"):
        HistoryIndex.from_records([_make_record(target_actual_arr_utc=naive_dt)])

    df_naive = pd.DataFrame(
        [
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 10.0,
                "target_arr_delay_min": 12.0,
                "target_actual_arr_utc": "2026-12-09T12:00:00",
            }
        ]
    )
    with pytest.raises(ValueError, match="naive"):
        HistoryIndex.from_dataframe(df_naive)


def test_non_utc_aware_timestamps_normalized_to_utc() -> None:
    # 2026-12-10 17:30:00+05:30 == 2026-12-10 12:00:00Z
    issue_ist = datetime(2026, 12, 10, 17, 30, 0, tzinfo=IST)
    records = [
        _make_record(
            target_actual_arr_utc=datetime(2026, 12, 8, 17, 0, 0, tzinfo=IST),  # 11:30Z
            curr_dep_delay=0.0,
            target_arr_delay=2.0,
        ),
        _make_record(
            target_actual_arr_utc=datetime(2026, 12, 9, 17, 0, 0, tzinfo=IST),  # 11:30Z
            curr_dep_delay=0.0,
            target_arr_delay=4.0,
        ),
        _make_record(
            target_actual_arr_utc=datetime(2026, 12, 10, 17, 29, 0, tzinfo=IST),  # 11:59Z
            curr_dep_delay=0.0,
            target_arr_delay=6.0,
        ),
        _make_record(
            target_actual_arr_utc=datetime(2026, 12, 10, 17, 30, 0, tzinfo=IST),  # 12:00Z == issue
            curr_dep_delay=0.0,
            target_arr_delay=999.0,
        ),
    ]
    predictor = H1Predictor(HistoryIndex.from_records(records))
    result = predictor.predict(
        _make_request(
            current_observed_dep_delay_min=10.0,
            prediction_issue_time_utc=issue_ist,
        )
    )

    assert result.prediction_issue_time_utc == ISSUE_TIME
    assert result.prediction_issue_time_utc.utcoffset() == timedelta(0)
    assert result.historical_sample_count == 3
    assert result.predicted_delay_min == pytest.approx(14.0)


def test_train_station_segment_horizon_isolation_and_no_alias_merge() -> None:
    records = [
        # Target segment H1 15274 LKO -> BBK (only 2 samples)
        _make_record(day_offset_hours=-48, curr_dep_delay=0.0, target_arr_delay=5.0),
        _make_record(day_offset_hours=-24, curr_dep_delay=0.0, target_arr_delay=5.0),
        # Different train
        _make_record(day_offset_hours=-72, train_number="13010", target_arr_delay=100.0),
        # Different segment
        _make_record(day_offset_hours=-72, curr_station="BBK", target_station="GD", target_arr_delay=100.0),
        # Different horizon (ignored in H1 index)
        _make_record(day_offset_hours=-72, horizon="H3", target_arr_delay=100.0),
        _make_record(day_offset_hours=-72, horizon="H12", target_arr_delay=100.0),
        # Alias codes must NOT silently merge until Member 3 approves canonicalization
        _make_record(day_offset_hours=-96, curr_station="AYC", target_station="GD", target_arr_delay=20.0),
        _make_record(day_offset_hours=-72, curr_station="AYC", target_station="GD", target_arr_delay=20.0),
        _make_record(day_offset_hours=-48, curr_station="FD", target_station="GD", target_arr_delay=20.0),
    ]
    index = HistoryIndex.from_records(records)
    predictor = H1Predictor(index)

    res_lko = predictor.predict(_make_request(current_observed_dep_delay_min=10.0))
    assert res_lko.historical_sample_count == 2
    assert res_lko.prediction_method == METHOD_PERSISTENCE_FALLBACK

    res_ayc = predictor.predict(
        _make_request(
            current_station_code=" ayc ",
            target_station=StationRef(19, " gd "),
            current_observed_dep_delay_min=10.0,
        )
    )
    assert res_ayc.current_station_code == "AYC"
    assert res_ayc.target_station is not None
    assert res_ayc.target_station.station_code == "GD"
    assert res_ayc.historical_sample_count == 2  # FD record NOT merged into AYC
    assert res_ayc.prediction_method == METHOD_PERSISTENCE_FALLBACK

    assert normalize_station_code(" ddu ") == "DDU"
    assert normalize_train_number("15274.0") == "15274"
    assert normalize_train_number("01234") == "01234"


def test_duplicate_historical_records_and_consecutive_day_same_arrival() -> None:
    same_ts = ISSUE_TIME - timedelta(hours=24)

    # Legitimate: distinct journey_dates arriving at the exact same UTC timestamp
    # (e.g., consecutive-day fog-delayed trains).
    consec_records = [
        _make_record(
            target_actual_arr_utc=same_ts,
            journey_date="2026-12-08",
            curr_dep_delay=10.0,
            target_arr_delay=12.0,  # delta +2
        ),
        _make_record(
            target_actual_arr_utc=same_ts,
            journey_date="2026-12-09",
            curr_dep_delay=10.0,
            target_arr_delay=16.0,  # delta +6
        ),
        _make_record(
            target_actual_arr_utc=ISSUE_TIME - timedelta(hours=48),
            journey_date="2026-12-07",
            curr_dep_delay=10.0,
            target_arr_delay=14.0,  # delta +4
        ),
    ]
    consec_res = H1Predictor(HistoryIndex.from_records(consec_records)).predict(
        _make_request(current_observed_dep_delay_min=20.0)
    )
    assert consec_res.available is True
    assert consec_res.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert consec_res.historical_sample_count == 3
    assert consec_res.predicted_delay_min == pytest.approx(24.0)

    # Genuine duplicate: same segment + same journey_date (different arrival times).
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records(
            [
                _make_record(day_offset_hours=-48, journey_date="2026-12-08"),
                _make_record(day_offset_hours=-24, journey_date="2026-12-08"),
            ]
        )

    # Conservative guard when journey_date is missing on both records (from_records & DF).
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records(
            [
                _make_record(target_actual_arr_utc=same_ts, journey_date=None),
                _make_record(target_actual_arr_utc=same_ts, journey_date=None),
            ]
        )

    # Conservative guard when one record is dated and the other lacks journey_date (both orders).
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records(
            [
                _make_record(target_actual_arr_utc=same_ts, journey_date="2026-12-08"),
                _make_record(target_actual_arr_utc=same_ts, journey_date=None),
            ]
        )
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records(
            [
                _make_record(target_actual_arr_utc=same_ts, journey_date=None),
                _make_record(target_actual_arr_utc=same_ts, journey_date="2026-12-08"),
            ]
        )

    df_dup = pd.DataFrame(
        [
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 10.0,
                "target_arr_delay_min": 12.0,
                "target_actual_arr_utc": same_ts,
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 10.0,
                "target_arr_delay_min": 15.0,
                "target_actual_arr_utc": same_ts,
            },
        ]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_dataframe(df_dup)


def test_dataframe_validation_weather_exclusion_and_record_parity() -> None:
    # Missing required columns raises ValueError clearly
    with pytest.raises(ValueError, match="Missing required history DataFrame columns"):
        HistoryIndex.from_dataframe(pd.DataFrame([{"horizon": "H1"}]))

    # Unparseable timestamp raises ValueError clearly
    bad_ts_df = pd.DataFrame(
        [
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 10.0,
                "target_arr_delay_min": 12.0,
                "target_actual_arr_utc": "not-a-timestamp",
            }
        ]
    )
    with pytest.raises(ValueError, match="could not be parsed"):
        HistoryIndex.from_dataframe(bad_ts_df)

    # Deliberately unsorted rows + extra weather columns + non-H1 rows + non-ns datetime resolution
    raw_records = [
        _make_record(
            day_offset_hours=-24,
            curr_dep_delay=20.0,
            target_arr_delay=26.0,
            journey_date="2026-12-09",
        ),
        _make_record(
            day_offset_hours=-72,
            curr_dep_delay=10.0,
            target_arr_delay=12.0,
            journey_date="2026-12-07",
        ),
        _make_record(
            day_offset_hours=-48,
            curr_dep_delay=15.0,
            target_arr_delay=19.0,
            journey_date="2026-12-08",
        ),
    ]
    df = pd.DataFrame(
        [
            {
                "horizon": r.horizon,
                "train_number": r.train_number,
                "curr_station": r.curr_station,
                "target_station": r.target_station,
                "curr_dep_delay_min": r.curr_dep_delay_min,
                "target_arr_delay_min": r.target_arr_delay_min,
                "target_actual_arr_utc": r.target_actual_arr_utc,
                "journey_date": r.journey_date,
                "retro_era5_temp_c": 11.2,
                "noaa_fog_flag": 1,
                "visibility_m": 150.0,
            }
            for r in raw_records
        ]
        + [
            {
                "horizon": "H12",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 500.0,
                "target_actual_arr_utc": ISSUE_TIME - timedelta(hours=10),
                "journey_date": "2026-12-09",
                "retro_era5_temp_c": 5.0,
                "noaa_fog_flag": 1,
                "visibility_m": 50.0,
            }
        ]
    )
    # Test non-nanosecond timestamp dtype handling under pandas 3.x
    df["target_actual_arr_utc"] = pd.to_datetime(
        df["target_actual_arr_utc"], utc=True
    ).dt.as_unit("us")

    req = _make_request(current_observed_dep_delay_min=30.0)
    res_rec = H1Predictor(HistoryIndex.from_records(raw_records)).predict(req)
    res_df = H1Predictor(HistoryIndex.from_dataframe(df)).predict(req)

    assert res_df == res_rec
    assert res_df.uses_weather_features is False
    assert res_df.predicted_delay_min == pytest.approx(34.0)
    assert math.isclose(res_df.historical_delta_median_min or 0.0, 4.0)

    # Confirm FogGuard-Data-Audit/scripts/common.py is never imported
    assert not any(name.endswith("common") and "FogGuard-Data-Audit" in str(mod) for name, mod in sys.modules.items())


@pytest.mark.parametrize(
    "other_journey_date",
    [
        date(2026, 12, 8),
        datetime(2026, 12, 8, 10, 30, 0, tzinfo=timezone.utc),
        pd.Timestamp("2026-12-08 00:00:00"),
        "2026-12-08T00:00:00Z",
        " 2026-12-08 ",
    ],
)
def test_mixed_type_journey_date_duplicates_rejected(other_journey_date: object) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records(
            [
                _make_record(day_offset_hours=-48, journey_date="2026-12-08"),
                _make_record(day_offset_hours=-24, journey_date=other_journey_date),  # type: ignore[arg-type]
            ]
        )


@pytest.mark.parametrize("col", ["horizon", "train_number", "curr_station", "target_station"])
@pytest.mark.parametrize("missing_val", [None, float("nan"), pd.NA, "", "   "])
def test_missing_identifiers_rejected_in_dataframe(col: str, missing_val: object) -> None:
    row = {
        "horizon": "H1",
        "train_number": "15274",
        "curr_station": "LKO",
        "target_station": "BBK",
        "curr_dep_delay_min": 10.0,
        "target_arr_delay_min": 12.0,
        "target_actual_arr_utc": ISSUE_TIME - timedelta(hours=24),
    }
    row[col] = missing_val
    with pytest.raises(ValueError, match="missing|empty"):
        HistoryIndex.from_dataframe(pd.DataFrame([row]))


def test_normalizers_reject_nan_and_bool() -> None:
    for fn in (normalize_station_code, normalize_train_number, normalize_horizon):
        for bad in (None, float("nan"), pd.NA, True, False, ""):
            with pytest.raises(ValueError):
                fn(bad)


@pytest.mark.parametrize(
    "curr_seq,total_stops,target_seq",
    [
        (48, 47, 49),   # current_sequence > total_stops
        (0, 47, 1),     # zero current_sequence
        (-1, 47, 0),    # negative current_sequence
        (1, 0, 2),      # zero total_stops
        (1, -5, 2),     # negative total_stops
        (1, 47, 0),     # zero target_station.sequence
        (True, 47, 2),  # bool current_sequence
        (1, True, 2),   # bool total_stops
        (1, 47, True),  # bool target_station.sequence
    ],
)
def test_invalid_sequence_boundaries_and_booleans_rejected(
    curr_seq: int, total_stops: int, target_seq: int
) -> None:
    predictor = H1Predictor(HistoryIndex.empty())
    with pytest.raises(ValueError):
        predictor.predict(
            _make_request(
                current_sequence=curr_seq,
                total_stops=total_stops,
                target_station=StationRef(target_seq, "BBK"),
            )
        )


@pytest.mark.parametrize("bad_dep", [True, False])
def test_boolean_departure_delay_rejected(bad_dep: bool) -> None:
    predictor = H1Predictor(HistoryIndex.empty())
    with pytest.raises(ValueError, match="boolean"):
        predictor.predict(_make_request(current_observed_dep_delay_min=bad_dep))  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["curr_dep_delay_min", "target_arr_delay_min"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_historical_delays_rejected(field: str, bad_val: float) -> None:
    kwargs = {"curr_dep_delay": 10.0, "target_arr_delay": 12.0}
    if field == "curr_dep_delay_min":
        kwargs["curr_dep_delay"] = bad_val
    else:
        kwargs["target_arr_delay"] = bad_val

    with pytest.raises(ValueError, match="finite"):
        HistoryIndex.from_records([_make_record(**kwargs)])

    df = pd.DataFrame(
        [
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": kwargs["curr_dep_delay"],
                "target_arr_delay_min": kwargs["target_arr_delay"],
                "target_actual_arr_utc": ISSUE_TIME - timedelta(hours=24),
            }
        ]
    )
    with pytest.raises(ValueError, match="finite"):
        HistoryIndex.from_dataframe(df)


def test_dataframe_nanosecond_precision_preserved() -> None:
    issue_ts = pd.Timestamp("2026-12-10T12:00:00.000000000Z")
    df = pd.DataFrame(
        [
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 2.0,
                "target_actual_arr_utc": issue_ts - pd.Timedelta(hours=48),
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 4.0,
                "target_actual_arr_utc": issue_ts - pd.Timedelta(hours=24),
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 6.0,
                "target_actual_arr_utc": issue_ts - pd.Timedelta(nanoseconds=1),
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 999.0,
                "target_actual_arr_utc": issue_ts,
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 888.0,
                "target_actual_arr_utc": issue_ts + pd.Timedelta(nanoseconds=1),
            },
        ]
    )
    res = H1Predictor(HistoryIndex.from_dataframe(df)).predict(
        _make_request(
            current_observed_dep_delay_min=10.0,
            prediction_issue_time_utc=issue_ts,
        )
    )
    assert res.historical_sample_count == 3
    assert res.historical_delta_median_min == pytest.approx(4.0)
    assert res.predicted_delay_min == pytest.approx(14.0)


def test_dataframe_mixed_timezone_offsets_ordered_in_utc() -> None:
    # Issue time: 2026-12-10T12:00:00Z
    df = pd.DataFrame(
        [
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 2.0,
                "target_actual_arr_utc": "2026-12-08T17:00:00+05:30",  # 11:30Z
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 4.0,
                "target_actual_arr_utc": "2026-12-09T11:30:00Z",  # 11:30Z
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 6.0,
                "target_actual_arr_utc": "2026-12-10T06:59:00-05:00",  # 11:59Z
            },
            {
                "horizon": "H1",
                "train_number": "15274",
                "curr_station": "LKO",
                "target_station": "BBK",
                "curr_dep_delay_min": 0.0,
                "target_arr_delay_min": 999.0,
                "target_actual_arr_utc": "2026-12-10T17:30:00+05:30",  # 12:00Z == issue
            },
        ]
    )
    res = H1Predictor(HistoryIndex.from_dataframe(df)).predict(
        _make_request(current_observed_dep_delay_min=10.0)
    )
    assert res.historical_sample_count == 3
    assert res.historical_delta_median_min == pytest.approx(4.0)
    assert res.predicted_delay_min == pytest.approx(14.0)


def test_empty_dataframe_returns_persistence_fallback() -> None:
    empty_df = pd.DataFrame(columns=sorted(REQUIRED_HISTORY_COLUMNS))
    index = HistoryIndex.from_dataframe(empty_df)
    assert index.record_count == 0
    assert index.segment_count == 0

    res = H1Predictor(index).predict(_make_request(current_observed_dep_delay_min=18.0))
    assert res.available is True
    assert res.prediction_method == METHOD_PERSISTENCE_FALLBACK
    assert res.historical_sample_count == 0
    assert res.predicted_delay_min == pytest.approx(18.0)


def test_origin_segment_persistence_fallback_and_single_stop_route() -> None:
    origin_res = H1Predictor(HistoryIndex.empty()).predict(
        _make_request(
            current_station_code="DLI",
            current_sequence=1,
            total_stops=47,
            target_station=StationRef(2, "DSA"),
            current_observed_dep_delay_min=12.0,
            current_arr_delay_min=None,
        )
    )
    assert origin_res.available is True
    assert origin_res.is_origin_segment is True
    assert origin_res.prediction_method == METHOD_PERSISTENCE_FALLBACK
    assert origin_res.historical_sample_count == 0
    assert origin_res.predicted_delay_min == pytest.approx(12.0)
    assert any("Origin segment" in msg for msg in origin_res.limitations)

    single_stop_res = H1Predictor(HistoryIndex.empty()).predict(
        _make_request(
            current_station_code="DLI",
            current_sequence=1,
            total_stops=1,
            target_station=None,
            current_observed_dep_delay_min=5.0,
            current_arr_delay_min=None,
        )
    )
    assert single_stop_res.available is False
    assert single_stop_res.is_origin_segment is True
    assert single_stop_res.prediction_method == METHOD_UNAVAILABLE
    assert single_stop_res.predicted_delay_min is None


def test_public_import_does_not_load_fastapi_or_pydantic() -> None:
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[2]
    check_code = (
        "import sys; "
        "import app.services.ml; "
        "bad = [m for m in ('fastapi', 'pydantic') if m in sys.modules]; "
        "assert not bad, f'Unexpected imports: {bad}'; "
        "assert not any('FogGuard-Data-Audit' in str(m) for m in sys.modules.values())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=backend_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_history_index_occurrence_identity_and_true_duplicates() -> None:
    # Two distinct occurrences of LKO -> BBK on same train & journey_date (seq 2->3 and seq 5->6)
    occ1 = HistoricalSegmentRecord(
        horizon="H1",
        train_number="15274",
        curr_station="LKO",
        target_station="BBK",
        curr_dep_delay_min=10.0,
        target_arr_delay_min=12.0,  # +2
        target_actual_arr_utc=ISSUE_TIME - timedelta(hours=30),
        journey_date="2026-12-08",
        curr_seq=2,
        target_seq=3,
    )
    occ2 = HistoricalSegmentRecord(
        horizon="H1",
        train_number="15274",
        curr_station="LKO",
        target_station="BBK",
        curr_dep_delay_min=10.0,
        target_arr_delay_min=16.0,  # +6
        target_actual_arr_utc=ISSUE_TIME - timedelta(hours=24),
        journey_date="2026-12-08",
        curr_seq=5,
        target_seq=6,
    )
    occ_next_day = HistoricalSegmentRecord(
        horizon="H1",
        train_number="15274",
        curr_station="LKO",
        target_station="BBK",
        curr_dep_delay_min=10.0,
        target_arr_delay_min=14.0,  # +4
        target_actual_arr_utc=ISSUE_TIME - timedelta(hours=10),
        journey_date="2026-12-09",
        curr_seq=2,
        target_seq=3,
    )
    index = HistoryIndex.from_records([occ1, occ2, occ_next_day])
    assert index.segment_count == 1
    assert index.record_count == 3

    res = H1Predictor(index).predict(_make_request(current_observed_dep_delay_min=20.0))
    assert res.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert res.historical_sample_count == 3
    assert res.predicted_delay_min == pytest.approx(24.0)

    # DataFrame parity with optional curr_seq / target_seq columns
    df = pd.DataFrame(
        [
            {
                "horizon": r.horizon,
                "train_number": r.train_number,
                "curr_station": r.curr_station,
                "target_station": r.target_station,
                "curr_dep_delay_min": r.curr_dep_delay_min,
                "target_arr_delay_min": r.target_arr_delay_min,
                "target_actual_arr_utc": r.target_actual_arr_utc,
                "journey_date": r.journey_date,
                "curr_seq": r.curr_seq,
                "target_seq": r.target_seq,
            }
            for r in (occ1, occ2, occ_next_day)
        ]
    )
    assert H1Predictor(HistoryIndex.from_dataframe(df)).predict(
        _make_request(current_observed_dep_delay_min=20.0)
    ) == res

    # True duplicate of the exact same occurrence (same segment, journey_date, seq 2->3) rejected
    dup_occ1 = HistoricalSegmentRecord(
        horizon="H1",
        train_number="15274",
        curr_station="LKO",
        target_station="BBK",
        curr_dep_delay_min=10.0,
        target_arr_delay_min=20.0,
        target_actual_arr_utc=ISSUE_TIME - timedelta(hours=29),
        journey_date="2026-12-08",
        curr_seq=2,
        target_seq=3,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records([occ1, dup_occ1])

    # Sequenced vs unsequenced collision on same journey_date rejected in both orders
    unseq = HistoricalSegmentRecord(
        horizon="H1",
        train_number="15274",
        curr_station="LKO",
        target_station="BBK",
        curr_dep_delay_min=10.0,
        target_arr_delay_min=14.0,
        target_actual_arr_utc=ISSUE_TIME - timedelta(hours=20),
        journey_date="2026-12-08",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records([occ1, unseq])
    with pytest.raises(ValueError, match="Duplicate"):
        HistoryIndex.from_records([unseq, occ1])

    # Partial sequence pair and non-H1 sequence delta rejected
    with pytest.raises(ValueError, match="both be provided"):
        HistoryIndex.from_records(
            [
                HistoricalSegmentRecord(
                    horizon="H1",
                    train_number="15274",
                    curr_station="LKO",
                    target_station="BBK",
                    curr_dep_delay_min=10.0,
                    target_arr_delay_min=12.0,
                    target_actual_arr_utc=ISSUE_TIME - timedelta(hours=24),
                    journey_date="2026-12-08",
                    curr_seq=2,
                    target_seq=None,
                )
            ]
        )
    with pytest.raises(ValueError, match="target_seq == curr_seq \\+ 1"):
        HistoryIndex.from_records(
            [
                HistoricalSegmentRecord(
                    horizon="H1",
                    train_number="15274",
                    curr_station="LKO",
                    target_station="BBK",
                    curr_dep_delay_min=10.0,
                    target_arr_delay_min=12.0,
                    target_actual_arr_utc=ISSUE_TIME - timedelta(hours=24),
                    journey_date="2026-12-08",
                    curr_seq=2,
                    target_seq=4,
                )
            ]
        )
