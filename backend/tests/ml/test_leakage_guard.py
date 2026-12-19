"""FG-016 causal leakage, clock-skew, and same-journey protection tests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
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
    PredictionRequest,
    StationRef,
)
from app.services.ml.adapter import journey_to_h1_segment_records
from app.services.ml.leakage_guard import (
    assert_no_clock_skew,
    assert_strictly_prior_arrival,
    is_same_journey,
    validate_issue_time_utc,
)

IST = timezone(timedelta(hours=5, minutes=30))
ISSUE_TIME = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)


def _rec(
    *,
    journey_date: str | date | None,
    arr_utc: datetime,
    dep_utc: datetime | None = None,
    curr_dep_delay: float = 10.0,
    target_arr_delay: float = 14.0,
    curr_seq: int | None = None,
    target_seq: int | None = None,
) -> HistoricalSegmentRecord:
    return HistoricalSegmentRecord(
        horizon="H1",
        train_number="15274",
        curr_station="LKO",
        target_station="BBK",
        curr_dep_delay_min=curr_dep_delay,
        target_arr_delay_min=target_arr_delay,
        target_actual_arr_utc=arr_utc,
        journey_date=journey_date,  # type: ignore[arg-type]
        curr_seq=curr_seq,
        target_seq=target_seq,
        curr_actual_dep_utc=dep_utc,
    )


def _req(
    *,
    journey_date: str = "2026-12-10",
    dep_delay: float | None = 20.0,
    issue_time: datetime = ISSUE_TIME,
) -> PredictionRequest:
    return PredictionRequest(
        train_number="15274",
        journey_date=journey_date,
        current_station_code="LKO",
        current_sequence=18,
        total_stops=47,
        target_station=StationRef(19, "BBK"),
        current_observed_dep_delay_min=dep_delay,
        prediction_issue_time_utc=issue_time,
    )


def test_same_journey_earlier_and_future_observations_excluded() -> None:
    # 2 cross-journey prior samples + 1 earlier same-journey repeated segment + 1 future same-journey
    # Only the 2 cross-journey samples are eligible -> must fall back to raw persistence!
    records = [
        _rec(journey_date="2026-12-08", arr_utc=ISSUE_TIME - timedelta(hours=48), target_arr_delay=12.0),
        _rec(journey_date="2026-12-09", arr_utc=ISSUE_TIME - timedelta(hours=24), target_arr_delay=16.0),
        _rec(
            journey_date="2026-12-10",
            arr_utc=ISSUE_TIME - timedelta(hours=2),
            curr_seq=2,
            target_seq=3,
            target_arr_delay=100.0,
        ),
        _rec(
            journey_date="2026-12-10",
            arr_utc=ISSUE_TIME + timedelta(hours=2),
            curr_seq=18,
            target_seq=19,
            target_arr_delay=200.0,
        ),
    ]
    res = H1Predictor(HistoryIndex.from_records(records)).predict(
        _req(journey_date="2026-12-10", dep_delay=25.0)
    )
    assert res.available is True
    assert res.prediction_method == METHOD_PERSISTENCE_FALLBACK
    assert res.historical_sample_count == 2
    assert res.predicted_delay_min == pytest.approx(25.0)


def test_cross_journey_eligibility_with_counts_0_1_2_3_4() -> None:
    base_records = [
        _rec(journey_date="2026-12-06", arr_utc=ISSUE_TIME - timedelta(hours=96), target_arr_delay=12.0),  # +2
        _rec(journey_date="2026-12-07", arr_utc=ISSUE_TIME - timedelta(hours=72), target_arr_delay=14.0),  # +4
        _rec(journey_date="2026-12-08", arr_utc=ISSUE_TIME - timedelta(hours=48), target_arr_delay=16.0),  # +6
        _rec(journey_date="2026-12-09", arr_utc=ISSUE_TIME - timedelta(hours=24), target_arr_delay=20.0),  # +10
    ]
    for k in (0, 1, 2):
        res = H1Predictor(HistoryIndex.from_records(base_records[:k])).predict(_req(dep_delay=30.0))
        assert res.prediction_method == METHOD_PERSISTENCE_FALLBACK
        assert res.historical_sample_count == k
        assert res.predicted_delay_min == pytest.approx(30.0)

    res3 = H1Predictor(HistoryIndex.from_records(base_records[:3])).predict(_req(dep_delay=30.0))
    assert res3.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert res3.historical_sample_count == 3
    assert res3.predicted_delay_min == pytest.approx(34.0)

    res4 = H1Predictor(HistoryIndex.from_records(base_records)).predict(_req(dep_delay=30.0))
    assert res4.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert res4.historical_sample_count == 4
    assert res4.predicted_delay_min == pytest.approx(35.0)


def test_exact_issue_time_and_nanosecond_boundaries() -> None:
    issue_ns = pd.Timestamp("2026-12-10T12:00:00.000000000Z")
    records = [
        _rec(journey_date="2026-12-07", arr_utc=issue_ns - timedelta(hours=48), target_arr_delay=12.0),
        _rec(journey_date="2026-12-08", arr_utc=issue_ns - timedelta(hours=24), target_arr_delay=14.0),
        _rec(journey_date="2026-12-09", arr_utc=issue_ns - pd.Timedelta(nanoseconds=1), target_arr_delay=16.0),
        _rec(journey_date="2026-12-11", arr_utc=issue_ns, target_arr_delay=999.0),
        _rec(journey_date="2026-12-12", arr_utc=issue_ns + pd.Timedelta(nanoseconds=1), target_arr_delay=888.0),
    ]
    res = H1Predictor(HistoryIndex.from_records(records)).predict(
        _req(journey_date="2026-12-10", dep_delay=20.0, issue_time=issue_ns)
    )
    assert res.historical_sample_count == 3
    assert res.predicted_delay_min == pytest.approx(24.0)


def test_clock_skew_rejected_in_history_index_adapter_and_guard() -> None:
    dep_utc = ISSUE_TIME - timedelta(hours=10)
    arr_before_dep = dep_utc - timedelta(minutes=5)

    with pytest.raises(ValueError, match="Clock skew"):
        assert_no_clock_skew(dep_utc, arr_before_dep)

    with pytest.raises(ValueError, match="clock skew"):
        HistoryIndex.from_records(
            [_rec(journey_date="2026-12-08", arr_utc=arr_before_dep, dep_utc=dep_utc)]
        )

    @dataclass(frozen=True)
    class _Stop:
        sequence: int
        station_code: str
        actual_arrival: datetime | None
        actual_departure: datetime | None
        arrival_reported: bool | None
        departure_reported: bool | None
        arrival_delay_min: float | None
        departure_delay_min: float | None
        arrival_observation_type: str

    @dataclass(frozen=True)
    class _Journey:
        train_number: str
        start_date: date
        status: str | None
        observations: tuple[_Stop, ...]

    skewed_journey = _Journey(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _Stop(1, "LKO", None, dep_utc, None, True, None, 10.0, "missing"),
            _Stop(2, "BBK", arr_before_dep, None, True, None, 12.0, None, "reported_actual"),
        ),
    )
    with pytest.raises(ValueError, match="Clock skew"):
        journey_to_h1_segment_records(skewed_journey)


def test_mixed_timezones_naive_and_missing_timestamps() -> None:
    issue_ist = datetime(2026, 12, 10, 17, 30, 0, tzinfo=IST)  # 12:00Z
    assert validate_issue_time_utc(issue_ist) == ISSUE_TIME

    with pytest.raises(ValueError, match="naive"):
        validate_issue_time_utc(datetime(2026, 12, 10, 12, 0, 0))
    with pytest.raises(ValueError, match="None|timezone-aware"):
        validate_issue_time_utc(None)

    assert_strictly_prior_arrival(
        datetime(2026, 12, 10, 17, 29, 59, tzinfo=IST), issue_ist
    )
    with pytest.raises(ValueError, match="Causal leakage"):
        assert_strictly_prior_arrival(issue_ist, issue_ist)


def test_repeated_segments_duplicates_nonfinite_and_negative_preservation() -> None:
    # Distinct cross-journey repeated segments retained; negative deltas preserved unclamped
    records = [
        _rec(
            journey_date="2026-12-08",
            arr_utc=ISSUE_TIME - timedelta(hours=30),
            curr_seq=2,
            target_seq=3,
            curr_dep_delay=10.0,
            target_arr_delay=0.0,  # -10
        ),
        _rec(
            journey_date="2026-12-08",
            arr_utc=ISSUE_TIME - timedelta(hours=24),
            curr_seq=5,
            target_seq=6,
            curr_dep_delay=10.0,
            target_arr_delay=-5.0,  # -15
        ),
        _rec(
            journey_date="2026-12-09",
            arr_utc=ISSUE_TIME - timedelta(hours=12),
            curr_seq=2,
            target_seq=3,
            curr_dep_delay=10.0,
            target_arr_delay=-2.0,  # -12
        ),
    ]
    res = H1Predictor(HistoryIndex.from_records(records)).predict(
        _req(journey_date="2026-12-10", dep_delay=5.0)
    )
    assert res.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert res.historical_sample_count == 3
    assert res.predicted_delay_min == pytest.approx(-7.0)

    # Non-finite current departure delay -> unavailable
    unavail = H1Predictor(HistoryIndex.from_records(records)).predict(
        _req(journey_date="2026-12-10", dep_delay=float("nan"))
    )
    assert unavail.available is False
    assert unavail.prediction_method == METHOD_UNAVAILABLE
    assert unavail.predicted_delay_min is None

    # Same-journey check helper
    assert is_same_journey(date(2026, 12, 10), "2026-12-10") is True
    assert is_same_journey("2026-12-09", "2026-12-10") is False


def test_leakage_guard_no_fastapi_or_pydantic_imports() -> None:
    backend_dir = Path(__file__).resolve().parents[2]
    check_code = (
        "import sys; "
        "import app.services.ml.leakage_guard; "
        "bad = [m for m in ('fastapi', 'pydantic') if m in sys.modules]; "
        "assert not bad, f'Unexpected imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=backend_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
