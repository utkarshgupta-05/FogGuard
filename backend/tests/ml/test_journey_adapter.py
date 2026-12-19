"""Unit tests for the FG-009 -> FG-012 journey-to-segment adapter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import subprocess
import sys

import pytest

from app.services.ml import (
    H1Predictor,
    METHOD_HIST_ADJ_PERSISTENCE,
    PredictionRequest,
    StationRef,
)
from app.services.ml.adapter import (
    build_h1_history_index_from_journeys,
    journey_to_h1_segment_records,
)

IST = timezone(timedelta(hours=5, minutes=30))
ISSUE_TIME = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class _FakeStop:
    sequence: int
    station_code: str
    actual_arrival: datetime | None = None
    actual_departure: datetime | None = None
    arrival_reported: bool | None = True
    departure_reported: bool | None = True
    arrival_delay_min: float | None = 15.0
    departure_delay_min: float | None = 10.0
    arrival_observation_type: str = "reported_actual"


@dataclass(frozen=True)
class _FakeJourney:
    train_number: str
    start_date: date
    status: str | None
    observations: tuple[_FakeStop, ...]


def _valid_pair_journey(
    *,
    start_date: date = date(2026, 12, 8),
    status: str | None = "completed",
    curr_dep_delay: float | None = 10.0,
    target_arr_delay: float | None = 14.0,
    curr_dep_dt: datetime | None = datetime(2026, 12, 8, 16, 0, tzinfo=IST),
    target_arr_dt: datetime | None = datetime(2026, 12, 8, 17, 0, tzinfo=IST),
) -> _FakeJourney:
    return _FakeJourney(
        train_number=" 15274 ",
        start_date=start_date,
        status=status,
        observations=(
            _FakeStop(
                sequence=1,
                station_code=" lko ",
                actual_arrival=None,
                actual_departure=curr_dep_dt,
                arrival_reported=None,
                departure_reported=True,
                arrival_delay_min=None,
                departure_delay_min=curr_dep_delay,
                arrival_observation_type="missing",
            ),
            _FakeStop(
                sequence=2,
                station_code=" bbk ",
                actual_arrival=target_arr_dt,
                actual_departure=None,
                arrival_reported=True,
                departure_reported=None,
                arrival_delay_min=target_arr_delay,
                departure_delay_min=None,
                arrival_observation_type="reported_actual",
            ),
        ),
    )


def test_valid_completed_journey_converts_to_h1_segment() -> None:
    records = journey_to_h1_segment_records(_valid_pair_journey())
    assert len(records) == 1
    rec = records[0]
    assert rec.horizon == "H1"
    assert rec.train_number == "15274"
    assert rec.curr_station == "LKO"
    assert rec.target_station == "BBK"
    assert rec.curr_dep_delay_min == 10.0
    assert rec.target_arr_delay_min == 14.0
    assert rec.journey_date == date(2026, 12, 8)
    assert rec.target_actual_arr_utc.tzinfo is not None
    assert rec.target_actual_arr_utc.utcoffset() == timedelta(0)


@pytest.mark.parametrize("bad_status", [None, "running", "cancelled", "partial", ""])
def test_incomplete_journey_excluded(bad_status: str | None) -> None:
    assert journey_to_h1_segment_records(_valid_pair_journey(status=bad_status)) == []


def test_unreported_current_departure_excluded() -> None:
    journey = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="LKO",
                actual_departure=datetime(2026, 12, 8, 16, 0, tzinfo=IST),
                departure_reported=False,
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=2,
                station_code="BBK",
                actual_arrival=datetime(2026, 12, 8, 17, 0, tzinfo=IST),
                arrival_reported=True,
                arrival_delay_min=14.0,
                arrival_observation_type="reported_actual",
            ),
        ),
    )
    assert journey_to_h1_segment_records(journey) == []


@pytest.mark.parametrize(
    "obs_type,arr_reported",
    [
        ("estimated_unreported", False),
        ("missing", None),
        ("reported_actual", False),
    ],
)
def test_estimated_or_unreported_target_arrival_excluded(
    obs_type: str, arr_reported: bool | None
) -> None:
    journey = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="LKO",
                actual_departure=datetime(2026, 12, 8, 16, 0, tzinfo=IST),
                departure_reported=True,
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=2,
                station_code="BBK",
                actual_arrival=datetime(2026, 12, 8, 17, 0, tzinfo=IST),
                arrival_reported=arr_reported,
                arrival_delay_min=14.0,
                arrival_observation_type=obs_type,
            ),
        ),
    )
    assert journey_to_h1_segment_records(journey) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"curr_dep_delay": None},
        {"curr_dep_delay": float("nan")},
        {"curr_dep_dt": None},
        {"target_arr_delay": None},
        {"target_arr_delay": float("inf")},
        {"target_arr_dt": None},
    ],
)
def test_missing_or_nonfinite_required_fields_excluded(overrides: dict) -> None:
    assert journey_to_h1_segment_records(_valid_pair_journey(**overrides)) == []


def test_invalid_or_duplicate_sequence_rejected_and_gap_skipped() -> None:
    zero_seq = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(sequence=0, station_code="DLI", actual_departure=ISSUE_TIME),
            _FakeStop(sequence=1, station_code="LKO", actual_arrival=ISSUE_TIME),
        ),
    )
    with pytest.raises(ValueError, match="1-based"):
        journey_to_h1_segment_records(zero_seq)

    dup_seq = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(sequence=1, station_code="DLI", actual_departure=ISSUE_TIME),
            _FakeStop(sequence=1, station_code="LKO", actual_arrival=ISSUE_TIME),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate sequence"):
        journey_to_h1_segment_records(dup_seq)

    gap_journey = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="DLI",
                actual_departure=datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc),
            ),
            _FakeStop(
                sequence=3,  # gap (seq=2 missing) -> NOT H1
                station_code="LKO",
                actual_arrival=datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc),
            ),
        ),
    )
    assert journey_to_h1_segment_records(gap_journey) == []


def test_naive_timestamps_rejected() -> None:
    naive_curr = _valid_pair_journey(curr_dep_dt=datetime(2026, 12, 8, 16, 0))
    with pytest.raises(ValueError, match="naive"):
        journey_to_h1_segment_records(naive_curr)

    naive_target = _valid_pair_journey(target_arr_dt=datetime(2026, 12, 8, 17, 0))
    with pytest.raises(ValueError, match="naive"):
        journey_to_h1_segment_records(naive_target)


def test_repeated_station_disambiguated_by_distinct_directed_segments() -> None:
    journey = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(sequence=1, station_code="DLI", actual_departure=ISSUE_TIME - timedelta(hours=5)),
            _FakeStop(sequence=2, station_code="LKO", actual_arrival=ISSUE_TIME - timedelta(hours=4), actual_departure=ISSUE_TIME - timedelta(hours=3, minutes=50)),
            _FakeStop(sequence=3, station_code="GD", actual_arrival=ISSUE_TIME - timedelta(hours=3), actual_departure=ISSUE_TIME - timedelta(hours=2, minutes=50)),
            _FakeStop(sequence=4, station_code="LKO", actual_arrival=ISSUE_TIME - timedelta(hours=2)),
        ),
    )
    records = journey_to_h1_segment_records(journey)
    assert [(r.curr_station, r.target_station) for r in records] == [
        ("DLI", "LKO"),
        ("LKO", "GD"),
        ("GD", "LKO"),
    ]


def test_adapter_to_predictor_enforces_strict_cutoff() -> None:
    journeys = [
        _valid_pair_journey(
            start_date=date(2026, 12, 7),
            curr_dep_delay=10.0,
            target_arr_delay=12.0,  # +2
            curr_dep_dt=ISSUE_TIME - timedelta(hours=73),
            target_arr_dt=ISSUE_TIME - timedelta(hours=72),
        ),
        _valid_pair_journey(
            start_date=date(2026, 12, 8),
            curr_dep_delay=10.0,
            target_arr_delay=14.0,  # +4
            curr_dep_dt=ISSUE_TIME - timedelta(hours=49),
            target_arr_dt=ISSUE_TIME - timedelta(hours=48),
        ),
        _valid_pair_journey(
            start_date=date(2026, 12, 9),
            curr_dep_delay=10.0,
            target_arr_delay=16.0,  # +6
            curr_dep_dt=ISSUE_TIME - timedelta(hours=25),
            target_arr_dt=ISSUE_TIME - timedelta(hours=24),
        ),
        # Equal to issue time -> EXCLUDED
        _valid_pair_journey(
            start_date=date(2026, 12, 10),
            curr_dep_delay=10.0,
            target_arr_delay=999.0,
            curr_dep_dt=ISSUE_TIME - timedelta(hours=1),
            target_arr_dt=ISSUE_TIME,
        ),
        # Future -> EXCLUDED
        _valid_pair_journey(
            start_date=date(2026, 12, 11),
            curr_dep_delay=10.0,
            target_arr_delay=888.0,
            curr_dep_dt=ISSUE_TIME + timedelta(hours=1),
            target_arr_dt=ISSUE_TIME + timedelta(hours=2),
        ),
    ]
    index = build_h1_history_index_from_journeys(journeys)
    result = H1Predictor(index).predict(
        PredictionRequest(
            train_number="15274",
            journey_date="2026-12-10",
            current_station_code="LKO",
            current_sequence=1,
            total_stops=2,
            target_station=StationRef(2, "BBK"),
            current_observed_dep_delay_min=30.0,
            prediction_issue_time_utc=ISSUE_TIME,
            current_arr_delay_min=None,
        )
    )
    assert result.available is True
    assert result.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert result.historical_sample_count == 3
    assert result.predicted_delay_min == pytest.approx(34.0)
    assert result.uses_weather_features is False


def test_repeated_directed_segment_in_same_journey_retained_and_aggregated() -> None:
    # Journey revisits LKO -> GD twice: seq 1->2 (delta +2) and seq 4->5 (delta +6)
    revisit_journey = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="LKO",
                actual_departure=ISSUE_TIME - timedelta(hours=30),
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=2,
                station_code="GD",
                actual_arrival=ISSUE_TIME - timedelta(hours=28),
                actual_departure=ISSUE_TIME - timedelta(hours=27, minutes=50),
                arrival_delay_min=12.0,  # delta +2
                departure_delay_min=12.0,
            ),
            _FakeStop(
                sequence=3,
                station_code="STP",
                actual_arrival=ISSUE_TIME - timedelta(hours=26),
                actual_departure=ISSUE_TIME - timedelta(hours=25, minutes=50),
                arrival_delay_min=14.0,
                departure_delay_min=14.0,
            ),
            _FakeStop(
                sequence=4,
                station_code="LKO",
                actual_arrival=ISSUE_TIME - timedelta(hours=24),
                actual_departure=ISSUE_TIME - timedelta(hours=23, minutes=50),
                arrival_delay_min=15.0,
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=5,
                station_code="GD",
                actual_arrival=ISSUE_TIME - timedelta(hours=22),
                arrival_delay_min=16.0,  # delta +6
            ),
        ),
    )
    records = journey_to_h1_segment_records(revisit_journey)
    lko_gd = [r for r in records if (r.curr_station, r.target_station) == ("LKO", "GD")]
    assert [(r.curr_seq, r.target_seq) for r in lko_gd] == [(1, 2), (4, 5)]

    # Add 1 more LKO->GD observation from next day (delta +4) -> 3 eligible samples in ONE segment bucket!
    next_day = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 9),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="LKO",
                actual_departure=ISSUE_TIME - timedelta(hours=10),
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=2,
                station_code="GD",
                actual_arrival=ISSUE_TIME - timedelta(hours=8),
                arrival_delay_min=14.0,  # delta +4
            ),
        ),
    )
    index = build_h1_history_index_from_journeys([revisit_journey, next_day])
    # Occurrence identity does NOT create extra segment buckets:
    # 3 distinct segments: LKO->GD (3 records), GD->STP (1), STP->LKO (1)
    assert index.segment_count == 3
    assert index.record_count == 5

    res = H1Predictor(index).predict(
        PredictionRequest(
            train_number="15274",
            journey_date="2026-12-10",
            current_station_code="LKO",
            current_sequence=1,
            total_stops=2,
            target_station=StationRef(2, "GD"),
            current_observed_dep_delay_min=20.0,
            prediction_issue_time_utc=ISSUE_TIME,
            current_arr_delay_min=None,
        )
    )
    assert res.available is True
    assert res.prediction_method == METHOD_HIST_ADJ_PERSISTENCE
    assert res.historical_sample_count == 3
    assert res.historical_delta_median_min == pytest.approx(4.0)  # median([2, 6, 4])
    assert res.predicted_delay_min == pytest.approx(24.0)


def test_repeated_directed_segment_strict_cutoff_and_threshold() -> None:
    # Same journey has 2 LKO->GD traversals:
    # - seq 1->2 arrives before ISSUE_TIME (eligible)
    # - seq 4->5 arrives AT ISSUE_TIME (excluded by strict < cutoff)
    # Plus 1 prior day -> only 2 eligible samples -> must use persistence_fallback!
    from app.services.ml import METHOD_PERSISTENCE_FALLBACK

    revisit_boundary = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 9),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="LKO",
                actual_departure=ISSUE_TIME - timedelta(hours=6),
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=2,
                station_code="GD",
                actual_arrival=ISSUE_TIME - timedelta(hours=4),
                actual_departure=ISSUE_TIME - timedelta(hours=3, minutes=50),
                arrival_delay_min=12.0,
                departure_delay_min=12.0,
            ),
            _FakeStop(
                sequence=3,
                station_code="STP",
                actual_arrival=ISSUE_TIME - timedelta(hours=2),
                actual_departure=ISSUE_TIME - timedelta(hours=1, minutes=50),
                arrival_delay_min=14.0,
                departure_delay_min=14.0,
            ),
            _FakeStop(
                sequence=4,
                station_code="LKO",
                actual_arrival=ISSUE_TIME - timedelta(hours=1),
                actual_departure=ISSUE_TIME - timedelta(minutes=30),
                arrival_delay_min=15.0,
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=5,
                station_code="GD",
                actual_arrival=ISSUE_TIME,  # exact equality -> EXCLUDED
                arrival_delay_min=999.0,
            ),
        ),
    )
    prior_day = _FakeJourney(
        train_number="15274",
        start_date=date(2026, 12, 8),
        status="completed",
        observations=(
            _FakeStop(
                sequence=1,
                station_code="LKO",
                actual_departure=ISSUE_TIME - timedelta(hours=30),
                departure_delay_min=10.0,
            ),
            _FakeStop(
                sequence=2,
                station_code="GD",
                actual_arrival=ISSUE_TIME - timedelta(hours=28),
                arrival_delay_min=15.0,
            ),
        ),
    )
    index = build_h1_history_index_from_journeys([prior_day, revisit_boundary])
    res = H1Predictor(index).predict(
        PredictionRequest(
            train_number="15274",
            journey_date="2026-12-10",
            current_station_code="LKO",
            current_sequence=1,
            total_stops=2,
            target_station=StationRef(2, "GD"),
            current_observed_dep_delay_min=25.0,
            prediction_issue_time_utc=ISSUE_TIME,
            current_arr_delay_min=None,
        )
    )
    assert res.available is True
    assert res.prediction_method == METHOD_PERSISTENCE_FALLBACK
    assert res.historical_sample_count == 2
    assert res.predicted_delay_min == pytest.approx(25.0)


def test_adapter_does_not_import_pydantic_or_fastapi() -> None:
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parents[2]
    check_code = (
        "import sys; "
        "import app.services.ml.adapter; "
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
