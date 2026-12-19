"""Thin read-only adapter converting FG-009 journey records to FG-012 segment records.

Ownership & boundaries:
- Lives inside Member 2's ML service scope (backend/app/services/ml/).
- Does NOT modify canonical FG-009 schemas (backend/app/schemas/railway.py).
- Uses structural typing (Protocol) so this module remains completely independent
  of Pydantic, FastAPI, and repository modules.
- Does NOT merge station aliases (AYC/FD, DDU/MGS).
- Does NOT invent or substitute report publication timestamps; no claim of
  report-availability-aware historical causality is made.
"""

from __future__ import annotations

from datetime import date, datetime
import math
from typing import Iterable, Protocol, Sequence

from .constants import HORIZON_H1
from .history_index import (
    HistoryIndex,
    normalize_station_code,
    normalize_train_number,
    to_utc_timestamp,
)
from .types import HistoricalSegmentRecord


class StopObservationLike(Protocol):
    """Minimal stop-observation interface matching FG-009 JourneyStopObservation."""

    @property
    def sequence(self) -> int: ...

    @property
    def station_code(self) -> str: ...

    @property
    def actual_arrival(self) -> datetime | None: ...

    @property
    def actual_departure(self) -> datetime | None: ...

    @property
    def arrival_reported(self) -> bool | None: ...

    @property
    def departure_reported(self) -> bool | None: ...

    @property
    def arrival_delay_min(self) -> float | None: ...

    @property
    def departure_delay_min(self) -> float | None: ...

    @property
    def arrival_observation_type(self) -> str: ...


class HistoricalJourneyLike(Protocol):
    """Minimal journey interface matching FG-009 HistoricalJourneyRecord."""

    @property
    def train_number(self) -> str: ...

    @property
    def start_date(self) -> date: ...

    @property
    def status(self) -> str | None: ...

    @property
    def observations(self) -> Sequence[StopObservationLike]: ...


def _is_valid_positive_sequence(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _is_finite_number(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def journey_to_h1_segment_records(
    journey: HistoricalJourneyLike,
) -> list[HistoricalSegmentRecord]:
    """Convert one FG-009-shaped historical journey into eligible H1 segment records.

    Eligibility rules:
    - Journey status must equal 'completed' (case-insensitive, stripped); otherwise returns [].
    - Every stop sequence must be a positive 1-based integer (>= 1) and unique within the journey;
      invalid or duplicate sequences raise ValueError.
    - Only consecutive pairs with target.sequence == curr.sequence + 1 are eligible for H1
      (non-consecutive pairs caused by sequence gaps are skipped, never silently treated as H1).
    - Current departure must have departure_reported is True, non-null timezone-aware
      actual_departure, and finite departure_delay_min.
    - Target arrival must have arrival_observation_type == 'reported_actual',
      arrival_reported is True, non-null timezone-aware actual_arrival, and finite
      arrival_delay_min.
    - Naive timestamps raise ValueError (never silently assumed to be UTC).
    - Station codes are normalized (strip + upper) without merging aliases.
    - Estimated/unreported arrivals and publication timestamps are never used.
    """
    status = journey.status
    if status is None or str(status).strip().lower() != "completed":
        return []

    train_number = normalize_train_number(journey.train_number)
    journey_date = journey.start_date
    raw_obs = list(journey.observations)
    if len(raw_obs) < 2:
        return []

    seen_sequences: set[int] = set()
    for obs in raw_obs:
        seq = obs.sequence
        if not _is_valid_positive_sequence(seq):
            raise ValueError(
                f"Observation sequence must be a 1-based integer >= 1, got {seq!r} "
                f"in journey {train_number} ({journey_date})."
            )
        if seq in seen_sequences:
            raise ValueError(
                f"Duplicate sequence {seq} encountered in journey {train_number} ({journey_date})."
            )
        seen_sequences.add(seq)

    ordered = sorted(raw_obs, key=lambda o: o.sequence)
    segment_records: list[HistoricalSegmentRecord] = []

    for i in range(len(ordered) - 1):
        curr = ordered[i]
        target = ordered[i + 1]

        # Only true adjacent H1 pairs (skip gaps rather than mislabeling H2+ as H1).
        if target.sequence != curr.sequence + 1:
            continue

        # Current stop departure must be genuinely reported with valid timestamp and delay.
        if curr.departure_reported is not True:
            continue
        if curr.actual_departure is None or not _is_finite_number(curr.departure_delay_min):
            continue
        # Reject naive timestamps loudly rather than assuming UTC.
        curr_dep_utc = to_utc_timestamp(curr.actual_departure, "curr.actual_departure")

        # Target stop arrival must be genuinely reported_actual with valid timestamp and delay.
        if (
            target.arrival_observation_type != "reported_actual"
            or target.arrival_reported is not True
        ):
            continue
        if target.actual_arrival is None or not _is_finite_number(target.arrival_delay_min):
            continue
        target_arr_utc = to_utc_timestamp(target.actual_arrival, "target.actual_arrival")

        if target_arr_utc < curr_dep_utc:
            raise ValueError(
                f"Clock skew / inconsistent timestamps in journey {train_number} "
                f"({journey_date}) at seq {curr.sequence}->{target.sequence}: "
                f"target.actual_arrival precedes curr.actual_departure."
            )

        segment_records.append(
            HistoricalSegmentRecord(
                horizon=HORIZON_H1,
                train_number=train_number,
                curr_station=normalize_station_code(curr.station_code),
                target_station=normalize_station_code(target.station_code),
                curr_dep_delay_min=float(curr.departure_delay_min),  # type: ignore[arg-type]
                target_arr_delay_min=float(target.arrival_delay_min),  # type: ignore[arg-type]
                target_actual_arr_utc=target_arr_utc,
                journey_date=journey_date,  # type: ignore[arg-type]
                curr_seq=curr.sequence,
                target_seq=target.sequence,
                curr_actual_dep_utc=curr_dep_utc,
            )
        )

    return segment_records


def build_h1_history_index_from_journeys(
    journeys: Iterable[HistoricalJourneyLike],
) -> HistoryIndex:
    """Convert multiple FG-009-shaped journeys and build a causal H1 HistoryIndex."""
    records: list[HistoricalSegmentRecord] = []
    for journey in journeys:
        records.extend(journey_to_h1_segment_records(journey))
    return HistoryIndex.from_records(records)
