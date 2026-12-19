"""Strictly causal in-memory historical delta index for FG-012 (H1 only).

Design notes:
- Deliberately does NOT import FogGuard-Data-Audit/scripts/common.py (which executes
  DATA_CACHE.mkdir(...) at import time).
- Preserves full floating-point precision internally. Note: Task 4's offline parquet
  builder (14_build_task4_multihorizon_dataset.py) stores hist_horizon_delta_median
  rounded to 2 decimal places via np.round(..., 2); rounding parity is deferred to FG-017.
- Does NOT silently merge station aliases (e.g., AYC/FD, DDU/MGS). Normalization is
  isolated in normalize_station_code() so Member 3's confirmed policy can be applied cleanly.
- Ignores weather columns if present in an injected DataFrame.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timezone
import math
from typing import Iterable

import numpy as np
import pandas as pd

from .constants import HORIZON_H1, MIN_HIST_SAMPLES, REQUIRED_HISTORY_COLUMNS
from .types import HistoricalSegmentRecord

SegmentKey = tuple[str, str, str, str]  # (horizon, train_number, curr_station, target_station)


def _is_missing_scalar(value: object) -> bool:
    """Return True for None, NaN, NaT, pd.NA, and similar scalar missing values."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return False
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def normalize_station_code(code: object) -> str:
    """Normalize station code whitespace and casing without merging aliases.

    Alias canonicalization (AYC/FD, DDU/MGS) is intentionally NOT applied here
    pending Member 3 confirmation.
    """
    if _is_missing_scalar(code):
        raise ValueError(f"station_code cannot be missing, got {code!r}.")
    if isinstance(code, bool):
        raise ValueError("station_code cannot be a boolean.")
    normalized = str(code).strip().upper()
    if not normalized:
        raise ValueError("station_code cannot be empty.")
    return normalized


def normalize_train_number(train_no: object) -> str:
    """Normalize train number strings while preserving leading zeros."""
    if _is_missing_scalar(train_no):
        raise ValueError(f"train_number cannot be missing, got {train_no!r}.")
    if isinstance(train_no, bool):
        raise ValueError("train_number cannot be a boolean.")
    text = str(train_no).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text:
        raise ValueError("train_number cannot be empty.")
    return text


def normalize_horizon(horizon: object) -> str:
    """Normalize horizon label to stripped uppercase string."""
    if _is_missing_scalar(horizon):
        raise ValueError(f"horizon cannot be missing, got {horizon!r}.")
    if isinstance(horizon, bool):
        raise ValueError("horizon cannot be a boolean.")
    text = str(horizon).strip().upper()
    if not text:
        raise ValueError("horizon cannot be empty.")
    return text


def _validate_finite_float(value: object, field_name: str) -> float:
    """Convert value to a finite float or raise ValueError."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return numeric


def to_utc_timestamp(value: object, field_name: str = "timestamp") -> pd.Timestamp:
    """Validate that value is timezone-aware and convert to UTC nanosecond pd.Timestamp."""
    if value is None or isinstance(value, (bool, int, float)):
        raise ValueError(f"{field_name} must be a timezone-aware datetime, got {value!r}.")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} cannot be an empty string.")
        try:
            ts = pd.Timestamp(text)
        except Exception as exc:
            raise ValueError(f"{field_name} could not be parsed as a timestamp: {value!r}.") from exc
    elif isinstance(value, (datetime, pd.Timestamp)):
        ts = pd.Timestamp(value)
    else:
        raise ValueError(f"{field_name} must be a timezone-aware datetime, got {type(value).__name__}.")

    if pd.isna(ts):
        raise ValueError(f"{field_name} cannot be NaT.")
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (naive timestamp rejected): {value!r}.")

    return ts.tz_convert("UTC").as_unit("ns")


def to_utc_datetime(value: object, field_name: str = "timestamp") -> datetime:
    """Validate that value is timezone-aware and return a stdlib UTC datetime."""
    ts = to_utc_timestamp(value, field_name=field_name)
    dt = ts.to_pydatetime()
    return dt.astimezone(timezone.utc)


def to_utc_ns(value: object, field_name: str = "timestamp") -> int:
    """Validate that value is timezone-aware and return UTC epoch nanoseconds."""
    return int(to_utc_timestamp(value, field_name=field_name).value)


def _validate_optional_seq(value: object, field_name: str) -> int | None:
    """Validate optional 1-based stop sequence number."""
    if _is_missing_scalar(value):
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a 1-based integer >= 1 or None, got {value!r}.")
    return value


def _normalize_optional_journey_date(value: object) -> str | None:
    """Canonicalize str, date, datetime, or pd.Timestamp journey_date to YYYY-MM-DD."""
    if _is_missing_scalar(value):
        return None
    if isinstance(value, bool):
        raise ValueError(f"journey_date cannot be a boolean: {value!r}.")
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return date.fromisoformat(text).strftime("%Y-%m-%d")
        except ValueError:
            pass
        try:
            ts = pd.Timestamp(text)
        except Exception as exc:
            raise ValueError(f"journey_date could not be parsed: {value!r}.") from exc
        if pd.isna(ts):
            return None
        return ts.strftime("%Y-%m-%d")
    raise ValueError(
        f"journey_date must be str, date, datetime, pd.Timestamp, or None, got {type(value).__name__}."
    )


class HistoryIndex:
    """Immutable, strictly causal H1 segment delta lookup index.

    Buckets are keyed by (horizon, train_number, curr_station, target_station).
    Within each bucket, records are sorted ascending by target_actual_arr_utc (UTC ns).
    Queries use np.searchsorted(..., side='left') to guarantee:
        prior.target_actual_arr_utc < prediction_issue_time_utc
    """

    def __init__(
        self,
        buckets: dict[SegmentKey, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        self._buckets: dict[SegmentKey, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for key, (ts_arr, delta_arr, jd_arr) in buckets.items():
            ts_copy = np.array(ts_arr, dtype=np.int64, copy=True)
            delta_copy = np.array(delta_arr, dtype=np.float64, copy=True)
            jd_copy = np.array(jd_arr, dtype=object, copy=True)
            ts_copy.setflags(write=False)
            delta_copy.setflags(write=False)
            jd_copy.setflags(write=False)
            self._buckets[key] = (ts_copy, delta_copy, jd_copy)

    @property
    def segment_count(self) -> int:
        """Number of indexed (horizon, train_number, curr_station, target_station) keys."""
        return len(self._buckets)

    @property
    def record_count(self) -> int:
        """Total number of indexed H1 historical observations."""
        return sum(int(ts_arr.shape[0]) for ts_arr, _, _ in self._buckets.values())

    @classmethod
    def empty(cls) -> "HistoryIndex":
        """Create an empty index (useful for cold-start fallback scenarios)."""
        return cls({})

    @classmethod
    def from_records(cls, records: Iterable[HistoricalSegmentRecord]) -> "HistoryIndex":
        """Build an H1 HistoryIndex from injected HistoricalSegmentRecord objects.

        Non-H1 records are ignored so other horizons cannot contaminate H1 lookups.
        Occurrence uniqueness & duplicate detection (does NOT alter prediction grouping key):
        - Grouping/aggregation key remains (horizon, train_number, curr_station, target_station).
        - Optional (curr_seq, target_seq) must be supplied together or both omitted; when
          supplied for H1, target_seq must equal curr_seq + 1.
        - Same segment + journey_date + (curr_seq, target_seq) -> raises ValueError.
        - Same segment + journey_date with DISTINCT (curr_seq, target_seq) -> ALLOWED
          (preserves repeated directed segments within one journey).
        - Same segment + journey_date where either record lacks (curr_seq, target_seq)
          -> raises ValueError (conservative duplicate guard, symmetric in both orders).
        - Different canonical journey_date values with the same target_actual_arr_utc -> ALLOWED
          (legitimate consecutive-day fog-delayed arrivals).
        - If journey_date is missing on either record sharing (segment, target_actual_arr_utc)
          -> raises ValueError (conservative timestamp-based guard).
        """
        grouped: dict[SegmentKey, list[tuple[int, float, str | None]]] = defaultdict(list)
        seen_occurrences: set[tuple[SegmentKey, str, int, int]] = set()
        seen_dated_seqs: dict[tuple[SegmentKey, str], set[tuple[int, int] | None]] = defaultdict(set)
        seen_arrival_dates: dict[tuple[SegmentKey, int], set[str | None]] = defaultdict(set)

        for idx, rec in enumerate(records):
            horizon = normalize_horizon(rec.horizon)
            if horizon != HORIZON_H1:
                continue

            train_no = normalize_train_number(rec.train_number)
            curr_station = normalize_station_code(rec.curr_station)
            target_station = normalize_station_code(rec.target_station)
            curr_dep_delay = _validate_finite_float(
                rec.curr_dep_delay_min, f"records[{idx}].curr_dep_delay_min"
            )
            target_arr_delay = _validate_finite_float(
                rec.target_arr_delay_min, f"records[{idx}].target_arr_delay_min"
            )
            arr_ts_ns = to_utc_ns(
                rec.target_actual_arr_utc, f"records[{idx}].target_actual_arr_utc"
            )
            if rec.curr_actual_dep_utc is not None:
                dep_ts_ns = to_utc_ns(
                    rec.curr_actual_dep_utc, f"records[{idx}].curr_actual_dep_utc"
                )
                if arr_ts_ns < dep_ts_ns:
                    raise ValueError(
                        f"records[{idx}]: clock skew / inconsistent timestamps: "
                        f"target_actual_arr_utc ({arr_ts_ns}) precedes "
                        f"curr_actual_dep_utc ({dep_ts_ns})."
                    )
            journey_date = _normalize_optional_journey_date(rec.journey_date)
            curr_seq = _validate_optional_seq(rec.curr_seq, f"records[{idx}].curr_seq")
            target_seq = _validate_optional_seq(rec.target_seq, f"records[{idx}].target_seq")

            if (curr_seq is None) != (target_seq is None):
                raise ValueError(
                    f"records[{idx}]: curr_seq and target_seq must both be provided "
                    f"or both be None (got curr_seq={curr_seq!r}, target_seq={target_seq!r})."
                )
            if curr_seq is not None and target_seq is not None and target_seq != curr_seq + 1:
                raise ValueError(
                    f"records[{idx}]: H1 requires target_seq == curr_seq + 1 "
                    f"({curr_seq + 1}), got {target_seq}."
                )

            key: SegmentKey = (horizon, train_no, curr_station, target_station)
            arr_key = (key, arr_ts_ns)
            existing_dates = seen_arrival_dates[arr_key]

            if journey_date is not None:
                if None in existing_dates:
                    raise ValueError(
                        f"Duplicate historical record detected for segment {key} "
                        f"at target_actual_arr_utc_ns={arr_ts_ns} (existing record lacks journey_date)."
                    )
                jd_key = (key, journey_date)
                existing_seqs = seen_dated_seqs[jd_key]
                if curr_seq is not None and target_seq is not None:
                    seq_pair = (curr_seq, target_seq)
                    occ_key = (key, journey_date, curr_seq, target_seq)
                    if occ_key in seen_occurrences:
                        raise ValueError(
                            f"Duplicate historical record detected for segment {key} "
                            f"on journey_date={journey_date!r} with seq {curr_seq}->{target_seq}."
                        )
                    if None in existing_seqs:
                        raise ValueError(
                            f"Duplicate historical record detected for segment {key} "
                            f"on journey_date={journey_date!r} (existing record lacks sequence)."
                        )
                    seen_occurrences.add(occ_key)
                    existing_seqs.add(seq_pair)
                else:
                    if existing_seqs:
                        raise ValueError(
                            f"Duplicate historical record detected for segment {key} "
                            f"on journey_date={journey_date!r}."
                        )
                    existing_seqs.add(None)
            else:
                if existing_dates:
                    raise ValueError(
                        f"Duplicate historical record detected for segment {key} "
                        f"at target_actual_arr_utc_ns={arr_ts_ns} (journey_date missing)."
                    )

            existing_dates.add(journey_date)

            # Task 4 delta identity: target_arr_delay_min - curr_dep_delay_min (full precision).
            delta = target_arr_delay - curr_dep_delay
            grouped[key].append((arr_ts_ns, delta, journey_date))

        buckets: dict[SegmentKey, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for key, items in grouped.items():
            ts_arr = np.array([item[0] for item in items], dtype=np.int64)
            delta_arr = np.array([item[1] for item in items], dtype=np.float64)
            jd_arr = np.array([item[2] for item in items], dtype=object)
            order = np.argsort(ts_arr, kind="mergesort")
            buckets[key] = (ts_arr[order], delta_arr[order], jd_arr[order])

        return cls(buckets)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "HistoryIndex":
        """Build an H1 HistoryIndex from an injected pandas DataFrame.

        Validates required columns and strictly validates H1 timestamps.
        Any extra columns (including weather columns) are ignored.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}.")

        missing_cols = sorted(REQUIRED_HISTORY_COLUMNS - set(df.columns))
        if missing_cols:
            raise ValueError(f"Missing required history DataFrame columns: {missing_cols}.")

        has_journey_date = "journey_date" in df.columns
        has_curr_seq = "curr_seq" in df.columns
        has_target_seq = "target_seq" in df.columns
        records: list[HistoricalSegmentRecord] = []

        for row in df.to_dict(orient="records"):
            horizon = normalize_horizon(row["horizon"])
            if horizon != HORIZON_H1:
                continue

            ts_utc = to_utc_timestamp(row["target_actual_arr_utc"], "target_actual_arr_utc")
            records.append(
                HistoricalSegmentRecord(
                    horizon=horizon,
                    train_number=row["train_number"],
                    curr_station=row["curr_station"],
                    target_station=row["target_station"],
                    curr_dep_delay_min=row["curr_dep_delay_min"],
                    target_arr_delay_min=row["target_arr_delay_min"],
                    target_actual_arr_utc=ts_utc,
                    journey_date=row["journey_date"] if has_journey_date else None,
                    curr_seq=row["curr_seq"] if has_curr_seq else None,
                    target_seq=row["target_seq"] if has_target_seq else None,
                )
            )

        return cls.from_records(records)

    def query_prior_deltas(
        self,
        horizon: str,
        train_number: str,
        curr_station: str,
        target_station: str,
        prediction_issue_time_utc: datetime,
        exclude_journey_date: object | None = None,
    ) -> tuple[int, float | None]:
        """Return (prior_sample_count, median_delta_or_none) strictly before issue time.

        Enforces:
        - prior.target_actual_arr_utc < prediction_issue_time_utc
        - when exclude_journey_date is provided, excludes observations from that same
          canonical journey_date (same-journey self-leakage protection).
        Returns median_delta=None when prior_sample_count < MIN_HIST_SAMPLES (3).
        """
        norm_horizon = normalize_horizon(horizon)
        if norm_horizon != HORIZON_H1:
            raise ValueError(f"HistoryIndex supports only H1 in FG-012, got {horizon!r}.")

        key: SegmentKey = (
            norm_horizon,
            normalize_train_number(train_number),
            normalize_station_code(curr_station),
            normalize_station_code(target_station),
        )
        issue_ns = to_utc_ns(prediction_issue_time_utc, "prediction_issue_time_utc")
        excl_jd = _normalize_optional_journey_date(exclude_journey_date)

        bucket = self._buckets.get(key)
        if bucket is None:
            return 0, None

        ts_arr, delta_arr, jd_arr = bucket
        # side="left" returns the first index where ts_arr[i] >= issue_ns,
        # so delta_arr[:pos] strictly satisfies prior.target_actual_arr_utc < issue_ns.
        pos = int(np.searchsorted(ts_arr, issue_ns, side="left"))
        eligible_deltas = delta_arr[:pos]
        if excl_jd is not None and pos > 0:
            mask = jd_arr[:pos] != excl_jd
            eligible_deltas = eligible_deltas[mask]

        count = int(eligible_deltas.shape[0])
        if count < MIN_HIST_SAMPLES:
            return count, None

        median_delta = float(np.median(eligible_deltas))
        return count, median_delta
