"""Constants for the FogGuard v1 H1 delay prediction engine (FG-012)."""

from __future__ import annotations

HORIZON_H1 = "H1"
SUPPORTED_HORIZONS: dict[str, int] = {HORIZON_H1: 1}

# Tracked separately so H12 is always rejected with an explicit experimental notice.
DEFERRED_HORIZONS: dict[str, int] = {"H3": 3, "H6": 6}
EXPERIMENTAL_HORIZONS: dict[str, int] = {"H12": 12}

# Minimum strictly prior completed observations required for historical delta adjustment.
# Matches Task 4 script 14_build_task4_multihorizon_dataset.py (dpos >= 3).
MIN_HIST_SAMPLES = 3

# Prediction method identifiers (aligned with draft Contract 3).
METHOD_HIST_ADJ_PERSISTENCE = "2_hist_segment_adj_persistence"
METHOD_PERSISTENCE_FALLBACK = "persistence_fallback"
METHOD_UNAVAILABLE = "unavailable"

# Reference-only mapping from Task 4 (used there only for missing station coordinates,
# NOT applied inside delta_index). Do NOT apply automatically until Member 3 confirms
# the canonical station alias policy.
STATION_ALIASES_PENDING_APPROVAL: dict[str, str] = {
    "AYC": "FD",
    "DDU": "MGS",
}

REQUIRED_HISTORY_COLUMNS: frozenset[str] = frozenset(
    {
        "horizon",
        "train_number",
        "curr_station",
        "target_station",
        "curr_dep_delay_min",
        "target_arr_delay_min",
        "target_actual_arr_utc",
    }
)
