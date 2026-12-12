"""Feasibility validator for blood donor outreach schedules."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import time

import pandas as pd

MIN_GAP_DAYS = 60
MAX_DONATIONS_MALE_365 = 4
MAX_DONATIONS_FEMALE_365 = 3
ANNUAL_WINDOW_DAYS = 365


def get_donor_probability(donor) -> float:
    """Return the donor's planned attendance probability ``p_i``."""
    prob = getattr(donor, "show_up_prob", None)
    if prob is not None:
        return float(prob)
    donor_type = getattr(donor, "donor_type", None)
    probability = getattr(donor_type, "probability", None)
    if probability is None:
        raise AttributeError(
            "Donor object must define show_up_prob or donor_type.probability."
        )
    return float(probability)


def _effective_wb_history(donor) -> list[int]:
    """Return sorted whole-blood draw ordinals for the rolling 365-day cap."""
    wb = getattr(donor, "wb_donations", None)
    hist = donor.past_donations if wb is None else wb
    return sorted(pd.Timestamp(t).toordinal() for t in hist) if hist else []


def _all_draw_history(donor) -> list[int]:
    """Return sorted draw ordinals (all blood draws) for the 60-day interval."""
    hist = getattr(donor, "past_donations", None)
    return sorted(pd.Timestamp(t).toordinal() for t in hist) if hist else []


def validate_solution(
    chosen_pairs,
    sessions,
    donors,
    monthly_demand=None,
    exit_on_non_demand_violation: bool = False,
) -> tuple[bool, str]:
    """Verify hard feasibility constraints of a donor--session assignment.

    Checks:
      1. Session capacity: ``sum_{i} p_i x_{ij} <= capacity_j`` for each session.
      2. Minimum inter-donation interval: at least ``MIN_GAP_DAYS`` (60 days)
         between the donor's last prior blood draw and ``first_date``, and
         between consecutive assigned session-windows
         (``next.first_date - prev.last_date >= 60``).
      3. Rolling 365-day annual whole-blood limit: at most 4 draws for men and
         3 for women in every 365-day window ending at an assigned ``last_date``.
      4. Optional hard monthly demand: ``sum p_i x_{ij} >= demand`` when
         ``monthly_demand`` is supplied.

    Args:
        chosen_pairs: Iterable of ``(pair_index, donor_index, session_index)``.
        sessions: List of ``Session`` objects indexed by ``session_index``.
        donors: List of ``Donor`` objects indexed by ``donor_index``.
        monthly_demand: Optional dict ``{(YYYY-MM, abo, rh): required_units}``.
            Pass ``None`` when validating soft-demand solutions.
        exit_on_non_demand_violation: If ``True``, raise ``SystemExit`` on any
            capacity, gap, or annual-limit violation.

    Returns:
        ``(is_valid, reason)`` where ``reason`` is ``"OK"`` on success.
    """
    t_validate = time.perf_counter()

    def _fail(reason: str, is_demand_violation: bool = False) -> tuple[bool, str]:
        print(f"  validate_solution took {time.perf_counter() - t_validate:.4f}s")
        if exit_on_non_demand_violation and not is_demand_violation:
            raise SystemExit(f"Invalid schedule: {reason}")
        return False, reason

    donor_sessions: dict[int, list[tuple[int, int]]] = defaultdict(list)
    session_filled: dict[int, float] = defaultdict(float)

    for _, d_idx, s_idx in chosen_pairs:
        s = sessions[s_idx]
        donor = donors[d_idx]
        session_filled[s_idx] += get_donor_probability(donor)
        donor_sessions[d_idx].append((s.first_date.toordinal(), s.last_date.toordinal()))

    # 1. Session capacity
    for s_idx, filled in session_filled.items():
        capacity = float(sessions[s_idx].capacity)
        if filled > capacity + 1e-6:
            return _fail(
                f"Session {sessions[s_idx].id}: expected load {filled:.4f} > capacity {capacity:.4f}"
            )

    # 2. Minimum 60-day interval and rolling 365-day whole-blood limit
    for d_idx, session_pairs in donor_sessions.items():
        session_pairs.sort(key=lambda x: x[0])
        donor = donors[d_idx]
        limit = MAX_DONATIONS_MALE_365 if donor.sex == "M" else MAX_DONATIONS_FEMALE_365
        all_hist = _all_draw_history(donor)
        wb_hist = _effective_wb_history(donor)

        if all_hist and session_pairs:
            gap = session_pairs[0][0] - all_hist[-1]
            if gap < MIN_GAP_DAYS:
                return _fail(f"Donor {donor.id}: gap from history {gap}d < {MIN_GAP_DAYS}d")

        for i in range(len(session_pairs) - 1):
            gap = session_pairs[i + 1][0] - session_pairs[i][1]
            if gap < MIN_GAP_DAYS:
                return _fail(
                    f"Donor {donor.id}: gap between assigned sessions {gap}d < {MIN_GAP_DAYS}d"
                )

        new_last_dates = [ld for _, ld in session_pairs]
        combined = sorted(wb_hist + new_last_dates)
        for t in new_last_dates:
            ws = t - ANNUAL_WINDOW_DAYS + 1
            count = bisect_right(combined, t) - bisect_left(combined, ws)
            if count > limit:
                return _fail(
                    f"Donor {donor.id}: {count} whole-blood draws in 365d window "
                    f"ending at {pd.Timestamp.fromordinal(t).date()} (limit={limit})"
                )

    # 3. Optional hard demand check
    if monthly_demand:
        demand_filled: dict[tuple[str, str, str], float] = defaultdict(float)
        for _, d_idx, s_idx in chosen_pairs:
            s = sessions[s_idx]
            donor = donors[d_idx]
            month_key = s.first_date.strftime("%Y-%m")
            demand_filled[(month_key, donor.abo, donor.rh)] += get_donor_probability(donor)

        for (mk, abo, rh), req in monthly_demand.items():
            if req > 0:
                filled = demand_filled.get((mk, abo, rh), 0.0)
                if filled < req - 1e-6:
                    return _fail(
                        f"Demand ({mk}, {abo}{rh}): filled {filled:.4f} < required {req:.4f}",
                        is_demand_violation=True,
                    )

    print(f"  validate_solution took {time.perf_counter() - t_validate:.4f}s")
    return True, "OK"
