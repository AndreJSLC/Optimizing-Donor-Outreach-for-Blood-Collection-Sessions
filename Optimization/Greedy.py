"""Scarcity-driven greedy heuristic for targeted blood donor outreach scheduling.

Implements Algorithm 1 from:
    Optimizing Donor Outreach for Blood Collection Sessions:
    A Scalable Decision Support Framework (Section 2.3).

Shares the exact medical-eligibility pre-filter, geographic distance evaluation,
and feasibility validation with ``BILP.py``, without requiring a commercial MILP
solver. Demand classes ``(month, ABO, Rh)`` are processed in ascending order of
candidate scarcity ``|A_{mg}| / R_{mg}``; within each class, candidate pairs are
ordered with unflagged donors first and increasing donor--session distance.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

# Allow running directly as `python Optimization/Greedy.py` from repository root
_THIS_DIR = Path(__file__).resolve().parent
_OBJECTS_DIR = _THIS_DIR.parent / "Objects"
for _p in (str(_THIS_DIR), str(_OBJECTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from BILP import (  # noqa: E402
    ANNUAL_WINDOW_DAYS,
    DEFAULT_MAX_INVITES_PER_YEAR,
    MAX_DONATIONS_FEMALE_365,
    MAX_DONATIONS_MALE_365,
    MAX_TRAVEL_KM,
    MIN_GAP_DAYS,
    NO_DATE_ORD,
    USE_BOTH_SITES,
    W_DIST,
    W_INVITES,
    build_example_instance,
    cap_violations,
    donor_eligibility_arrays,
    generate_pairs,
    site_arrays,
    update_donor_states,
)
from Donor import Donor  # noqa: E402
from Sessions import Session  # noqa: E402
from validate_solution import get_donor_probability, validate_solution  # noqa: E402


def solve_greedy(
    donors: list[Donor],
    sessions: list[Session],
    monthly_demand: dict[tuple[str, str, str], float],
    *,
    allow_partial: bool = True,
    max_invites_per_year: int | None = DEFAULT_MAX_INVITES_PER_YEAR,
    use_both_sites: bool = USE_BOTH_SITES,
    max_travel_km: float = MAX_TRAVEL_KM,
    excluded_by_month: dict[str, np.ndarray] | None = None,
    max_invitations: int | None = None,
    solve_info: dict | None = None,
) -> tuple[list[tuple], dict[tuple[str, str, str], float]]:
    """Run the scarcity-driven greedy donor--session assignment heuristic.

    Args:
        donors: List of candidate ``Donor`` objects.
        sessions: List of ``Session`` windows in the planning horizon.
        monthly_demand: Mapping ``{(YYYY-MM, abo, rh): residual_demand}``.
        allow_partial: If ``True`` (default, matching soft demand), return the
            best-effort feasible schedule even when some demand classes cannot
            be fully covered. If ``False``, return empty results on any shortfall.
        max_invites_per_year: Scalar fallback annual invitation cap for donors
            without a donor-specific ``invite_cap``. Pass ``None`` to disable
            the global cap unless per-donor caps are set.
        use_both_sites: Whether to evaluate distance against both preferred sites.
        max_travel_km: Maximum haversine distance radius in kilometers (default 3.0).
        excluded_by_month: Optional dict ``{'YYYY-MM': bool mask over donors}``
            excluding donors predicted to attend organically without invitation.
        max_invitations: Optional cap on total invitations issued in the window.
        solve_info: Optional dict populated in-place with runtime and quality metrics.

    Returns:
        ``(invites, fulfilled_demand)`` where ``invites`` is a list of
        ``(donor_id, session_id)`` tuples and ``fulfilled_demand`` maps each
        positive demand key to expected demand met by the plan.
    """
    info = solve_info if solve_info is not None else {}
    info.clear()
    t_start_total = time.perf_counter()

    # 1. Preprocess sessions and donor histories
    sessions.sort(key=lambda s: s.first_date)
    for d in donors:
        if isinstance(d.past_donations, np.ndarray):
            d.past_donations = d.past_donations.tolist()
        if d.past_donations:
            d.past_donations.sort()
        if d.wb_donations is not None:
            if isinstance(d.wb_donations, np.ndarray):
                d.wb_donations = d.wb_donations.tolist()
            if d.wb_donations:
                d.wb_donations.sort()

    num_donors = len(donors)
    sites = site_arrays(donors, use_both_sites=use_both_sites)
    d_prob = np.array([get_donor_probability(d) for d in donors], dtype=np.float64)
    is_hf = np.array([bool(d.is_high_frequency) for d in donors], dtype=bool)
    is_adverse = np.array([bool(d.had_severe_adverse_reaction) for d in donors], dtype=bool)
    elig = donor_eligibility_arrays(donors)

    # 2. Generate the exact same feasible donor--session pair set as the MILP
    t_pair = time.perf_counter()
    pairs = generate_pairs(
        donors,
        sessions,
        elig,
        sites,
        max_travel_km=max_travel_km,
        excluded_by_month=excluded_by_month,
    )
    flat_d_inds = pairs["flat_d_inds"]
    flat_s_inds = pairs["flat_s_inds"]
    flat_dist = np.asarray(pairs["flat_distances"], dtype=np.float64)
    idx_by_demand = pairs["idx_by_demand"]
    pair_count = pairs["pair_count"]

    info.update({
        "pairs": int(pair_count),
        "pair_generation_seconds": round(time.perf_counter() - t_pair, 3),
        "donors_with_pairs": int(sum(1 for p in pairs["idx_by_donor"] if p)),
        "use_both_sites": bool(use_both_sites),
    })
    print(f"Generated {pair_count:,} feasible pairs in {time.perf_counter() - t_pair:.2f}s")

    if pair_count == 0:
        info["status_name"] = "NO_PAIRS"
        return [], {}

    arr_d = np.asarray(flat_d_inds, dtype=np.int32)
    arr_s = np.asarray(flat_s_inds, dtype=np.int32)
    s_first = np.array([s.first_date.toordinal() for s in sessions], dtype=np.int32)
    s_last = np.array([s.last_date.toordinal() for s in sessions], dtype=np.int32)
    year_cutoff = pd.Timestamp(
        year=min(s.first_date for s in sessions).year, month=1, day=1
    ).toordinal()

    last_draw = elig["last_draw"]
    wb_hist = [
        sorted(pd.Timestamp(ts).toordinal() for ts in d.effective_wb_donations)
        if d.effective_wb_donations
        else []
        for d in donors
    ]
    limit_by_donor = np.array(
        [MAX_DONATIONS_MALE_365 if d.sex == "M" else MAX_DONATIONS_FEMALE_365 for d in donors],
        dtype=np.int16,
    )
    prior_invites = np.array(
        [int(getattr(d, "yearly_invites_sent", 0)) for d in donors], dtype=np.int32
    )

    has_per_donor_caps = any(getattr(d, "invite_cap", None) is not None for d in donors)
    cap_default = 10**6 if max_invites_per_year is None else int(max_invites_per_year)
    cap_by_donor = np.array(
        [
            int(d.invite_cap) if getattr(d, "invite_cap", None) is not None else cap_default
            for d in donors
        ],
        dtype=np.int32,
    )
    wcap_by_donor = np.array(
        [
            10**6 if getattr(d, "window_cap", None) is None else int(d.window_cap)
            for d in donors
        ],
        dtype=np.int32,
    )

    # 3. Scarcity-driven greedy assignment (Algorithm 1)
    t_greedy = time.perf_counter()
    chosen = np.zeros(pair_count, dtype=bool)
    assigned: dict[int, list[tuple[int, int]]] = {}
    usage = np.zeros(len(sessions), dtype=np.float64)
    filled: dict[tuple[str, str, str], float] = {}
    n_cap = float("inf") if max_invitations is None else int(max_invitations)
    n_chosen = 0

    def _try_accept(p_idx: int) -> bool:
        """Check capacity, invitation caps, 60-day gaps, and 365-day annual limit."""
        if chosen[p_idx]:
            return False
        di = int(arr_d[p_idx])
        si = int(arr_s[p_idx])
        prob = d_prob[di]

        # Session capacity
        if usage[si] + prob > float(sessions[si].capacity) + 1e-9:
            return False

        # Annual and per-window invitation caps
        existing = assigned.get(di, [])
        if prior_invites[di] + len(existing) >= cap_by_donor[di]:
            return False
        if len(existing) >= wcap_by_donor[di]:
            return False

        # 60-day minimum interval from prior draw and already assigned sessions
        sf, sl = int(s_first[si]), int(s_last[si])
        if last_draw[di] > NO_DATE_ORD and sf - int(last_draw[di]) < MIN_GAP_DAYS:
            return False
        if any(sf - pl < MIN_GAP_DAYS and pf - sl < MIN_GAP_DAYS for pf, pl in existing):
            return False

        # Rolling 365-day annual whole-blood limit
        all_last = sorted(wb_hist[di] + [pl for _, pl in existing] + [sl])
        lim = int(limit_by_donor[di])
        if any(
            sum(1 for dd in all_last if t_end - ANNUAL_WINDOW_DAYS + 1 <= dd <= t_end) > lim
            for t_end in all_last
            if t_end >= year_cutoff
        ):
            return False

        chosen[p_idx] = True
        assigned.setdefault(di, []).append((sf, sl))
        usage[si] += prob
        return True

    # Order demand classes from scarcest to most abundant (|A_{mg}| / R_{mg})
    demand_classes = sorted(
        [(k, float(v)) for k, v in monthly_demand.items() if v > 0],
        key=lambda item: len(idx_by_demand.get(item[0], [])) / item[1],
    )

    for key, req in demand_classes:
        if n_chosen >= n_cap:
            break
        p_inds = np.asarray(idx_by_demand.get(key, []), dtype=np.int64)
        filled.setdefault(key, 0.0)
        if len(p_inds) == 0:
            continue

        # Prefer unflagged donors first, then ascending donor--session distance
        order = np.lexsort((flat_dist[p_inds], is_adverse[arr_d[p_inds]].astype(np.int8)))
        for rank in order:
            if filled[key] >= req - 1e-9 or n_chosen >= n_cap:
                break
            p_idx = int(p_inds[rank])
            if _try_accept(p_idx):
                filled[key] += d_prob[int(arr_d[p_idx])]
                n_chosen += 1

    info["greedy_seconds"] = round(time.perf_counter() - t_greedy, 3)

    # 4. Validate and summarize
    active = np.flatnonzero(chosen)
    unfilled = sum(
        max(0.0, float(req) - filled.get(k, 0.0))
        for k, req in monthly_demand.items()
        if req > 0
    )

    if active.size == 0 or (unfilled > 1e-6 and not allow_partial):
        info["status_name"] = "INFEASIBLE" if unfilled > 1e-6 else "EMPTY"
        return [], {}

    d_idx_arr = arr_d[active]
    s_idx_arr = arr_s[active]
    chosen_pairs = list(zip(active.tolist(), d_idx_arr.tolist(), s_idx_arr.tolist()))
    is_valid, reason = validate_solution(
        chosen_pairs, sessions, donors, None if allow_partial else monthly_demand
    )
    if not is_valid:
        raise RuntimeError(f"Greedy solution validation failed: {reason}")

    if max_invites_per_year is not None or has_per_donor_caps:
        counts = np.bincount(d_idx_arr, minlength=num_donors)
        if cap_violations(prior_invites, counts, cap_by_donor, wcap_by_donor).any():
            raise RuntimeError("Greedy solution exceeded an annual or per-window invitation cap.")

    avg_distance = float(flat_dist[active].mean())
    non_hf_assigned = d_idx_arr[~is_hf[d_idx_arr]]
    if non_hf_assigned.size:
        c_nonhf = np.bincount(non_hf_assigned, minlength=num_donors)
        avg_invites_non_hf = float(c_nonhf[c_nonhf > 0].mean())
    else:
        avg_invites_non_hf = 0.0

    adverse_invitations = int(is_adverse[d_idx_arr].sum())
    invites = [(donors[int(d)].id, sessions[int(s)].id) for d, s in zip(d_idx_arr, s_idx_arr)]
    fulfilled_demand = {
        k: min(float(v), float(filled.get(k, 0.0)))
        for k, v in monthly_demand.items()
        if v > 0
    }

    info.update({
        "status_name": "GREEDY_DONE",
        "assignments": int(active.size),
        "adverse_invitations": adverse_invitations,
        "total_unfilled": float(unfilled),
        "avg_distance_km": avg_distance,
        "avg_invites_non_hf": avg_invites_non_hf,
        "score": W_DIST * avg_distance + W_INVITES * avg_invites_non_hf,
        "total_process_seconds": round(time.perf_counter() - t_start_total, 3),
    })

    print(
        f"Greedy summary: assignments={active.size}, "
        f"avg_dist={avg_distance:.3f} km, "
        f"avg_inv_nonHF={avg_invites_non_hf:.2f}, "
        f"adverse={adverse_invitations}, "
        f"unfilled={unfilled:.4f}"
    )
    return invites, fulfilled_demand


if __name__ == "__main__":
    donors_ex, sessions_ex, demand_ex = build_example_instance()
    metrics: dict = {}
    invites_ex, fulfilled_ex = solve_greedy(
        donors_ex, sessions_ex, demand_ex, solve_info=metrics
    )
    print("\nSelected invitations:", invites_ex)
    print("Fulfilled demand:", fulfilled_ex)
    print("Metrics:", metrics)
    update_donor_states(donors_ex, sessions_ex, invites_ex)
