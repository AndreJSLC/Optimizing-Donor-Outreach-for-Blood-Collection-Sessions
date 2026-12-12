"""Exact MILP/BILP solver for targeted blood donor outreach scheduling.

Implements the mixed-integer linear programming formulation described in:
    Optimizing Donor Outreach for Blood Collection Sessions:
    A Scalable Decision Support Framework (Sections 2.2--2.4).

Key modeling features:
  - Binary donor--session invitation variables x_{ij} over feasible pairs within
    a maximum travel radius (default 3 km) of either preferred location.
  - Continuous soft-demand slack variables s_{mg} >= 0 penalized in the objective
    (pass ``soft_demand=False`` for a hard-demand binary ILP).
  - Exact maximal-clique encoding of 60-day minimum inter-donation interval
    constraints over the donor's session-window interval conflict graph.
  - Exact dominated annual-limit pruning using earliest-end-first compatible
    session bounds, omitting 365-day rolling rows already implied by the 60-day
    interval constraints without altering the feasible set.
  - Tightened big-M repeat-invitation burden indicators y_i for non-high-frequency
    donors and capped adverse-reaction penalties w_i.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress bar
    def tqdm(iterable, **_kwargs):
        return iterable

# Allow running directly as `python Optimization/BILP.py` from repository root
_THIS_DIR = Path(__file__).resolve().parent
_OBJECTS_DIR = _THIS_DIR.parent / "Objects"
for _p in (str(_THIS_DIR), str(_OBJECTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Donor import Donor, DonorType  # noqa: E402
from Sessions import Session  # noqa: E402
from validate_solution import get_donor_probability, validate_solution  # noqa: E402

# ---------------------------------------------------------------------------
# Default Configuration (matching Section 2.2--2.4 of the paper)
# ---------------------------------------------------------------------------
EARTH_RADIUS_KM = 6371.0
NO_DATE_ORD = -9999

MAX_TRAVEL_KM = 3.0
MIN_GAP_DAYS = 60
MIN_AGE = 18

MAX_DONATIONS_MALE_365 = 4
MAX_DONATIONS_FEMALE_365 = 3
ANNUAL_WINDOW_DAYS = 365

W_DIST = 1.0
W_INVITES = 1.0
W_ADVERSE = 10.0
W_DEMAND_PENALTY = 1000.0

FLAG_RULE = "cap"
USE_BOTH_SITES = True
DEFAULT_MAX_INVITES_PER_YEAR = 5

DEFAULT_THREADS = 4
DEFAULT_MIP_FOCUS = 2
DEFAULT_MIP_GAP = 0.001


# ---------------------------------------------------------------------------
# Geometry, Eligibility, and Interval-Graph Helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized haversine great-circle distance in kilometers."""
    phi1 = np.radians(lat1)
    lam1 = np.radians(lon1)
    phi2 = np.radians(lat2)
    lam2 = np.radians(lon2)

    dphi = phi2 - phi1
    dlam = lam2 - lam1

    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return EARTH_RADIUS_KM * (2.0 * np.arcsin(np.sqrt(a)))


def haversine_pairs(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance between paired coordinate arrays."""
    return _haversine_km(lat1, lon1, lat2, lon2)


def haversine_vectorized(lat1_arr, lon1_arr, lat2, lon2):
    """Haversine distance from arrays of donor coordinates to a single session."""
    return _haversine_km(lat1_arr, lon1_arr, lat2, lon2)


def flag_weight(
    p: float,
    w_adverse: float = W_ADVERSE,
    rule: str = FLAG_RULE,
    w_demand: float = W_DEMAND_PENALTY,
    max_travel_km: float = MAX_TRAVEL_KM,
) -> float:
    """Compute the objective penalty w_i for a donor flagged for a prior severe reaction.

    Under ``rule="cap"`` (Section 2.3):
        v_i = w_demand * p_i - (max_travel_km * W_DIST + W_INVITES)
        w_i = w_adverse           if v_i >= w_adverse
        w_i = max(0, v_i / 2)     otherwise

    Capping w_i ensures the flag lowers a donor's priority relative to unflagged
    alternatives without making an otherwise valuable invitation strictly
    unprofitable when demand remains unmet. Under ``rule="flat"``, returns
    ``w_adverse`` unchanged.
    """
    if rule == "flat":
        return float(w_adverse)
    if rule != "cap":
        raise ValueError(f"flag_rule must be 'cap' or 'flat', got {rule!r}")
    v_i = float(w_demand) * float(p) - (float(max_travel_km) * W_DIST + W_INVITES)
    return float(w_adverse) if v_i >= float(w_adverse) else max(0.0, 0.5 * v_i)


def maximal_interval_cliques(
    pair_arr: np.ndarray,
    first_dates: np.ndarray,
    last_dates: np.ndarray,
    min_gap_days: int = MIN_GAP_DAYS,
) -> list[list[int]]:
    """Enumerate all maximal cliques (size >= 2) of a donor's 60-day conflict graph.

    Each feasible session-window ``j`` is mapped to the half-open interval
    ``[t_j^start, t_j^end + min_gap_days)``. Two sessions conflict iff their
    intervals overlap (equivalently, ``t_{j2}^start - t_{j1}^end < min_gap_days``
    when ordered by start date). Sweeping over sorted start and end+gap endpoint
    events identifies every maximal clique in O(n log n) time; imposing
    ``sum_{j in C} x_{ij} <= 1`` over all maximal cliques preserves the exact
    integer feasible set while reducing constraint counts by more than an order
    of magnitude relative to pairwise inequalities.
    """
    n = len(pair_arr)
    if n < 2:
        return []

    events: list[tuple[int, int, int]] = []
    for i in range(n):
        events.append((int(first_dates[i]), 1, i))
        events.append((int(last_dates[i]) + int(min_gap_days), 0, i))
    events.sort()

    cliques: list[list[int]] = []
    active: set[int] = set()
    grew = False
    m = len(events)
    pos = 0

    while pos < m:
        day = events[pos][0]
        # Process interval departures before arrivals at the same day
        end_start = pos
        while pos < m and events[pos][0] == day and events[pos][1] == 0:
            pos += 1
        if pos > end_start:
            if grew and len(active) >= 2:
                cliques.append([int(pair_arr[idx]) for idx in sorted(active)])
            grew = False
            for q in range(end_start, pos):
                active.remove(events[q][2])

        start_begin = pos
        while pos < m and events[pos][0] == day and events[pos][1] == 1:
            active.add(events[pos][2])
            pos += 1
        if pos > start_begin:
            grew = True

    return cliques


def max_gap_compatible(
    first_ords: np.ndarray,
    last_ords: np.ndarray,
    gap_days: int = MIN_GAP_DAYS,
) -> int:
    """Return the maximum number of mutually gap-compatible sessions for one donor.

    Models each session as the half-open interval ``[first, last + gap_days)``
    and solves the maximum independent set of this interval graph optimally via
    earliest-end-first greedy selection. Used for dominated annual-limit pruning
    and tightened repeat-invitation big-M bounds.
    """
    if len(first_ords) == 0:
        return 0
    order = np.argsort(np.asarray(last_ords, dtype=np.int64), kind="mergesort")
    first = np.asarray(first_ords, dtype=np.int64)[order]
    end = np.asarray(last_ords, dtype=np.int64)[order] + int(gap_days)
    count = 0
    free_from = None
    for f, e in zip(first, end):
        if free_from is None or f >= free_from:
            count += 1
            free_from = e
    return count


def cap_violations(prior, current, cap, wcap) -> np.ndarray:
    """Return a boolean mask of donors exceeding their yearly or per-window cap."""
    prior_arr = np.asarray(prior, dtype=np.int64)
    curr_arr = np.asarray(current, dtype=np.int64)
    cap_arr = np.asarray(cap, dtype=np.int64)
    wcap_arr = np.asarray(wcap, dtype=np.int64)
    return ((curr_arr > 0) & (prior_arr + curr_arr > cap_arr)) | (curr_arr > wcap_arr)


def site_arrays(donors: list[Donor], use_both_sites: bool = True) -> dict[str, np.ndarray]:
    """Extract donor preferred-site coordinate arrays."""
    d_lats_1 = np.array([d.prefered_donation_site_1_lat for d in donors], dtype=np.float64)
    d_lons_1 = np.array([d.prefered_donation_site_1_long for d in donors], dtype=np.float64)
    d_lats_2 = np.array([d.prefered_donation_site_2_lat for d in donors], dtype=np.float64)
    d_lons_2 = np.array([d.prefered_donation_site_2_long for d in donors], dtype=np.float64)
    if not use_both_sites:
        d_lats_2[:] = np.nan
        d_lons_2[:] = np.nan
    return {
        "d_lats_1": d_lats_1,
        "d_lons_1": d_lons_1,
        "d_lats_2": d_lats_2,
        "d_lons_2": d_lons_2,
    }


def donor_eligibility_arrays(donors: list[Donor]) -> dict[str, np.ndarray]:
    """Precompute vectorized donor eligibility bounds for pair generation."""
    n = len(donors)
    last_draw = np.full(n, NO_DATE_ORD, dtype=np.int64)
    def_end = np.zeros(n, dtype=np.int64)
    cap_until = np.zeros(n, dtype=np.int64)
    excluded = np.zeros(n, dtype=bool)
    policy_excluded = np.zeros(n, dtype=bool)
    last_invite_end = np.full(n, NO_DATE_ORD, dtype=np.int64)
    invite_spacing = np.zeros(n, dtype=np.int64)

    for i, d in enumerate(donors):
        if d.past_donations:
            last_draw[i] = max(pd.Timestamp(t).toordinal() for t in d.past_donations)

        # Deferral end: explicit deferral_end takes precedence over legacy tuple
        d_def_end = getattr(d, "deferral_end", None)
        if d_def_end is not None and not pd.isna(d_def_end):
            def_end[i] = pd.Timestamp(d_def_end).toordinal()
        elif getattr(d, "last_suspension", None) is not None:
            susp_date, susp_days = d.last_suspension
            if susp_days > 0 and susp_date is not None and not pd.isna(susp_date):
                def_end[i] = (pd.Timestamp(susp_date) + pd.Timedelta(days=int(susp_days))).toordinal()

        # Rolling 365-day whole-blood limit pre-filter
        wb_hist = d.effective_wb_donations
        limit = MAX_DONATIONS_MALE_365 if d.sex == "M" else MAX_DONATIONS_FEMALE_365
        if len(wb_hist) >= limit:
            capth = sorted((pd.Timestamp(t).toordinal() for t in wb_hist), reverse=True)[limit - 1]
            cap_until[i] = capth + ANNUAL_WINDOW_DAYS

        excluded[i] = bool(getattr(d, "excluded_for_horizon", False))
        policy_excluded[i] = bool(getattr(d, "policy_excluded", False))
        lie = getattr(d, "last_invite_end_ord", None)
        if lie is not None:
            last_invite_end[i] = int(lie)
        invite_spacing[i] = int(getattr(d, "invite_spacing_days", 0))

    return {
        "last_draw": last_draw,
        "def_end": def_end,
        "cap_until": cap_until,
        "excluded": excluded,
        "policy_excluded": policy_excluded,
        "last_invite_end": last_invite_end,
        "invite_spacing": invite_spacing,
        "birth": np.array([d.birth_date.toordinal() for d in donors], dtype=np.int32),
        "max_age": np.array([d.max_donation_age for d in donors], dtype=np.int32),
    }


def eligible_candidates(
    elig: dict[str, np.ndarray],
    s_first_date_ord: int,
    s_last_date_ord: int,
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Return donor indices medically eligible for a session-window."""
    if candidate_indices is None:
        candidate_indices = np.arange(len(elig["birth"]), dtype=np.int32)

    ages = (s_first_date_ord - elig["birth"][candidate_indices]) // 365
    survivors = candidate_indices[
        (ages >= MIN_AGE) & (ages <= elig["max_age"][candidate_indices])
    ]
    if len(survivors) == 0:
        return survivors

    survivors = survivors[s_first_date_ord >= elig["def_end"][survivors]]
    if len(survivors) == 0:
        return survivors

    survivors = survivors[(s_first_date_ord - elig["last_draw"][survivors]) >= MIN_GAP_DAYS]
    if len(survivors) == 0:
        return survivors

    survivors = survivors[s_last_date_ord >= elig["cap_until"][survivors]]
    if len(survivors) == 0:
        return survivors

    survivors = survivors[~elig["excluded"][survivors]]
    if len(survivors) == 0:
        return survivors

    survivors = survivors[~elig["policy_excluded"][survivors]]
    if len(survivors) == 0:
        return survivors

    spacing = elig["invite_spacing"][survivors]
    return survivors[
        (spacing <= 0) | (s_first_date_ord - elig["last_invite_end"][survivors] >= spacing)
    ]


def generate_pairs(
    donors: list[Donor],
    sessions: list[Session],
    elig: dict[str, np.ndarray],
    sites: dict[str, np.ndarray],
    *,
    max_travel_km: float = MAX_TRAVEL_KM,
    excluded_by_month: dict[str, np.ndarray] | None = None,
) -> dict:
    """Generate all feasible donor--session pairs and lookup indices.

    Applies medical eligibility filters, cross-window invitation spacing,
    geographic proximity (within ``max_travel_km`` of either preferred site),
    and optional monthly organic-donor exclusions.
    """
    d_lats_1, d_lons_1 = sites["d_lats_1"], sites["d_lons_1"]
    d_lats_2, d_lons_2 = sites["d_lats_2"], sites["d_lons_2"]
    all_donor_indices = np.arange(len(donors), dtype=np.int32)

    flat_d_inds: list[int] = []
    flat_s_inds: list[int] = []
    flat_distances: list[float] = []
    idx_by_session: list[list[int]] = [[] for _ in range(len(sessions))]
    idx_by_donor: list[list[int]] = [[] for _ in range(len(donors))]
    idx_by_demand: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    pair_count = 0
    excluded_pairs = 0

    for s_idx, s in enumerate(tqdm(sessions, desc="Pair generation", unit="session")):
        s_lat, s_lon = s.coords
        s_first_ord = s.first_date.toordinal()
        s_last_ord = s.last_date.toordinal()

        survivors = eligible_candidates(elig, s_first_ord, s_last_ord, all_donor_indices)
        if len(survivors) == 0:
            continue

        dist1 = haversine_vectorized(d_lats_1[survivors], d_lons_1[survivors], s_lat, s_lon)
        dist2 = haversine_vectorized(d_lats_2[survivors], d_lons_2[survivors], s_lat, s_lon)
        dist1 = np.where(np.isnan(dist1), np.inf, dist1)
        dist2 = np.where(np.isnan(dist2), np.inf, dist2)
        min_dist = np.minimum(dist1, dist2)

        within_radius = min_dist <= float(max_travel_km)
        final_candidates = survivors[within_radius]
        final_min_dist = min_dist[within_radius]
        if len(final_candidates) == 0:
            continue

        month_key = s.first_date.strftime("%Y-%m")
        if excluded_by_month is not None and month_key in excluded_by_month:
            keep = ~excluded_by_month[month_key][final_candidates]
            excluded_pairs += int((~keep).sum())
            final_candidates = final_candidates[keep]
            final_min_dist = final_min_dist[keep]
            if len(final_candidates) == 0:
                continue

        for local_idx, d_idx in enumerate(final_candidates):
            d_i = int(d_idx)
            flat_d_inds.append(d_i)
            flat_s_inds.append(s_idx)
            flat_distances.append(float(final_min_dist[local_idx]))

            idx_by_session[s_idx].append(pair_count)
            idx_by_donor[d_i].append(pair_count)

            donor = donors[d_i]
            idx_by_demand[(month_key, donor.abo, donor.rh)].append(pair_count)
            pair_count += 1

    return {
        "flat_d_inds": flat_d_inds,
        "flat_s_inds": flat_s_inds,
        "flat_distances": flat_distances,
        "pair_count": pair_count,
        "idx_by_session": idx_by_session,
        "idx_by_donor": idx_by_donor,
        "idx_by_demand": idx_by_demand,
        "excluded_pairs": excluded_pairs,
    }


def update_donor_states(donors: list[Donor], sessions: list[Session], invites: list[tuple]) -> None:
    """Update donor objects in-place after a deterministic planning window.

    In a rolling evaluation without an external attendance simulator, each
    issued invitation increments ``yearly_invites_sent`` and appends
    ``session.last_date`` to ``past_donations`` (and ``wb_donations`` if set).
    """
    if not invites:
        print("No invites to process for state update.")
        return

    donor_map = {d.id: d for d in donors}
    session_map = {s.id: s for s in sessions}

    for d_id, s_id in invites:
        donor = donor_map.get(d_id)
        session = session_map.get(s_id)
        if donor is None or session is None:
            continue

        donor.yearly_invites_sent = int(getattr(donor, "yearly_invites_sent", 0)) + 1
        if isinstance(donor.past_donations, np.ndarray):
            donor.past_donations = donor.past_donations.tolist()
        donor.past_donations.append(session.last_date)
        donor.past_donations.sort()

        if donor.wb_donations is not None:
            if isinstance(donor.wb_donations, np.ndarray):
                donor.wb_donations = donor.wb_donations.tolist()
            donor.wb_donations.append(session.last_date)
            donor.wb_donations.sort()


# ---------------------------------------------------------------------------
# Main Exact Solver
# ---------------------------------------------------------------------------

def solve_with_BILP(
    donors: list[Donor],
    sessions: list[Session],
    monthly_demand: dict[tuple[str, str, str], float],
    *,
    soft_demand: bool = True,
    max_invites_per_year: int | None = DEFAULT_MAX_INVITES_PER_YEAR,
    w_adverse: float = W_ADVERSE,
    flag_rule: str = FLAG_RULE,
    gap_formulation: str = "clique",
    prune_annual: bool = True,
    tighten_burden: bool = True,
    use_both_sites: bool = USE_BOTH_SITES,
    max_travel_km: float = MAX_TRAVEL_KM,
    excluded_by_month: dict[str, np.ndarray] | None = None,
    greedy_invites: list[tuple] | None = None,
    warm_start: bool = False,
    mip_gap: float = DEFAULT_MIP_GAP,
    threads: int = DEFAULT_THREADS,
    mip_focus: int = DEFAULT_MIP_FOCUS,
    seed: int | None = None,
    time_limit: float | None = None,
    solve_info: dict | None = None,
) -> tuple[list[tuple], dict[tuple[str, str, str], float]]:
    """Build and solve the exact donor outreach MILP/BILP with Gurobi.

    Args:
        donors: List of candidate ``Donor`` objects.
        sessions: List of ``Session`` windows in the planning horizon.
        monthly_demand: Mapping ``{(YYYY-MM, abo, rh): residual_demand}``.
        soft_demand: If ``True`` (default), add continuous unmet-demand slack
            variables penalized by ``W_DEMAND_PENALTY`` (MILP). If ``False``,
            enforce hard demand inequalities (BILP).
        max_invites_per_year: Scalar fallback annual invitation cap for donors
            without a donor-specific ``invite_cap``. Pass ``None`` to disable
            the global cap unless per-donor caps are set.
        w_adverse: Base penalty ``W_adv`` for donors flagged with a prior more
            severe adverse reaction (default 10.0).
        flag_rule: ``"cap"`` (default, Section 2.3 capped penalty) or ``"flat"``.
        gap_formulation: ``"clique"`` (default, exact maximal-clique interval
            encoding) or ``"pairwise"``.
        prune_annual: If ``True`` (default), omit rolling 365-day annual-limit
            rows dominated by the 60-day interval constraints.
        tighten_burden: If ``True`` (default), tighten repeat-invitation burden
            big-M coefficients to ``k_i - 1`` where ``k_i`` is the donor's
            maximum feasible invitations in the window.
        use_both_sites: Whether to evaluate distance against both preferred sites.
        max_travel_km: Maximum haversine distance radius in kilometers (default 3.0).
        excluded_by_month: Optional dict ``{'YYYY-MM': bool mask over donors}``
            excluding donors predicted to attend organically without invitation.
        greedy_invites: Optional list of ``(donor_id, session_id)`` assignments
            for comparison or warm-starting (applied only when ``warm_start=True``).
        warm_start: If ``True`` and ``greedy_invites`` is given, pass as MIP start.
        mip_gap: Relative optimality gap tolerance (default ``0.001``, i.e. 0.1%).
        threads: Number of Gurobi threads (default 4).
        mip_focus: Gurobi ``MIPFocus`` parameter (default 2, proving optimality).
        seed: Optional integer random seed for Gurobi.
        time_limit: Optional solver wall-clock time limit in seconds.
        solve_info: Optional dict populated in-place with model and solve metrics.

    Returns:
        ``(invites, fulfilled_demand)`` where ``invites`` is a list of
        ``(donor_id, session_id)`` tuples and ``fulfilled_demand`` maps each
        positive demand key to expected demand met by the plan.
    """
    from gurobipy import GRB, LinExpr, Model, quicksum

    if not 0.0 < float(mip_gap) <= 1.0:
        raise ValueError(f"mip_gap must be in (0, 1], got {mip_gap!r}")
    if gap_formulation not in ("clique", "pairwise"):
        raise ValueError(f"gap_formulation must be 'clique' or 'pairwise', got {gap_formulation!r}")
    if flag_rule not in ("cap", "flat"):
        raise ValueError(f"flag_rule must be 'cap' or 'flat', got {flag_rule!r}")
    w_adverse = float(w_adverse)
    if not math.isfinite(w_adverse) or w_adverse < 0.0:
        raise ValueError(f"w_adverse must be finite and non-negative, got {w_adverse!r}")

    info = solve_info if solve_info is not None else {}
    info.clear()
    info.update({
        "status": None,
        "status_name": "NOT_STARTED",
        "sol_count": 0,
        "gap_formulation": gap_formulation,
        "prune_annual": bool(prune_annual),
        "tighten_burden": bool(tighten_burden),
        "flag_rule": flag_rule,
        "w_adverse": w_adverse,
        "use_both_sites": bool(use_both_sites),
    })

    t_start_total = time.perf_counter()
    setup_start = time.perf_counter()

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
    used_invites = np.array([int(getattr(d, "yearly_invites_sent", 0)) for d in donors], dtype=np.int32)

    has_per_donor_caps = any(getattr(d, "invite_cap", None) is not None for d in donors)
    cap_default = DEFAULT_MAX_INVITES_PER_YEAR if max_invites_per_year is None else int(max_invites_per_year)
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
    elig = donor_eligibility_arrays(donors)

    # 2. Generate feasible donor--session pairs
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
    flat_distances = pairs["flat_distances"]
    pair_count = pairs["pair_count"]
    idx_by_session = pairs["idx_by_session"]
    idx_by_donor = pairs["idx_by_donor"]
    idx_by_demand = pairs["idx_by_demand"]

    info["pairs"] = int(pair_count)
    info["pair_generation_seconds"] = round(time.perf_counter() - t_pair, 3)
    info["donors_with_pairs"] = int(sum(1 for p in idx_by_donor if p))
    print(f"Generated {pair_count:,} feasible pairs in {time.perf_counter() - t_pair:.2f}s")

    if pair_count == 0:
        info["status_name"] = "NO_PAIRS"
        return [], {}

    # Hard-demand early feasibility check
    if not soft_demand:
        for (mk, abo, rh), req in monthly_demand.items():
            if req > 0:
                p_inds = idx_by_demand.get((mk, abo, rh), [])
                unique_donors = {flat_d_inds[i] for i in p_inds}
                max_supply = sum(d_prob[d_idx] for d_idx in unique_donors)
                if max_supply < req - 1e-9:
                    print(
                        f"Infeasible hard demand for ({mk}, {abo}{rh}): "
                        f"required {req:.2f}, max possible supply {max_supply:.2f}."
                    )
                    info["status_name"] = "EARLY_INFEASIBLE"
                    return [], {}

    # 3. Build Gurobi model
    model = Model("donor_outreach_milp")
    model.Params.Threads = int(threads)
    model.Params.MIPFocus = int(mip_focus)
    model.Params.MIPGap = float(mip_gap)
    if seed is not None:
        model.Params.Seed = int(seed)
    if time_limit is not None:
        model.Params.TimeLimit = float(time_limit)

    x = model.addVars(pair_count, vtype=GRB.BINARY, name="x")
    pair_dist = np.asarray(flat_distances, dtype=np.float64)

    # Objective Term 1: total donor--session travel distance
    dist_obj = quicksum(pair_dist[i] * x[i] for i in range(pair_count))

    # Objective Term 2: repeat-invitation burden indicator y_i for non-HF donors
    s_first_ord = np.array([s.first_date.toordinal() for s in sessions], dtype=np.int64)
    s_last_ord = np.array([s.last_date.toordinal() for s in sessions], dtype=np.int64)
    k_by_donor: dict[int, int] = {}
    if tighten_burden:
        for d_idx in range(num_donors):
            d_pairs = idx_by_donor[d_idx]
            if len(d_pairs) < 2:
                continue
            si = np.asarray([flat_s_inds[p] for p in d_pairs], dtype=np.int64)
            k_gap = max_gap_compatible(s_first_ord[si], s_last_ord[si], MIN_GAP_DAYS)
            k_cap = max(0, int(cap_by_donor[d_idx]) - int(used_invites[d_idx]))
            k_by_donor[d_idx] = min(k_gap, k_cap, int(wcap_by_donor[d_idx]), len(d_pairs))

    y = {}
    for d_idx in range(num_donors):
        if is_hf[d_idx]:
            continue
        d_pairs = idx_by_donor[d_idx]
        if len(d_pairs) < 2:
            continue
        if tighten_burden and k_by_donor[d_idx] < 2:
            continue
        y_var = model.addVar(vtype=GRB.BINARY, name=f"y_{d_idx}")
        y[d_idx] = y_var
        big_m = (k_by_donor[d_idx] - 1) if tighten_burden else (len(d_pairs) - 1)
        model.addConstr(
            quicksum(x[p] for p in d_pairs) - 1 <= big_m * y_var,
            f"burden_{d_idx}",
        )
    burden_obj = quicksum(y.values()) if y else 0

    # Objective Term 3: prior severe adverse-reaction penalty (capped or flat)
    is_adverse_pair = np.array(
        [bool(donors[flat_d_inds[i]].had_severe_adverse_reaction) for i in range(pair_count)],
        dtype=bool,
    )
    adverse_pair_indices = np.flatnonzero(is_adverse_pair).tolist()
    w_by_pair = {
        i: flag_weight(d_prob[flat_d_inds[i]], w_adverse, flag_rule, W_DEMAND_PENALTY, max_travel_km)
        for i in adverse_pair_indices
    }
    flag_obj = (
        quicksum(w * x[i] for i, w in w_by_pair.items() if w > 0.0)
        if adverse_pair_indices
        else 0
    )

    # Demand constraints (soft slack or hard requirement)
    slack_vars = {}
    for (mk, abo, rh), req in monthly_demand.items():
        if req <= 0:
            continue
        p_inds = idx_by_demand.get((mk, abo, rh), [])
        if soft_demand:
            s_var = model.addVar(lb=0.0, name=f"slack_{mk}_{abo}{rh}")
            slack_vars[(mk, abo, rh)] = s_var
            lhs = quicksum(d_prob[flat_d_inds[i]] * x[i] for i in p_inds) + s_var if p_inds else s_var
            model.addConstr(lhs >= req, f"dem_{mk}_{abo}{rh}")
        else:
            model.addConstr(
                quicksum(d_prob[flat_d_inds[i]] * x[i] for i in p_inds) >= req,
                f"dem_{mk}_{abo}{rh}",
            )

    demand_penalty_obj = (
        W_DEMAND_PENALTY * quicksum(slack_vars.values()) if slack_vars else 0
    )

    model.setObjective(
        W_DIST * dist_obj + W_INVITES * burden_obj + flag_obj + demand_penalty_obj,
        GRB.MINIMIZE,
    )

    # Session capacity constraints
    for s_idx, pair_indices in enumerate(idx_by_session):
        if pair_indices:
            model.addConstr(
                quicksum(d_prob[flat_d_inds[i]] * x[i] for i in pair_indices) <= sessions[s_idx].capacity,
                f"cap_{s_idx}",
            )

    # Annual / per-window invitation cap constraints
    invite_cap_constraints_added = 0
    if max_invites_per_year is not None or has_per_donor_caps:
        for d_idx, pair_indices in enumerate(idx_by_donor):
            if not pair_indices:
                continue
            rem_invites = min(
                max(0, int(cap_by_donor[d_idx]) - int(used_invites[d_idx])),
                int(wcap_by_donor[d_idx]),
            )
            if len(pair_indices) <= rem_invites:
                continue
            model.addConstr(
                quicksum(x[p] for p in pair_indices) <= rem_invites,
                f"invite_cap_{d_idx}",
            )
            invite_cap_constraints_added += 1

    # 4. Temporal constraints: 60-day minimum interval and 365-day annual limit
    arr_flat_d_inds = np.asarray(flat_d_inds, dtype=np.int32)
    arr_flat_s_inds = np.asarray(flat_s_inds, dtype=np.int32)
    all_vars_list = [x[i] for i in range(pair_count)]

    wb_history_ords = [
        sorted(pd.Timestamp(ts).toordinal() for ts in d.effective_wb_donations)
        if d.effective_wb_donations
        else []
        for d in donors
    ]
    limit_by_donor = np.array(
        [MAX_DONATIONS_MALE_365 if d.sex == "M" else MAX_DONATIONS_FEMALE_365 for d in donors],
        dtype=np.int16,
    )

    t_temporal = time.perf_counter()
    gap_constraints_added = 0
    annual_constraints_added = 0

    for d_idx in tqdm(range(num_donors), desc="Temporal constraints", unit="donor"):
        d_pairs = idx_by_donor[d_idx]
        if not d_pairs:
            continue

        pair_arr = np.asarray(d_pairs, dtype=np.int32)
        s_inds = arr_flat_s_inds[pair_arr]
        first_dates = s_first_ord[s_inds]
        last_dates = s_last_ord[s_inds]

        order = np.argsort(first_dates)
        pair_arr = pair_arr[order]
        first_dates = first_dates[order]
        last_dates = last_dates[order]
        n = len(pair_arr)

        # (a) 60-day minimum inter-donation interval constraints
        if gap_formulation == "clique":
            for clique in maximal_interval_cliques(pair_arr, first_dates, last_dates, MIN_GAP_DAYS):
                model.addLConstr(
                    LinExpr([1.0] * len(clique), [all_vars_list[p] for p in clique]),
                    GRB.LESS_EQUAL,
                    1.0,
                )
                gap_constraints_added += 1
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    if first_dates[j] - last_dates[i] >= MIN_GAP_DAYS:
                        break
                    model.addConstr(x[int(pair_arr[i])] + x[int(pair_arr[j])] <= 1)
                    gap_constraints_added += 1

        # (b) Rolling 365-day annual whole-blood donation limit constraints
        limit = int(limit_by_donor[d_idx])
        history = wb_history_ords[d_idx]
        if n + len(history) <= limit:
            continue

        seen_window_sets: set[tuple[frozenset[int], int]] = set()
        for i in range(n):
            t_end = int(last_dates[i])
            window_start = t_end - ANNUAL_WINDOW_DAYS + 1
            mask_window = (last_dates >= window_start) & (last_dates <= t_end)
            window_pairs = pair_arr[mask_window]
            if len(window_pairs) == 0:
                continue

            hist_in_window = bisect_right(history, t_end) - bisect_right(history, window_start - 1)
            allowed_new = max(0, limit - hist_in_window)

            # Skip rows dominated by feasible session count or 60-day compatibility
            if len(window_pairs) <= allowed_new:
                continue
            if prune_annual and (
                max_gap_compatible(first_dates[mask_window], last_dates[mask_window], MIN_GAP_DAYS)
                <= allowed_new
            ):
                continue

            key = (frozenset(window_pairs.tolist()), allowed_new)
            if key not in seen_window_sets:
                seen_window_sets.add(key)
                model.addLConstr(
                    LinExpr([1.0] * len(window_pairs), [all_vars_list[int(p)] for p in window_pairs]),
                    GRB.LESS_EQUAL,
                    float(allowed_new),
                )
                annual_constraints_added += 1

    print(
        f"Added {gap_constraints_added:,} gap constraints ({gap_formulation}) and "
        f"{annual_constraints_added:,} annual-limit constraints in "
        f"{time.perf_counter() - t_temporal:.2f}s"
    )

    # Optional MIP warm start from a greedy solution
    if warm_start and greedy_invites is not None:
        donor_id_to_idx = {d.id: i for i, d in enumerate(donors)}
        session_id_to_idx = {s.id: i for i, s in enumerate(sessions)}
        pair_lookup = {(flat_d_inds[p], flat_s_inds[p]): p for p in range(pair_count)}
        start_vals = np.zeros(pair_count, dtype=np.float64)
        for d_id, s_id in greedy_invites:
            di = donor_id_to_idx.get(d_id)
            si = session_id_to_idx.get(s_id)
            if di is not None and si is not None and (di, si) in pair_lookup:
                start_vals[pair_lookup[(di, si)]] = 1.0
        for p in range(pair_count):
            x[p].Start = start_vals[p]

    # 5. Solve
    info["setup_seconds"] = round(time.perf_counter() - setup_start, 3)
    info["gap_constraints"] = int(gap_constraints_added)
    info["annual_constraints"] = int(annual_constraints_added)
    info["invite_cap_constraints"] = int(invite_cap_constraints_added)
    info["burden_indicators"] = int(len(y))
    info["slack_variables"] = int(len(slack_vars))

    t_solve = time.perf_counter()
    model.optimize()
    info["optimize_seconds"] = round(time.perf_counter() - t_solve, 3)

    status_names = {
        getattr(GRB.Status, k): k
        for k in dir(GRB.Status)
        if k.isupper() and isinstance(getattr(GRB.Status, k), int)
    }

    def _safe_attr(name: str):
        try:
            return getattr(model, name)
        except Exception:
            return None

    info.update({
        "status": int(model.Status),
        "status_name": status_names.get(int(model.Status), str(model.Status)),
        "sol_count": int(model.SolCount),
        "mip_gap": _safe_attr("MIPGap"),
        "objective": _safe_attr("ObjVal"),
        "objective_bound": _safe_attr("ObjBound"),
        "gurobi_runtime_seconds": _safe_attr("Runtime"),
        "num_vars": int(model.NumVars),
        "num_constrs": int(model.NumConstrs),
        "num_nzs": int(model.NumNZs),
    })

    if model.SolCount == 0:
        print("No feasible solution found.")
        return [], {}

    # 6. Extract, validate, and summarize solution
    sol_arr = np.asarray(model.getAttr(GRB.Attr.X, all_vars_list), dtype=np.float32)
    active_indices = np.flatnonzero(sol_arr > 0.5)
    if active_indices.size == 0:
        return [], {}

    d_idx_arr = arr_flat_d_inds[active_indices]
    s_idx_arr = arr_flat_s_inds[active_indices]

    chosen_pairs = list(zip(active_indices.tolist(), d_idx_arr.tolist(), s_idx_arr.tolist()))
    is_valid, reason = validate_solution(
        chosen_pairs, sessions, donors, monthly_demand if not slack_vars else None
    )
    if not is_valid:
        raise RuntimeError(f"Solution validation failed: {reason}")

    if max_invites_per_year is not None or has_per_donor_caps:
        curr_invites = np.bincount(d_idx_arr, minlength=num_donors)
        if cap_violations(used_invites, curr_invites, cap_by_donor, wcap_by_donor).any():
            raise RuntimeError("Solution exceeded an annual or per-window invitation cap.")

    avg_distance = float(pair_dist[active_indices].mean())
    non_hf_assigned = d_idx_arr[~is_hf[d_idx_arr]]
    if non_hf_assigned.size:
        counts = np.bincount(non_hf_assigned, minlength=num_donors)
        avg_invites_non_hf = float(counts[counts > 0].mean())
    else:
        avg_invites_non_hf = 0.0

    adverse_invitations = int(is_adverse_pair[active_indices].sum())
    invites = [(donors[int(d)].id, sessions[int(s)].id) for d, s in zip(d_idx_arr, s_idx_arr)]

    fulfilled_demand: dict[tuple[str, str, str], float] = {}
    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            sv = slack_vars.get((mk, abo, rh))
            fulfilled_demand[(mk, abo, rh)] = max(0.0, req - sv.X) if sv is not None else float(req)

    info.update({
        "assignments": int(active_indices.size),
        "adverse_invitations": adverse_invitations,
        "total_slack": float(sum(sv.X for sv in slack_vars.values())) if slack_vars else 0.0,
        "avg_distance_km": avg_distance,
        "avg_invites_non_hf": avg_invites_non_hf,
        "total_process_seconds": round(time.perf_counter() - t_start_total, 3),
    })

    print(
        f"MILP summary: assignments={active_indices.size}, "
        f"avg_dist={avg_distance:.3f} km, "
        f"avg_inv_nonHF={avg_invites_non_hf:.2f}, "
        f"adverse={adverse_invitations}, "
        f"gap={info['mip_gap']}"
    )
    return invites, fulfilled_demand


# Alias matching the paper's MILP terminology
solve_with_MILP = solve_with_BILP


# ---------------------------------------------------------------------------
# Synthetic Standalone Example
# ---------------------------------------------------------------------------

def build_example_instance():
    """Return a small synthetic dataset (6 donors, 4 sessions) for verification."""
    test_sessions = [
        Session(
            id="S1_FEB_A", capacity=2,
            first_date=pd.Timestamp("2024-02-10"), last_date=pd.Timestamp("2024-02-14"),
            dates=(pd.Timestamp("2024-02-10"), pd.Timestamp("2024-02-12"), pd.Timestamp("2024-02-14")),
            distrito="Lisboa", coords=(38.7223, -9.1393),
        ),
        Session(
            id="S2_FEB_B", capacity=2,
            first_date=pd.Timestamp("2024-02-20"), last_date=pd.Timestamp("2024-02-24"),
            dates=(pd.Timestamp("2024-02-20"), pd.Timestamp("2024-02-24")),
            distrito="Lisboa", coords=(38.7369, -9.1427),
        ),
        Session(
            id="S3_MAY_A", capacity=2,
            first_date=pd.Timestamp("2024-05-01"), last_date=pd.Timestamp("2024-05-05"),
            dates=(pd.Timestamp("2024-05-01"), pd.Timestamp("2024-05-03"), pd.Timestamp("2024-05-05")),
            distrito="Lisboa", coords=(38.7223, -9.1393),
        ),
        Session(
            id="S4_MAY_B", capacity=2,
            first_date=pd.Timestamp("2024-05-18"), last_date=pd.Timestamp("2024-05-20"),
            dates=(pd.Timestamp("2024-05-18"), pd.Timestamp("2024-05-20")),
            distrito="Lisboa", coords=(38.7300, -9.1350),
        ),
    ]

    test_donors = [
        Donor(
            id=1, abo="O", rh="-", birth_date=pd.Timestamp("1985-01-01"),
            max_donation_age=65, sex="M", is_high_frequency=False,
            had_severe_adverse_reaction=False,
            prefered_donation_site_1_lat=38.7223, prefered_donation_site_1_long=-9.1393,
            prefered_donation_site_2_lat=float("nan"), prefered_donation_site_2_long=float("nan"),
            last_suspension=(pd.Timestamp("2023-01-01"), 0),
            past_donations=[pd.Timestamp("2023-09-01")],
            donor_type=DonorType.REGULAR,
        ),
        Donor(
            id=2, abo="O", rh="-", birth_date=pd.Timestamp("1980-02-02"),
            max_donation_age=65, sex="M", is_high_frequency=True,
            had_severe_adverse_reaction=False,
            prefered_donation_site_1_lat=38.7369, prefered_donation_site_1_long=-9.1427,
            prefered_donation_site_2_lat=38.7223, prefered_donation_site_2_long=-9.1393,
            last_suspension=(pd.Timestamp("2023-01-01"), 0),
            past_donations=[pd.Timestamp("2023-10-10")],
            donor_type=DonorType.HIGH_FREQUENCY,
        ),
        Donor(
            id=3, abo="A", rh="+", birth_date=pd.Timestamp("1990-06-15"),
            max_donation_age=65, sex="F", is_high_frequency=True,
            had_severe_adverse_reaction=False,
            prefered_donation_site_1_lat=38.7223, prefered_donation_site_1_long=-9.1393,
            prefered_donation_site_2_lat=38.7369, prefered_donation_site_2_long=-9.1427,
            last_suspension=(pd.Timestamp("2023-01-01"), 0),
            past_donations=[pd.Timestamp("2023-06-15"), pd.Timestamp("2023-12-10")],
            donor_type=DonorType.REGULAR,
        ),
        Donor(
            id=4, abo="A", rh="+", birth_date=pd.Timestamp("1988-04-04"),
            max_donation_age=65, sex="M", is_high_frequency=False,
            had_severe_adverse_reaction=False,
            prefered_donation_site_1_lat=38.7300, prefered_donation_site_1_long=-9.1350,
            prefered_donation_site_2_lat=float("nan"), prefered_donation_site_2_long=float("nan"),
            last_suspension=(pd.Timestamp("2023-01-01"), 0),
            past_donations=[pd.Timestamp("2024-01-10")],
            donor_type=DonorType.LAPSED,
        ),
        Donor(
            id=5, abo="O", rh="-", birth_date=pd.Timestamp("1978-03-20"),
            max_donation_age=65, sex="M", is_high_frequency=False,
            had_severe_adverse_reaction=False,
            prefered_donation_site_1_lat=38.7369, prefered_donation_site_1_long=-9.1427,
            prefered_donation_site_2_lat=38.7223, prefered_donation_site_2_long=-9.1393,
            last_suspension=(pd.Timestamp("2023-01-01"), 0),
            past_donations=[pd.Timestamp("2023-08-01")],
            donor_type=DonorType.REGULAR,
        ),
        Donor(
            id=6, abo="O", rh="+", birth_date=pd.Timestamp("1995-12-12"),
            max_donation_age=65, sex="M", is_high_frequency=False,
            had_severe_adverse_reaction=True,
            prefered_donation_site_1_lat=38.7300, prefered_donation_site_1_long=-9.1350,
            prefered_donation_site_2_lat=38.7223, prefered_donation_site_2_long=-9.1393,
            last_suspension=(pd.Timestamp("2023-01-01"), 0),
            past_donations=[pd.Timestamp("2023-07-01")],
            donor_type=DonorType.NEW,
        ),
    ]

    test_demand = {
        ("2024-02", "O", "-"): 0.10,
        ("2024-02", "A", "+"): 0.05,
        ("2024-05", "A", "+"): 0.05,
        ("2024-05", "O", "+"): 0.05,
    }
    return test_donors, test_sessions, test_demand


if __name__ == "__main__":
    donors_ex, sessions_ex, demand_ex = build_example_instance()
    metrics: dict = {}
    invites_ex, fulfilled_ex = solve_with_MILP(
        donors_ex, sessions_ex, demand_ex, solve_info=metrics
    )
    print("\nSelected invitations:", invites_ex)
    print("Fulfilled demand:", fulfilled_ex)
    print("Solve metrics:", metrics)
