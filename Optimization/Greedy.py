import time
import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from bisect import bisect_right, bisect_left

from Donor import Donor, DonorType
from Sessions import Session
from validate_solution import validate_solution

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
MAX_TRAVEL_KM = 3
MIN_GAP_DAYS = 60
MIN_AGE = 18

MAX_DONATIONS_MALE_365 = 4
MAX_DONATIONS_FEMALE_365 = 3
ANNUAL_WINDOW_DAYS = 365

BASE_INVITE_COST = 1
W_DIST = 1.0
W_INVITES = 1.0
USE_BOTH_SITES = True


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

EARTH_RADIUS_KM = 6371.0

def _haversine_km(lat1, lon1, lat2, lon2):
    """Shared vectorized haversine calculation in kilometers."""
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

    # Safer against tiny floating-point errors where a becomes 1.00000000002
    a = np.clip(a, 0.0, 1.0)

    return EARTH_RADIUS_KM * (2 * np.arcsin(np.sqrt(a)))


def haversine_pairs(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance between paired coordinate arrays."""
    return _haversine_km(lat1, lon1, lat2, lon2)


def haversine_vectorized(lat1_arr, lon1_arr, lat2, lon2):
    """Haversine distance from arrays of points to a single point."""
    return _haversine_km(lat1_arr, lon1_arr, lat2, lon2)



# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def update_donor_states(donors: list, sessions: list, invites: list[tuple]):
    """
    Updates donor objects in-place based on the solver results.
    Adds session.last_date to d.past_donations (the assumed donation date).
    """
    if not invites:
        print("No invites to process for state update.")
        return

    print(f"Updating states for {len(invites)} donor-session assignments...")

    donor_map = {d.id: d for d in donors}
    session_map = {s.id: s for s in sessions}

    for d_id, s_id in invites:
        if d_id not in donor_map or s_id not in session_map:
            continue

        donor = donor_map[d_id]
        session = session_map[s_id]

        if isinstance(donor.past_donations, np.ndarray):
            donor.past_donations = donor.past_donations.tolist()

        donor.past_donations.append(session.last_date)
        donor.past_donations.sort()
        donor.yearly_invites_sent = int(getattr(donor, "yearly_invites_sent", 0)) + 1

    print("Donor states updated successfully.")


# ---------------------------------------------------------
# GREEDY SOLVER
# ---------------------------------------------------------

def solve_greedy(donors, sessions, monthly_demand, allow_partial=False,
                 max_invites_per_year=None):
    """
    Greedy-only solver for blood donation scheduling.

    Same preprocessing, pairing, and greedy heuristic as GurobyGreedy.py
    but without building or running a Gurobi model.

    Returns list of (donor_id, session_id) tuples if the greedy meets
    all demand, or empty list otherwise.
    """
    print("Initializing Greedy-Only Solver...")
    t_start_total = time.perf_counter()

    print(f"  MAX_TRAVEL_KM = {MAX_TRAVEL_KM}")
    print(f"  MIN_GAP_DAYS = {MIN_GAP_DAYS}")
    print(f"  Max invites / donor / year = {max_invites_per_year}")

    # ---------------------------------------------------------
    # 1. PREPROCESSING
    # ---------------------------------------------------------
    print("Preprocessing data structures...")

    sessions.sort(key=lambda x: x.first_date)

    for d in donors:
        if isinstance(d.past_donations, np.ndarray):
            d.past_donations = d.past_donations.tolist()
        if d.past_donations:
            d.past_donations.sort()

    num_donors = len(donors)
    all_donor_indices = np.arange(num_donors, dtype=np.int32)

    d_lats_1 = np.array([d.prefered_donation_site_1_lat for d in donors], dtype=np.float64)
    d_lons_1 = np.array([d.prefered_donation_site_1_long for d in donors], dtype=np.float64)
    d_lats_2 = np.array([d.prefered_donation_site_2_lat for d in donors], dtype=np.float64)
    d_lons_2 = np.array([d.prefered_donation_site_2_long for d in donors], dtype=np.float64)

    if not USE_BOTH_SITES:
        print("  USE_BOTH_SITES=False: ignoring preferred site 2 for all donors.")
        d_lats_2[:] = np.nan
        d_lons_2[:] = np.nan

    d_birth_ords = np.array([d.birth_date.toordinal() for d in donors], dtype=np.int32)
    d_max_ages = np.array([d.max_donation_age for d in donors], dtype=np.int32)
    d_prob = np.array([d.donor_type.probability for d in donors], dtype=np.float64)
    is_hf = np.array([d.is_high_frequency for d in donors], dtype=bool)

    d_susp_ends = np.zeros(num_donors, dtype=np.int32)
    for i, d in enumerate(donors):
        susp_date, susp_days = d.last_suspension
        if susp_days > 0:
            d_susp_ends[i] = (susp_date + pd.Timedelta(days=susp_days)).toordinal()

    d_last_donation = np.full(num_donors, -9999, dtype=np.int32)
    for i, d in enumerate(donors):
        if d.past_donations:
            d_last_donation[i] = d.past_donations[-1].toordinal()

    # ---------------------------------------------------------
    # 2. PAIR GENERATION
    # ---------------------------------------------------------
    print("Generating donor-session pairs...")
    t_pair = time.perf_counter()

    flat_d_inds = []
    flat_s_inds = []

    pair_count = 0
    idx_by_session = [[] for _ in range(len(sessions))]
    idx_by_donor = [[] for _ in range(len(donors))]
    idx_by_demand = defaultdict(list)

    for s_idx, s in enumerate(tqdm(sessions, desc="Pair generation", unit="session")):
        s_lat, s_lon = s.coords
        s_first_date_ord = s.first_date.toordinal()

        candidate_indices = all_donor_indices

        # Filter: Age
        ages = (s_first_date_ord - d_birth_ords[candidate_indices]) // 365
        mask = (ages >= MIN_AGE) & (ages <= d_max_ages[candidate_indices])
        survivors = candidate_indices[mask]
        if len(survivors) == 0:
            continue

        # Filter: Suspension
        mask = s_first_date_ord >= d_susp_ends[survivors]
        survivors = survivors[mask]
        if len(survivors) == 0:
            continue

        # Filter: Gap from last donation
        mask = (s_first_date_ord - d_last_donation[survivors]) >= MIN_GAP_DAYS
        survivors = survivors[mask]
        if len(survivors) == 0:
            continue

        # Filter: Distance
        dist1 = haversine_vectorized(d_lats_1[survivors], d_lons_1[survivors], s_lat, s_lon)
        dist2 = haversine_vectorized(d_lats_2[survivors], d_lons_2[survivors], s_lat, s_lon)
        dist1 = np.where(np.isnan(dist1), np.inf, dist1)
        dist2 = np.where(np.isnan(dist2), np.inf, dist2)
        min_dist = np.minimum(dist1, dist2)
        mask = min_dist <= MAX_TRAVEL_KM
        final_candidates = survivors[mask]

        if len(final_candidates) == 0:
            continue

        month_key = s.first_date.strftime("%Y-%m")

        for d_idx in final_candidates:
            flat_d_inds.append(d_idx)
            flat_s_inds.append(s_idx)

            idx_by_session[s_idx].append(pair_count)
            idx_by_donor[d_idx].append(pair_count)

            donor = donors[d_idx]
            idx_by_demand[(month_key, donor.abo, donor.rh)].append(pair_count)

            pair_count += 1

    print(f"Generated {pair_count} pairs in {time.perf_counter() - t_pair:.2f}s")
    if pair_count == 0:
        print("No feasible donor-session pairs found.")
        return []

    # ---------------------------------------------------------
    # 2.5 DEMAND FEASIBILITY CHECK (warnings only, no early exit)
    # ---------------------------------------------------------
    print("Running demand feasibility checks...")
    demand_warnings = False
    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            p_inds = idx_by_demand.get((mk, abo, rh), [])

            if not p_inds:
                print(f"  WARNING: 0 candidate pairs for demand ({mk}, {abo}{rh}). Required: {req}.")
                demand_warnings = True
                continue

            unique_donor_inds = set(flat_d_inds[i] for i in p_inds)
            max_possible_supply = sum(d_prob[d_idx] for d_idx in unique_donor_inds)

            if max_possible_supply < req:
                print(f"  WARNING: Impossible to fully meet demand for ({mk}, {abo}{rh}).\n"
                      f"  -> Required: {req:.2f}\n"
                      f"  -> Max Possible Supply: {max_possible_supply:.2f} "
                      f"(from {len(unique_donor_inds)} unique eligible donors).")
                demand_warnings = True

    if demand_warnings:
        print("Some demand groups cannot be fully met. Solver will fill as much as possible.")
    else:
        print("Pre-check passed: Demand constraints are theoretically satisfiable.")

    # ---------------------------------------------------------
    # 2.55 CROSS-MONTH SUPPLY BUDGET CHECK (warnings only, no early exit)
    # ---------------------------------------------------------
    print("Running cross-month supply budget check...")
    t_cross = time.perf_counter()

    demand_by_blood = defaultdict(dict)
    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            demand_by_blood[(abo, rh)][mk] = req

    window_first_ord = sessions[0].first_date.toordinal() if sessions else 0
    window_last_ord = sessions[-1].last_date.toordinal() if sessions else 0

    cross_check_failed = False
    for (abo, rh), month_demands in demand_by_blood.items():
        total_demand = sum(month_demands.values())

        eligible_donors = set()
        for mk in month_demands:
            p_inds = idx_by_demand.get((mk, abo, rh), [])
            for i in p_inds:
                eligible_donors.add(flat_d_inds[i])

        total_supply = 0.0
        for d_idx in eligible_donors:
            donor = donors[d_idx]
            prob = d_prob[d_idx]
            limit = MAX_DONATIONS_MALE_365 if donor.sex == "M" else MAX_DONATIONS_FEMALE_365

            hist_in_window = 0
            if donor.past_donations:
                ws_ts = pd.Timestamp.fromordinal(window_last_ord - ANNUAL_WINDOW_DAYS + 1)
                end_ts = pd.Timestamp.fromordinal(window_last_ord)
                hist_in_window = sum(1 for t in donor.past_donations if ws_ts <= t <= end_ts)

            budget_from_annual = max(0, limit - hist_in_window)

            last_don = d_last_donation[d_idx]
            if last_don > -9999:
                earliest_ord = max(window_first_ord, last_don + MIN_GAP_DAYS)
            else:
                earliest_ord = window_first_ord

            available_span = window_last_ord - earliest_ord
            if available_span < 0:
                budget_from_gap = 0
            else:
                budget_from_gap = 1 + available_span // MIN_GAP_DAYS

            max_contributions = min(budget_from_annual, budget_from_gap)
            total_supply += prob * max_contributions

        if total_supply < total_demand - 1e-6:
            print(f"  WARNING: Cross-month supply budget exceeded for ({abo}{rh}).")
            print(f"  -> Combined demand across {len(month_demands)} months: {total_demand:.2f}")
            print(f"  -> Max supply (gap+annual adjusted): {total_supply:.2f} "
                  f"(from {len(eligible_donors)} donors)")
            print(f"  -> Shortfall: {total_demand - total_supply:.2f}")
            cross_check_failed = True

    print(f"Cross-month supply budget check took {time.perf_counter() - t_cross:.4f}s")
    if cross_check_failed:
        print("Some blood types cannot be fully supplied. Solver will fill as much as possible.")
    else:
        print("Cross-month supply budget check passed.")

    # ---------------------------------------------------------
    # 2.6 CAPACITY FEASIBILITY CHECK (warnings only, no early exit)
    # ---------------------------------------------------------
    print("Running early feasibility checks on global capacity...")

    total_capacity = sum(s.capacity for s in sessions)
    total_demand_prob = 0.0
    total_slots_needed = 0

    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            total_demand_prob += req
            p_inds = idx_by_demand.get((mk, abo, rh), [])

            if not p_inds:
                continue

            unique_donor_inds = set(flat_d_inds[i] for i in p_inds)
            probs = sorted([d_prob[d_idx] for d_idx in unique_donor_inds], reverse=True)

            accumulated_prob = 0.0
            slots_for_this_demand = 0
            for p in probs:
                accumulated_prob += p
                slots_for_this_demand += 1
                if accumulated_prob >= req - 1e-9:
                    break

            total_slots_needed += slots_for_this_demand

    if total_capacity < 0.05 * total_slots_needed:
        print(f"  WARNING: Total session capacity may be insufficient.")
        print(f"  -> Total Demand (Probabilities) Needed: {total_demand_prob:.2f}")
        print(f"  -> Minimum Donation Slots Needed: {total_slots_needed}")
        print(f"  -> Total Available Capacity in Sessions: {total_capacity}")
    else:
        print(
            f"Capacity pre-check passed: {total_capacity} total slots available vs {total_slots_needed} minimum slots needed.")

    # ---------------------------------------------------------
    # 3. GREEDY ASSIGNMENT
    # ---------------------------------------------------------
    arr_flat_d_inds = np.array(flat_d_inds, dtype=np.int32)
    arr_flat_s_inds = np.array(flat_s_inds, dtype=np.int32)

    session_first_dates_ord = np.array([s.first_date.toordinal() for s in sessions], dtype=np.int32)
    session_last_dates_ord = np.array([s.last_date.toordinal() for s in sessions], dtype=np.int32)

    donor_history_ords = []
    for d in donors:
        if d.past_donations:
            donor_history_ords.append(sorted([ts.toordinal() for ts in d.past_donations]))
        else:
            donor_history_ords.append([])

    print("Running greedy assignment...")
    greedy_start_time = time.perf_counter()

    greedy_start = np.zeros(pair_count, dtype=np.float64)

    greedy_donor_assignments = defaultdict(list)   # d_idx -> list of (first_ord, last_ord)
    greedy_session_usage = defaultdict(float)       # s_idx -> probability-weighted usage
    greedy_demand_filled = defaultdict(float)       # (month, abo, rh) -> filled so far

    # Sort demand entries: hardest to fill first (lowest candidates/demand ratio)
    demand_by_difficulty = sorted(
        [(k, v) for k, v in monthly_demand.items() if v > 0],
        key=lambda item: len(idx_by_demand.get(item[0], [])) / item[1]
    )

    print(f"\n{'Demand Key':<30} {'Candidates':>10} {'Demand':>8} {'Ratio':>8}")
    print("-" * 60)
    for (mk, abo, rh), req in demand_by_difficulty:
        n_cands = len(idx_by_demand.get((mk, abo, rh), []))
        ratio = n_cands / req
        print(f"  ({mk}, {abo}, {rh}){'':<10} {n_cands:>10} {req:>8} {ratio:>8.1f}")

    for (mk, abo, rh), req in demand_by_difficulty:
        p_inds = idx_by_demand.get((mk, abo, rh), [])
        if not p_inds:
            continue

        # Sort candidates: non-adverse donors first, then by distance within each group.
        # Adverse-reaction donors are used only after all non-adverse candidates
        # have been exhausted or cannot satisfy constraints.
        s_lats_tmp = np.array([sessions[flat_s_inds[i]].coords[0] for i in p_inds])
        s_lons_tmp = np.array([sessions[flat_s_inds[i]].coords[1] for i in p_inds])
        d_idx_tmp = np.array([flat_d_inds[i] for i in p_inds])

        dist1 = haversine_pairs(d_lats_1[d_idx_tmp], d_lons_1[d_idx_tmp], s_lats_tmp, s_lons_tmp)
        dist2 = haversine_pairs(d_lats_2[d_idx_tmp], d_lons_2[d_idx_tmp], s_lats_tmp, s_lons_tmp)
        dist1 = np.where(np.isnan(dist1), np.inf, dist1)
        dist2 = np.where(np.isnan(dist2), np.inf, dist2)
        min_dists = np.minimum(dist1, dist2)

        # adverse flag: 0 = non-adverse (preferred), 1 = adverse (last resort)
        is_adverse_pair = np.array(
            [donors[flat_d_inds[p_inds[j]]].had_severe_adverse_reaction
             for j in range(len(p_inds))],
            dtype=np.int8,
        )
        # np.lexsort sorts by last key first: adverse flag asc, then distance asc
        sorted_order = np.lexsort((min_dists, is_adverse_pair))

        for rank in sorted_order:
            if greedy_demand_filled[(mk, abo, rh)] >= req - 1e-9:
                break

            pair_idx = p_inds[rank]
            if greedy_start[pair_idx] > 0.5:
                continue

            d_idx = flat_d_inds[pair_idx]
            s_idx = flat_s_inds[pair_idx]
            prob = d_prob[d_idx]

            s_first = session_first_dates_ord[s_idx]
            s_last = session_last_dates_ord[s_idx]

            # Check capacity
            if greedy_session_usage[s_idx] + prob > sessions[s_idx].capacity + 1e-9:
                continue

            # Check annual limit
            limit = MAX_DONATIONS_MALE_365 if donors[d_idx].sex == "M" else MAX_DONATIONS_FEMALE_365
            existing = greedy_donor_assignments[d_idx]
            hist = donor_history_ords[d_idx]

            all_last_dates = sorted(hist + [ld for _, ld in existing] + [s_last])
            violated = False

            # TODO: THIS SHOULD TAKE AS INPUT THE YEAR FOR PLANNING!!!!NOT HARDCODEDDD
            cutoff_ord = pd.Timestamp("2020-01-01").toordinal()
            post_cutoff_dates = [item for item in all_last_dates if item >= cutoff_ord]

            for t in post_cutoff_dates:
                ws = t - ANNUAL_WINDOW_DAYS + 1
                count = sum(1 for dd in all_last_dates if ws <= dd <= t)
                if count > limit:
                    violated = True
                    break
            if violated:
                continue

            # Check gap constraints
            gap_ok = True
            if hist and s_first - hist[-1] < MIN_GAP_DAYS:
                gap_ok = False
            for (prev_first, prev_last) in existing:
                if s_first - prev_last < MIN_GAP_DAYS and prev_first - s_last < MIN_GAP_DAYS:
                    gap_ok = False
                    break
            if not gap_ok:
                continue

            # Check invite cap (existing = this window, yearly_invites_sent = prior windows)
            if max_invites_per_year is not None:
                prior = int(getattr(donors[d_idx], "yearly_invites_sent", 0))
                if prior + len(existing) >= max_invites_per_year:
                    continue

            # Assign
            greedy_start[pair_idx] = 1.0
            greedy_donor_assignments[d_idx].append((s_first, s_last))
            greedy_session_usage[s_idx] += prob
            greedy_demand_filled[(mk, abo, rh)] += prob

    greedy_assigned = int(greedy_start.sum())
    unfilled = sum(max(0, req - greedy_demand_filled.get(k, 0)) for k, req in monthly_demand.items() if req > 0)
    print(f"  Greedy assigned {greedy_assigned} pairs, unfilled demand: {unfilled:.6f}")
    print(f"Greedy assignment took {time.perf_counter() - greedy_start_time:.2f}s")

    # ---------------------------------------------------------
    # 4. EVALUATE & VALIDATE
    # ---------------------------------------------------------
    greedy_active_indices = np.flatnonzero(greedy_start > 0.5)

    if greedy_active_indices.size == 0:
        print("Greedy found no assignments.")
        print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
        return []

    if unfilled > 1e-6 and not allow_partial:
        print(f"Greedy could NOT meet all demand (unfilled: {unfilled:.6f}). No solution.")
        print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
        return []
    elif unfilled > 1e-6:
        print(f"Greedy partial solution (unfilled: {unfilled:.6f}). Returning best effort.")

    # Validate
    d_idx_arr = arr_flat_d_inds[greedy_active_indices]
    s_idx_arr = arr_flat_s_inds[greedy_active_indices]

    chosen_pairs = list(zip(greedy_active_indices.tolist(), d_idx_arr.tolist(), s_idx_arr.tolist()))
    demand_for_validation = None if allow_partial else monthly_demand
    is_valid, reason = validate_solution(chosen_pairs, sessions, donors, demand_for_validation)
    if not is_valid:
        print(f"Greedy solution INFEASIBLE: {reason}")
        print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
        return []

    # Score
    s_lats = np.array([s.coords[0] for s in sessions], dtype=np.float64)
    s_lons = np.array([s.coords[1] for s in sessions], dtype=np.float64)

    g_dist1 = haversine_pairs(d_lats_1[d_idx_arr], d_lons_1[d_idx_arr], s_lats[s_idx_arr], s_lons[s_idx_arr])
    g_dist2 = haversine_pairs(d_lats_2[d_idx_arr], d_lons_2[d_idx_arr], s_lats[s_idx_arr], s_lons[s_idx_arr])
    g_dist1 = np.where(np.isnan(g_dist1), np.inf, g_dist1)
    g_dist2 = np.where(np.isnan(g_dist2), np.inf, g_dist2)
    g_distances = np.minimum(g_dist1, g_dist2)
    g_avg_distance = float(g_distances.mean()) if g_distances.size else 0.0

    g_non_hf_assigned = d_idx_arr[~is_hf[d_idx_arr]]
    if g_non_hf_assigned.size:
        g_counts = np.bincount(g_non_hf_assigned, minlength=num_donors)
        g_invited_non_hf = np.flatnonzero(g_counts > 0)
        g_avg_invites_non_hf = float(g_counts[g_invited_non_hf].mean()) if g_invited_non_hf.size else 0.0
    else:
        g_avg_invites_non_hf = 0.0

    score = W_DIST * g_avg_distance + W_INVITES * g_avg_invites_non_hf

    print(f"\n  Greedy SCORE: assignments={greedy_active_indices.size}, "
          f"avg_dist={g_avg_distance:.3f}km, "
          f"avg_inv_nonHF={g_avg_invites_non_hf:.2f}, "
          f"SCORE={score:.4f}")

    invites = [(donors[d].id, sessions[s].id) for d, s in zip(d_idx_arr, s_idx_arr)]

    print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
    return invites
