import math
import time
import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from bisect import bisect_right, bisect_left
import os

from gurobipy import Model, GRB, quicksum

from Donor import Donor, DonorType
from Sessions import Session
from validate_solution import validate_solution

import psutil

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
MAX_TRAVEL_KM = 3
MIN_GAP_DAYS = 60
MIN_AGE = 18
# MAX_AGE is now per-donor (donor.max_donation_age)

MAX_DONATIONS_MALE_365 = 4
MAX_DONATIONS_FEMALE_365 = 3
ANNUAL_WINDOW_DAYS = 365

BASE_INVITE_COST = 1
W_DIST = 1.0
W_INVITES = 1.0
W_ADVERSE = 10.0        # penalty per adverse-reaction donor invited; keep feasible but de-prioritise
USE_BOTH_SITES = True  # True = use both preferred sites; False = only preferred site 1
MAX_CUTS_PER_CB = 1000
is_cuts_limit = False

DEFAULT_MAX_INVITES_PER_YEAR = 5

RAM_LIMIT_GB = 224
RAM_CHECK_EVERY = 1.0

last_ram_check_time = [0.0]
last_ram_gb = [0.0]
_process = psutil.Process(os.getpid())


#returns the current RAM usage, in GB, of this Python process plus all its child processes.
def get_process_tree_ram_gb():
    total = _process.memory_info().rss
    for child in _process.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / (1024 ** 3)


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
        donor.yearly_invites_sent = int(getattr(donor, "yearly_invites_sent", 0)) + 1

        if isinstance(donor.past_donations, np.ndarray):
            donor.past_donations = donor.past_donations.tolist()

        # Append the LAST day of the session (assumed donation date)
        donor.past_donations.append(session.last_date)
        donor.past_donations.sort()

    print("Donor states updated successfully.")


# ---------------------------------------------------------
# MAIN SOLVER
# ---------------------------------------------------------

def solve_with_BILP(
    donors,
    sessions,
    monthly_demand,
    soft_demand=False,
    max_invites_per_year=None,
):
    """
    Gurobi MIP solver with explicit constraints for blood donation scheduling.

    Demand constraints are SOFT by default: unmet demand gets slack variables
    with a large penalty in the objective, so the BILP tries to fulfill as much
    demand as possible. Pass soft_demand=False to require full demand via HARD
    constraints (>= requirement).
    """
    print("Initializing Gurobi  Constraint Model...")
    setup_start_time = time.perf_counter()
    t_start_total = time.perf_counter()

    print(f"  MAX_TRAVEL_KM = {MAX_TRAVEL_KM}")
    print(f"  MIN_GAP_DAYS = {MIN_GAP_DAYS}")
    print(f"  BASE_INVITE_COST = {BASE_INVITE_COST}")
    print(f"  Max invites / donor / year = {max_invites_per_year}")

    # ---------------------------------------------------------
    # 1. PREPROCESSING
    # ---------------------------------------------------------
    print("Preprocessing data structures...")

    # Sort sessions by start date
    sessions.sort(key=lambda x: x.first_date)

    # Ensure past_donations are sorted lists
    for d in donors:
        if isinstance(d.past_donations, np.ndarray):
            d.past_donations = d.past_donations.tolist()
        if d.past_donations:
            d.past_donations.sort()

    num_donors = len(donors)
    all_donor_indices = np.arange(num_donors, dtype=np.int32)

    # Two preferred sites per donor (NaN = site not available)
    d_lats_1 = np.array([d.prefered_donation_site_1_lat for d in donors], dtype=np.float64)
    d_lons_1 = np.array([d.prefered_donation_site_1_long for d in donors], dtype=np.float64)
    d_lats_2 = np.array([d.prefered_donation_site_2_lat for d in donors], dtype=np.float64)
    d_lons_2 = np.array([d.prefered_donation_site_2_long for d in donors], dtype=np.float64)

    if not USE_BOTH_SITES:
        print("  USE_BOTH_SITES=False: ignoring preferred site 2 for all donors.")
        d_lats_2[:] = np.nan
        d_lons_2[:] = np.nan

    # Birth dates and per-donor max age
    d_birth_ords = np.array([d.birth_date.toordinal() for d in donors], dtype=np.int32)
    d_max_ages = np.array([d.max_donation_age for d in donors], dtype=np.int32)

    # Donation probability per donor (from donor_type)
    d_prob = np.array([d.donor_type.probability for d in donors], dtype=np.float64)

    # High-frequency flag per donor
    is_hf = np.array([d.is_high_frequency for d in donors], dtype=bool)
    used_invites = np.array([int(getattr(d, "yearly_invites_sent", 0)) for d in donors], dtype=np.int16)

    # Suspension end dates
    d_susp_ends = np.zeros(num_donors, dtype=np.int32)
    for i, d in enumerate(donors):
        susp_date, susp_days = d.last_suspension
        if susp_days > 0:
            d_susp_ends[i] = (susp_date + pd.Timedelta(days=susp_days)).toordinal()

    # Last donation date (for static gap pre-filter)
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
    flat_distances = []  # min haversine distance per pair (for objective)

    pair_count = 0
    idx_by_session = [[] for _ in range(len(sessions))]
    idx_by_donor = [[] for _ in range(len(donors))]
    idx_by_demand = defaultdict(list)

    for s_idx, s in enumerate(tqdm(sessions, unit="session")):
        s_lat, s_lon = s.coords

        # Eligibility and gap checks use first_date (earliest possible donation)
        s_first_date_ord = s.first_date.toordinal()

        candidate_indices = all_donor_indices

        # Filter: Age at session start (first_date)
        ages = (s_first_date_ord - d_birth_ords[candidate_indices]) // 365
        mask = (ages >= MIN_AGE) & (ages <= d_max_ages[candidate_indices])
        survivors = candidate_indices[mask]
        if len(survivors) == 0:
            continue

        # Filter: Suspension must have ended before session start (first_date)
        mask = s_first_date_ord >= d_susp_ends[survivors]
        survivors = survivors[mask]
        if len(survivors) == 0:
            continue

        # Filter: Gap from last donation to session.first_date >= MIN_GAP_DAYS
        # (donor could donate as early as first_date, so gap must be sufficient by then)
        mask = (s_first_date_ord - d_last_donation[survivors]) >= MIN_GAP_DAYS
        survivors = survivors[mask]
        if len(survivors) == 0:
            continue

        # Filter: Distance - min distance from EITHER preferred site
        dist1 = haversine_vectorized(d_lats_1[survivors], d_lons_1[survivors], s_lat, s_lon)
        dist2 = haversine_vectorized(d_lats_2[survivors], d_lons_2[survivors], s_lat, s_lon)
        # NaN coords produce NaN distances -> treat as infinity
        dist1 = np.where(np.isnan(dist1), np.inf, dist1)
        dist2 = np.where(np.isnan(dist2), np.inf, dist2)
        min_dist = np.minimum(dist1, dist2)
        mask = min_dist <= MAX_TRAVEL_KM
        final_candidates = survivors[mask]

        if len(final_candidates) == 0:
            continue

        month_key = s.first_date.strftime("%Y-%m")

        # Create variable data for each eligible donor-session pair
        final_dist1 = haversine_vectorized(d_lats_1[final_candidates], d_lons_1[final_candidates], s_lat, s_lon)
        final_dist2 = haversine_vectorized(d_lats_2[final_candidates], d_lons_2[final_candidates], s_lat, s_lon)
        final_dist1 = np.where(np.isnan(final_dist1), np.inf, final_dist1)
        final_dist2 = np.where(np.isnan(final_dist2), np.inf, final_dist2)
        final_min_dist = np.minimum(final_dist1, final_dist2)

        for local_idx, d_idx in enumerate(final_candidates):
            flat_d_inds.append(d_idx)
            flat_s_inds.append(s_idx)
            flat_distances.append(float(final_min_dist[local_idx]))

            idx_by_session[s_idx].append(pair_count)
            idx_by_donor[d_idx].append(pair_count)

            donor = donors[d_idx]
            idx_by_demand[(month_key, donor.abo, donor.rh)].append(pair_count)

            pair_count += 1

    print(f"Generated {pair_count} variables in {time.perf_counter() - t_pair:.2f}s")
    if pair_count == 0:
        print("No feasible donor-session pairs found.")
        return [], {}

    # ---------------------------------------------------------
    # 2.5 EARLY EXIT (DEMAND FEASIBILITY CHECK)
    # ---------------------------------------------------------
    print("Running early feasibility checks on demand...")
    demand_precheck_failed = False
    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            p_inds = idx_by_demand.get((mk, abo, rh), [])

            if not p_inds:
                if soft_demand:
                    print(f"WARNING: 0 candidate pairs for demand ({mk}, {abo}{rh}). Required: {req}.")
                    demand_precheck_failed = True
                    continue
                print(f"EARLY EXIT: 0 candidate pairs for demand ({mk}, {abo}{rh}). Required: {req}.")
                return [], {}

            unique_donor_inds = set(flat_d_inds[i] for i in p_inds)
            max_possible_supply = sum(d_prob[d_idx] for d_idx in unique_donor_inds)

            if max_possible_supply < req:
                if soft_demand:
                    print(f"WARNING: Impossible to fully meet demand for ({mk}, {abo}{rh}).\n"
                          f"  -> Required: {req:.2f}\n"
                          f"  -> Max Possible Supply: {max_possible_supply:.2f} "
                          f"(from {len(unique_donor_inds)} unique eligible donors).")
                    demand_precheck_failed = True
                    continue
                print(f"EARLY EXIT: Impossible to meet demand for ({mk}, {abo}{rh}).\n"
                      f"  -> Required: {req:.2f}\n"
                      f"  -> Max Possible Supply: {max_possible_supply:.2f} "
                      f"(from {len(unique_donor_inds)} unique eligible donors).")
                return [], {}

    if demand_precheck_failed and soft_demand:
        print("Demand pre-check found shortages; continuing because soft demand is enabled.")
    else:
        print("Pre-check passed: Demand constraints are theoretically satisfiable.")

    # ---------------------------------------------------------
    # 2.55 EARLY EXIT (CROSS-MONTH SUPPLY BUDGET CHECK)
    # ---------------------------------------------------------
    # The per-month check (2.5) treats each (month, abo, rh) independently.
    # But donors are SHARED across months. With gap constraints (60 days),
    # a donor can only serve a limited number of months. This check accounts
    # for that by computing each donor's max contributions and comparing
    # the combined supply against combined demand per (abo, rh).
    print("Running cross-month supply budget check...")
    t_cross = time.perf_counter()

    # Group demand by (abo, rh) across months
    demand_by_blood = defaultdict(dict)  # (abo, rh) -> {month: demand}
    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            demand_by_blood[(abo, rh)][mk] = req

    # Planning window boundaries (sessions are already sorted by first_date)
    window_first_ord = sessions[0].first_date.toordinal() if sessions else 0
    window_last_ord = sessions[-1].last_date.toordinal() if sessions else 0

    cross_check_failed = False
    for (abo, rh), month_demands in demand_by_blood.items():
        total_demand = sum(month_demands.values())

        # Find all unique donors eligible for ANY month of this (abo, rh)
        eligible_donors = set()
        for mk in month_demands:
            p_inds = idx_by_demand.get((mk, abo, rh), [])
            for i in p_inds:
                eligible_donors.add(flat_d_inds[i])

        # For each eligible donor, compute max possible contributions
        total_supply = 0.0
        for d_idx in eligible_donors:
            donor = donors[d_idx]
            prob = d_prob[d_idx]
            limit = MAX_DONATIONS_MALE_365 if donor.sex == "M" else MAX_DONATIONS_FEMALE_365

            # Count historical donations in the annual window ending at the
            # last session date (worst case for annual limit)
            hist_in_window = 0
            if donor.past_donations:
                ws_ts = pd.Timestamp.fromordinal(window_last_ord - ANNUAL_WINDOW_DAYS + 1)
                end_ts = pd.Timestamp.fromordinal(window_last_ord)
                hist_in_window = sum(1 for t in donor.past_donations if ws_ts <= t <= end_ts)

            budget_from_annual = max(0, limit - hist_in_window)

            # Count max sessions from gap constraint:
            # earliest donation is max(window_first, last_donation + MIN_GAP_DAYS)
            last_don = d_last_donation[d_idx]
            if last_don > -9999:
                earliest_ord = max(window_first_ord, last_don + MIN_GAP_DAYS)
            else:
                earliest_ord = window_first_ord

            # How many 60-day slots fit between earliest and window end?
            available_span = window_last_ord - earliest_ord
            if available_span < 0:
                budget_from_gap = 0
            else:
                budget_from_gap = 1 + available_span // MIN_GAP_DAYS

            max_contributions = min(budget_from_annual, budget_from_gap)
            total_supply += prob * max_contributions

        if total_supply < total_demand - 1e-6:
            prefix = "WARNING" if soft_demand else "EARLY EXIT"
            print(f"{prefix}: Cross-month supply budget exceeded for ({abo}{rh}).")
            print(f"  -> Combined demand across {len(month_demands)} months: {total_demand:.2f}")
            print(f"  -> Max supply (gap+annual adjusted): {total_supply:.2f} "
                  f"(from {len(eligible_donors)} donors)")
            print(f"  -> Shortfall: {total_demand - total_supply:.2f}")
            cross_check_failed = True

    print(f"Cross-month supply budget check took {time.perf_counter() - t_cross:.4f}s")
    if cross_check_failed:
        if soft_demand:
            print("Cross-month supply budget check found shortages; continuing because soft demand is enabled.")
        else:
            return [], {}
    else:
        print("Cross-month supply budget check passed.")

    # ---------------------------------------------------------
    # 2.6 EARLY EXIT (CAPACITY FEASIBILITY CHECK)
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
                continue  # If 0, it was already caught by the demand supply check in 2.5

            # Get the probabilities of all unique eligible donors for this demand
            unique_donor_inds = set(flat_d_inds[i] for i in p_inds)
            probs = sorted([d_prob[d_idx] for d_idx in unique_donor_inds], reverse=True)

            # Greedily calculate the absolute minimum slots needed
            accumulated_prob = 0.0
            slots_for_this_demand = 0
            for p in probs:
                accumulated_prob += p
                slots_for_this_demand += 1
                if accumulated_prob >= req - 1e-9:  # Account for floating point math
                    break

            total_slots_needed += slots_for_this_demand

    # TODO: Replace this temporary 0.05 multiplier hack with a proper capacity calculation
    # based on donor-specific weights (e.g., DonorType probability or a separate capacity weight).
    if total_capacity < 0.05*total_slots_needed:
        prefix = "WARNING" if soft_demand else "EARLY EXIT"
        print(f"{prefix}: Not enough total session capacity to fill demand.")
        print(f"  -> Total Demand (Probabilities) Needed: {total_demand_prob:.2f}")
        print(f"  -> Minimum Donation Slots Needed: {total_slots_needed}")
        print(f"  -> Total Available Capacity in Sessions: {total_capacity}")
        if not soft_demand:
            return [], {}
    else:
        print(
            f"Capacity pre-check passed: {total_capacity} total slots available vs {total_slots_needed} minimum slots needed.")

    # ---------------------------------------------------------
    # 3. BUILD MODEL
    # ---------------------------------------------------------
    model = Model("blood_scheduler_explicit")
    model.Params.Threads = 4
    model.Params.MIPFocus = 2        # focus on finding good feasible solutions
    # model.Params.TimeLimit = 30 * 60
    # model.Params.SoftMemLimit = RAM_LIMIT_GB
    # model.Params.MIPGap = 0.05        # accept 5% gap (greedy is the fallback)
    # model.Params.Presolve = 0
    # #model.Params.PrePasses = 3
    #
    # model.Params.Heuristics = 0.15
    # model.Params.SubMIPNodes = 2000
    # model.Params.NoRelHeurWork = 60
    # model.Params.ImproveStartTime = 300

    model_decision_variables_add_start_time = time.perf_counter()



    # Decision variables
    x = model.addVars(pair_count, vtype=GRB.BINARY, name="x")

    # --- OBJECTIVE: minimize distance + penalize repeat invites to non-HF donors
    #                + penalize inviting donors with adverse reaction history ---
    pair_dist = np.array(flat_distances, dtype=np.float64)

    # Term 1: total distance across all assignments
    dist_obj = quicksum(pair_dist[i] * x[i] for i in range(pair_count))

    # Term 2: for each non-HF donor with 2+ possible sessions, add a binary
    # indicator y_i that is 1 when the donor gets >= 2 invites.
    # Constraint: sum(x_ij for j) - 1 <= (max_pairs - 1) * y_i
    # This penalizes spreading beyond 1 invite per non-HF donor.
    non_hf_donors_with_multiple = []
    for d_idx in range(num_donors):
        if is_hf[d_idx]:
            continue
        pairs = idx_by_donor[d_idx]
        if len(pairs) >= 2:
            non_hf_donors_with_multiple.append(d_idx)

    y = {}
    if non_hf_donors_with_multiple:
        print(f"Adding {len(non_hf_donors_with_multiple)} invite-burden indicator variables...")
        for d_idx in non_hf_donors_with_multiple:
            pairs = idx_by_donor[d_idx]
            y_var = model.addVar(vtype=GRB.BINARY, name=f"y_{d_idx}")
            y[d_idx] = y_var
            # y_i >= (sum(x_ij) - 1) / (|pairs| - 1)
            # equivalently: sum(x_ij) - 1 <= (|pairs| - 1) * y_i
            model.addConstr(
                quicksum(x[p] for p in pairs) - 1 <= (len(pairs) - 1) * y_var,
                f"burden_{d_idx}"
            )

    burden_obj = quicksum(y_var for y_var in y.values()) if y else 0

    # Term 3: penalize selection of donors with adverse reaction history.
    # Adverse donors remain feasible so demand can still be met if no
    # non-adverse alternatives exist.
    is_adverse_pair = np.array(
        [donors[flat_d_inds[i]].had_severe_adverse_reaction for i in range(pair_count)],
        dtype=bool,
    )
    adverse_pair_indices = np.flatnonzero(is_adverse_pair).tolist()
    adverse_obj = quicksum(x[i] for i in adverse_pair_indices) if adverse_pair_indices else 0
    print(f"  Adverse-reaction pairs: {len(adverse_pair_indices):,} / {pair_count:,}")

    # B. Demand constraints
    # SOFT demand uses slack + penalty at full demand.
    # HARD demand enforces full demand directly.
    W_DEMAND_PENALTY = 1000.0  # large penalty per unit of unmet demand

    slack_vars = {}
    demand_penalty_obj = 0

    for (mk, abo, rh), req in tqdm(monthly_demand.items(), desc="Demand constraints", total=len(monthly_demand), unit="key"):
        if req > 0:
            p_inds = idx_by_demand.get((mk, abo, rh), [])
            if not p_inds:
                print(f"  WARNING: No candidate pairs for demand ({mk}, {abo}, {rh}) = {req}")
                if soft_demand:
                    s_var = model.addVar(lb=0.0, name=f"slack_{mk}_{abo}{rh}")
                    slack_vars[(mk, abo, rh)] = s_var
                    model.addConstr(s_var >= req, f"dem_{mk}_{abo}{rh}")
                continue
            if soft_demand:
                s_var = model.addVar(lb=0.0, name=f"slack_{mk}_{abo}{rh}")
                slack_vars[(mk, abo, rh)] = s_var
                model.addConstr(
                    quicksum(d_prob[flat_d_inds[i]] * x[i] for i in p_inds) + s_var >= req,
                    f"dem_{mk}_{abo}{rh}"
                )
            else:
                model.addConstr(
                    quicksum(d_prob[flat_d_inds[i]] * x[i] for i in p_inds) >= req,
                    f"dem_{mk}_{abo}{rh}"
                )

    if slack_vars:
        demand_penalty_obj = W_DEMAND_PENALTY * quicksum(s_var for s_var in slack_vars.values())
        print(f"  Soft demand: {len(slack_vars)} slack variables (penalty weight={W_DEMAND_PENALTY})")

    model.setObjective(
        W_DIST * dist_obj + W_INVITES * burden_obj
        + W_ADVERSE * adverse_obj + demand_penalty_obj,
        GRB.MINIMIZE
    )

    print(f"took {time.perf_counter() - model_decision_variables_add_start_time:.2f}s to add vars + objective")

    # A. Capacity constraints: each session cannot exceed its capacity
    for s_idx, pair_indices in tqdm(enumerate(idx_by_session), desc="Capacity constraints", total=len(idx_by_session), unit="session"):
        if pair_indices:
            model.addConstr(
                quicksum(d_prob[flat_d_inds[i]] * x[i] for i in pair_indices) <= sessions[s_idx].capacity,
                f"cap_{s_idx}"
            )

    invite_cap_constraints_added = 0
    if max_invites_per_year is not None:
        max_invites_per_year = int(max_invites_per_year)
        if max_invites_per_year < 0:
            raise ValueError(f"max_invites_per_year must be >= 0, got {max_invites_per_year}")

        print(f"Adding yearly invite-cap constraints (max {max_invites_per_year} invites per donor)...")
        for d_idx, pair_indices in tqdm(enumerate(idx_by_donor), desc="Invite-cap constraints", total=len(idx_by_donor), unit="donor"):
            if not pair_indices:
                continue

            remaining_invites = max(0, max_invites_per_year - int(used_invites[d_idx]))
            if len(pair_indices) <= remaining_invites:
                continue

            model.addConstr(
                quicksum(x[p] for p in pair_indices) <= remaining_invites,
                f"invite_cap_{d_idx}"
            )
            invite_cap_constraints_added += 1

        print(f"Added {invite_cap_constraints_added:,} invite-cap constraints.")

    # ---------------------------------------------------------
    # 4. EXPLICIT GAP AND ANNUAL LIMIT CONSTRAINTS
    # ---------------------------------------------------------
    arr_flat_d_inds = np.array(flat_d_inds, dtype=np.int32)
    arr_flat_s_inds = np.array(flat_s_inds, dtype=np.int32)
    all_vars_list = [x[i] for i in range(pair_count)]

    session_first_dates_ord = np.array([s.first_date.toordinal() for s in sessions], dtype=np.int32)
    session_last_dates_ord = np.array([s.last_date.toordinal() for s in sessions], dtype=np.int32)

    # Past donation history as ordinals
    donor_history_ords = []
    for d in donors:
        if d.past_donations:
            donor_history_ords.append(sorted([ts.toordinal() for ts in d.past_donations]))
        else:
            donor_history_ords.append([])

    limit_by_donor = np.array(
        [MAX_DONATIONS_MALE_365 if d.sex == "M" else MAX_DONATIONS_FEMALE_365 for d in donors],
        dtype=np.int16
    )

    print("Adding explicit gap and annual limit constraints...")
    t_explicit = time.perf_counter()

    gap_constraints_added = 0
    annual_constraints_added = 0

    for d_idx in tqdm(range(num_donors), desc="Explicit constraints", unit="donor"):
        pairs = idx_by_donor[d_idx]
        if not pairs:
            continue

        pair_arr = np.array(pairs, dtype=np.int32)
        s_inds = arr_flat_s_inds[pair_arr]
        first_dates = session_first_dates_ord[s_inds]
        last_dates = session_last_dates_ord[s_inds]

        # Sort by first_date
        order = np.argsort(first_dates)
        pair_arr = pair_arr[order]
        first_dates = first_dates[order]
        last_dates = last_dates[order]

        n = len(pair_arr)

        # A) GAP constraints: for all pairs (i, j) where j.first - i.last < MIN_GAP_DAYS
        #    Sessions are sorted by first_date, so once gap >= MIN_GAP_DAYS we can break
        for i in range(n):
            for j in range(i + 1, n):
                if first_dates[j] - last_dates[i] >= MIN_GAP_DAYS:
                    break  # all further j have even larger first_date
                model.addConstr(
                    x[int(pair_arr[i])] + x[int(pair_arr[j])] <= 1,
                )
                gap_constraints_added += 1

        # B) ANNUAL LIMIT constraints
        limit = int(limit_by_donor[d_idx])
        history = donor_history_ords[d_idx]

        # Skip if total possible assignments + history can never exceed limit
        if n + len(history) <= limit:
            continue

        # For each session's last_date as window endpoint, check if constraint is needed
        seen_window_sets = set()  # avoid adding duplicate constraints
        for i in range(n):
            t = int(last_dates[i])
            window_start = t - ANNUAL_WINDOW_DAYS + 1

            # Find all pairs in window [window_start, t] by last_date
            mask_window = (last_dates >= window_start) & (last_dates <= t)
            window_pair_indices = pair_arr[mask_window]

            if len(window_pair_indices) <= 0:
                continue

            # Count history in this window
            hist_in_window = (
                bisect_right(history, t) -
                bisect_right(history, window_start - 1)
            )
            allowed_new = max(0, limit - hist_in_window)

            # Only add if constraint is non-trivial
            if len(window_pair_indices) > allowed_new:
                # Deduplicate: same set of pairs with same RHS = redundant
                key = (frozenset(window_pair_indices.tolist()), allowed_new)
                if key not in seen_window_sets:
                    seen_window_sets.add(key)
                    model.addConstr(
                        quicksum(x[int(p)] for p in window_pair_indices) <= allowed_new,
                    )
                    annual_constraints_added += 1

    print(f"Added {gap_constraints_added:,} gap constraints and "
          f"{annual_constraints_added:,} annual limit constraints "
          f"in {time.perf_counter() - t_explicit:.2f}s")

    # ---------------------------------------------------------
    # 5. SOLVE
    # ---------------------------------------------------------
    print(f"Setup took {time.perf_counter() - setup_start_time:.2f}s")
    print("Starting optimization with Explicit Constraints...")
    t_solve = time.perf_counter()

    model.optimize()

    print(f"Solved in {time.perf_counter() - t_solve:.2f}s")

    if model.SolCount == 0:
        print("No solutions found.")
        print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
        return [], {}

    # ---------------------------------------------------------
    # 6. EXTRACT & EVALUATE SOLUTION
    # ---------------------------------------------------------
    sol_vals = model.getAttr(GRB.Attr.X, all_vars_list)
    sol_arr = np.asarray(sol_vals, dtype=np.float32)
    active_indices = np.flatnonzero(sol_arr > 0.5)

    if active_indices.size == 0:
        print("Solver returned empty solution.")
        print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
        return [], {}

    d_idx_arr = arr_flat_d_inds[active_indices]
    s_idx_arr = arr_flat_s_inds[active_indices]

    # Report soft-demand slack if applicable
    if slack_vars:
        total_slack = sum(sv.X for sv in slack_vars.values())
        print(f"\n  Soft demand: total slack = {total_slack:.4f}")
        if total_slack > 1e-6:
            for (mk, abo, rh), sv in sorted(slack_vars.items()):
                if sv.X > 1e-6:
                    orig_req = monthly_demand.get((mk, abo, rh), 0)
                    print(f"    ({mk}, {abo}{rh}): unmet = {sv.X:.4f} / {orig_req}")
        else:
            print("    All demand fully met!")

    # Validate
    chosen_pairs = list(zip(active_indices.tolist(), d_idx_arr.tolist(), s_idx_arr.tolist()))
    is_valid, reason = validate_solution(chosen_pairs, sessions, donors, monthly_demand if not slack_vars else None)
    if not is_valid:
        print(f"  WARNING: Solution validation failed: {reason}")

    # Score
    s_lats = np.array([s.coords[0] for s in sessions], dtype=np.float64)
    s_lons = np.array([s.coords[1] for s in sessions], dtype=np.float64)

    dist_1 = haversine_pairs(d_lats_1[d_idx_arr], d_lons_1[d_idx_arr], s_lats[s_idx_arr], s_lons[s_idx_arr])
    dist_2 = haversine_pairs(d_lats_2[d_idx_arr], d_lons_2[d_idx_arr], s_lats[s_idx_arr], s_lons[s_idx_arr])
    dist_1 = np.where(np.isnan(dist_1), np.inf, dist_1)
    dist_2 = np.where(np.isnan(dist_2), np.inf, dist_2)
    distances = np.minimum(dist_1, dist_2)
    avg_distance = float(distances.mean()) if distances.size else 0.0

    non_hf_assigned = d_idx_arr[~is_hf[d_idx_arr]]
    if non_hf_assigned.size:
        counts = np.bincount(non_hf_assigned, minlength=num_donors)
        invited_non_hf = np.flatnonzero(counts > 0)
        avg_invites_non_hf = float(counts[invited_non_hf].mean()) if invited_non_hf.size else 0.0
    else:
        avg_invites_non_hf = 0.0

    score = W_DIST * avg_distance + W_INVITES * avg_invites_non_hf

    print(f"\n  BILP SCORE: assignments={active_indices.size}, "
          f"avg_dist={avg_distance:.3f}km, "
          f"avg_inv_nonHF={avg_invites_non_hf:.2f}, "
          f"SCORE={score:.4f}")

    invites = [(donors[d].id, sessions[s].id) for d, s in zip(d_idx_arr, s_idx_arr)]

    # Build actually-fulfilled demand dict (demand minus slack)
    fulfilled_demand = {}
    for (mk, abo, rh), req in monthly_demand.items():
        if req > 0:
            sv = slack_vars.get((mk, abo, rh))
            if sv is not None:
                fulfilled_demand[(mk, abo, rh)] = max(0, req - sv.X)
            else:
                fulfilled_demand[(mk, abo, rh)] = req

    print(f"Total Process Time: {time.perf_counter() - t_start_total:.2f}s")
    return invites, fulfilled_demand


# ---------------------------------------------------------
# TEST DATA & STANDALONE RUNNER
# ---------------------------------------------------------

# 6 donors, 4 sessions - small enough to verify by hand
TEST_SESSIONS = [
    # FEB sessions (month "2020-02")
    Session(
        id="S1_FEB_A", capacity=2,
        first_date=pd.Timestamp("2020-02-10"), last_date=pd.Timestamp("2020-02-14"),
        dates=(pd.Timestamp("2020-02-10"), pd.Timestamp("2020-02-12"), pd.Timestamp("2020-02-14")),
        distrito="Porto", coords=(41.14961, -8.61099),
    ),
    Session(
        id="S2_FEB_B", capacity=2,
        first_date=pd.Timestamp("2020-02-20"), last_date=pd.Timestamp("2020-02-24"),
        dates=(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-02-24")),
        distrito="Porto", coords=(41.20000, -8.65000),
    ),
    # MAY sessions (month "2020-05")
    Session(
        id="S3_MAY_A", capacity=2,
        first_date=pd.Timestamp("2020-05-01"), last_date=pd.Timestamp("2020-05-05"),
        dates=(pd.Timestamp("2020-05-01"), pd.Timestamp("2020-05-03"), pd.Timestamp("2020-05-05")),
        distrito="Porto", coords=(41.14961, -8.61099),
    ),
    Session(
        id="S4_MAY_B", capacity=2,
        first_date=pd.Timestamp("2020-05-18"), last_date=pd.Timestamp("2020-05-20"),
        dates=(pd.Timestamp("2020-05-18"), pd.Timestamp("2020-05-20")),
        distrito="Porto", coords=(41.17000, -8.60000),
    ),
]

TEST_DONORS = [
    # Donor 1: O-, near session coords via site 1. Last donated 2019-09-01.
    Donor(id=1, abo="O", rh="-", birth_date=pd.Timestamp("1985-01-01"),
          max_donation_age=65, sex="M", is_high_frequency=False,
          had_severe_adverse_reaction=False,
          prefered_donation_site_1_lat=41.14961, prefered_donation_site_1_long=-8.61099,
          prefered_donation_site_2_lat=float('nan'), prefered_donation_site_2_long=float('nan'),
          last_suspension=(pd.Timestamp("2019-01-01"), 0),
          past_donations=[pd.Timestamp("2019-01-14")],
          donor_type=DonorType.REGULAR),

    # Donor 2: O-, two sites, near both session locations. Last donated 2019-10-10.
    Donor(id=2, abo="O", rh="-", birth_date=pd.Timestamp("1980-02-02"),
          max_donation_age=65, sex="M", is_high_frequency=True,
          had_severe_adverse_reaction=False,
          prefered_donation_site_1_lat=41.20000, prefered_donation_site_1_long=-8.65000,
          prefered_donation_site_2_lat=41.14961, prefered_donation_site_2_long=-8.61099,
          last_suspension=(pd.Timestamp("2019-01-01"), 0),
          past_donations=[pd.Timestamp("2020-02-11")],
          donor_type=DonorType.HIGH_FREQUENCY),

    # Donor 3: A+, female (lower annual limit=3). Two sites.
    Donor(id=3, abo="A", rh="+", birth_date=pd.Timestamp("1990-06-15"),
          max_donation_age=65, sex="F", is_high_frequency=True,
          had_severe_adverse_reaction=False,
          prefered_donation_site_1_lat=41.14961, prefered_donation_site_1_long=-8.61099,
          prefered_donation_site_2_lat=41.20000, prefered_donation_site_2_long=-8.65000,
          last_suspension=(pd.Timestamp("2019-01-01"), 0),
          past_donations=[pd.Timestamp("2019-06-15"), pd.Timestamp("2019-12-15")],
          donor_type=DonorType.REGULAR),

    # Donor 4: A+, near second session cluster. Last donated 2020-01-10.
    Donor(id=4, abo="A", rh="+", birth_date=pd.Timestamp("1988-04-04"),
          max_donation_age=65, sex="M", is_high_frequency=False,
          had_severe_adverse_reaction=False,
          prefered_donation_site_1_lat=41.17000, prefered_donation_site_1_long=-8.60000,
          prefered_donation_site_2_lat=float('nan'), prefered_donation_site_2_long=float('nan'),
          last_suspension=(pd.Timestamp("2019-01-01"), 0),
          past_donations=[pd.Timestamp("2020-01-10")],
          donor_type=DonorType.LAPSED),

    # Donor 5: B-, near both session coords.
    Donor(id=5, abo="O", rh="-", birth_date=pd.Timestamp("1978-03-20"),
          max_donation_age=65, sex="M", is_high_frequency=False,
          had_severe_adverse_reaction=False,
          prefered_donation_site_1_lat=41.20000, prefered_donation_site_1_long=-8.65000,
          prefered_donation_site_2_lat=41.14961, prefered_donation_site_2_long=-8.61099,
          last_suspension=(pd.Timestamp("2019-01-01"), 0),
          past_donations=[pd.Timestamp("2019-08-01")],
          donor_type=DonorType.REGULAR),

    # Donor 6: O+, near both session coords. Adverse reaction history.
    Donor(id=6, abo="O", rh="+", birth_date=pd.Timestamp("1995-12-12"),
          max_donation_age=65, sex="M", is_high_frequency=False,
          had_severe_adverse_reaction=True,
          prefered_donation_site_1_lat=41.17000, prefered_donation_site_1_long=-8.60000,
          prefered_donation_site_2_lat=41.14961, prefered_donation_site_2_long=-8.61099,
          last_suspension=(pd.Timestamp("2019-01-01"), 0),
          past_donations=[pd.Timestamp("2019-07-01")],
          donor_type=DonorType.NEW),
]

# Demand scaled for probability = 0.05:
# demand of 0.10 needs >= 2 donors (2 * 0.05 = 0.10)
# demand of 0.05 needs >= 1 donor  (1 * 0.05 = 0.05)
TEST_DEMAND = {
    ("2020-02", "O", "-"): 0.10,   # need 2 O- donors assigned in Feb
    ("2020-02", "A", "+"): 0.05,   # need 1 A+ donor in Feb
    ("2020-05", "A", "+"): 0.05,   # need 1 A+ donor in May
    ("2020-05", "O", "+"): 0.05,   # need 1 O+ donor in May
}


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING GUROBY.PY STANDALONE TEST")
    print("=" * 60)

    try:
        results = solve_with_BILP(TEST_DONORS, TEST_SESSIONS, TEST_DEMAND)
        print("\nSelected Invites:", results)

        if results:
            invited_donor_ids = {d_id for d_id, s_id in results}
            session_map = {s.id: s for s in TEST_SESSIONS}

            print("\n--- BEFORE UPDATE (Invited Donors) ---")
            for d in TEST_DONORS:
                if d.id in invited_donor_ids:
                    print(f"  Donor {d.id}: History={d.past_donations}")

            update_donor_states(TEST_DONORS, TEST_SESSIONS, results)

            print("\n--- AFTER UPDATE (Invited Donors) ---")
            for d in TEST_DONORS:
                if d.id in invited_donor_ids:
                    print(f"  Donor {d.id}: History={d.past_donations}")

            # Show which sessions each donor got and available dates
            print("\n--- ASSIGNMENT DETAILS ---")
            for d_id, s_id in results:
                s = session_map[s_id]
                dates_str = ", ".join(str(dt.date()) for dt in s.dates)
                print(f"  Donor {d_id} -> Session {s_id} "
                      f"(window: {s.first_date.date()} to {s.last_date.date()}, "
                      f"available dates: [{dates_str}])")
        else:
            print("No invites generated.")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
