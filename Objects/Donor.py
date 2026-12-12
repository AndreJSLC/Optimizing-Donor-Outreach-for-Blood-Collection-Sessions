"""Donor data model and DataFrame loader for blood collection scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

ALLOWED_ABO = {"A", "B", "AB", "O"}
DROP_ABO = {"A1", "A2", "A1B", "A2B"}
ALLOWED_RH = {"+", "-"}


class DonorType(Enum):
    """Donor recency/engagement category with a default invitation response rate."""

    REGULAR = ("regular", 0.05)
    HIGH_FREQUENCY = ("high_frequency", 0.05)
    LAPSED = ("lapsed", 0.05)
    NEW = ("new", 0.05)
    ADVERSE = ("adverse", 0.05)
    PLACEHOLDER = ("placeholder", 0.05)

    @property
    def probability(self) -> float:
        return float(self.value[1])


@dataclass(slots=True)
class Donor:
    """Representation of an individual blood donor for outreach planning.

    Attributes:
        id: Unique donor identifier.
        abo: Standard ABO group ("A", "B", "AB", or "O").
        rh: Rh factor ("+" or "-").
        birth_date: Donor date of birth.
        max_donation_age: Upper eligible donation age (typically 65).
        sex: Biological sex ("M" or "F"), determining the 365-day limit (4 or 3).
        is_high_frequency: Whether the donor belongs to the high-frequency segment.
        had_severe_adverse_reaction: Flag for a more severe adverse reaction at the
            most recent visit (retained as feasible, penalized in the objective).
        prefered_donation_site_1_lat/long: Coordinates of primary preferred site.
        prefered_donation_site_2_lat/long: Coordinates of secondary site (e.g., home).
        last_suspension: Legacy tuple ``(date, duration_days)`` for medical deferral.
        past_donations: Chronologically sorted dates of all prior blood draws
            (whole blood and apheresis), used for the 60-day inter-donation interval.
        wb_donations: Optional chronologically sorted dates of prior whole-blood
            draws, used for the rolling 365-day annual limit. When ``None``,
            solvers fall back to ``past_donations``.
        deferral_end: Optional explicit end date of any active deferral. When
            ``None``, derived from ``last_suspension``.
        donor_type: Categorical donor status with a default response probability.
        yearly_invites_sent: Cumulative invitations already issued in the current year.
        invite_cap: Optional donor-specific annual invitation cap (overrides the
            solver's scalar default when set).
        window_cap: Optional per-window invitation cap.
        excluded_for_horizon: If ``True``, donor is excluded from the current window.
        policy_excluded: If ``True``, donor is excluded by the active contact policy.
        last_invite_end_ord: Ordinal end date of the donor's most recent prior
            invitation (for cross-window invitation spacing).
        invite_spacing_days: Minimum days required after ``last_invite_end_ord``.
        concelho: Optional municipality label for geographic analysis.
        show_up_prob: Optional donor-specific planned attendance probability ``p_i``.
            When set, overrides ``donor_type.probability``.
    """

    id: int
    abo: str
    rh: str
    birth_date: pd.Timestamp
    max_donation_age: int
    sex: str
    is_high_frequency: bool
    had_severe_adverse_reaction: bool
    prefered_donation_site_1_lat: float
    prefered_donation_site_1_long: float
    prefered_donation_site_2_lat: float
    prefered_donation_site_2_long: float
    last_suspension: tuple[pd.Timestamp, int]
    past_donations: List[pd.Timestamp] = field(default_factory=list)
    donor_type: DonorType = DonorType.PLACEHOLDER
    yearly_invites_sent: int = 0
    concelho: str = ""
    show_up_prob: Optional[float] = None
    wb_donations: Optional[List[pd.Timestamp]] = None
    deferral_end: Optional[pd.Timestamp] = None
    invite_cap: Optional[int] = None
    window_cap: Optional[int] = None
    excluded_for_horizon: bool = False
    policy_excluded: bool = False
    last_invite_end_ord: Optional[int] = None
    invite_spacing_days: int = 0

    @property
    def attendance_probability(self) -> float:
        """Planned attendance probability p_i used in capacity and demand constraints."""
        if self.show_up_prob is not None:
            return float(self.show_up_prob)
        return float(self.donor_type.probability)

    @property
    def effective_wb_donations(self) -> List[pd.Timestamp]:
        """Whole-blood draw dates counted toward the rolling 365-day limit."""
        return self.past_donations if self.wb_donations is None else self.wb_donations


def donors_from_df(
    df: pd.DataFrame,
    *,
    planning_start: pd.Timestamp,
    dn_col: str = "dador_nr",
    abo_col: str = "dador_tipo_sangue_abo",
    rh_col: str = "dador_tipo_sangue_rh",
    birth_col: str = "dador_data_nascimento",
    sex_col: str = "dador_sexo",
    hist_col: str = "donor_donations_history",
    high_freq_col: str = "is_high_frequency",
    severe_react_col: str = "had_severe_adverse_reaction_last",
    pref_site_1_lat_col: str = "pref_lat",
    pref_site_1_lon_col: str = "pref_long",
    pref_site_2_lat_col: str = "pref_home_lat",
    pref_site_2_lon_col: str = "pref_home_long",
    max_age_col: str = "max_donation_age",
    susp_date_col: str = "last_donation_date",
    susp_days_col: str = "last_donation_suspension_days",
) -> list[Donor]:
    """Build validated ``Donor`` objects from a donor-level DataFrame.

    Enforces strict schema checks (unique positive IDs, standard ABO/Rh groups,
    at least one valid preferred site coordinate pair, non-negative suspension
    days, and donation history strictly preceding ``planning_start``).
    """
    planning_start = pd.to_datetime(planning_start)

    required = [
        dn_col, abo_col, rh_col, birth_col, max_age_col, sex_col,
        hist_col, high_freq_col, severe_react_col,
        pref_site_1_lat_col, pref_site_1_lon_col,
        susp_date_col, susp_days_col,
    ]
    missing_cols = [c for c in required if c not in df.columns]
    assert not missing_cols, f"Missing required columns: {missing_cols}"

    optional_site2 = [c for c in (pref_site_2_lat_col, pref_site_2_lon_col) if c in df.columns]
    d = df[required + optional_site2].copy()
    for col in (pref_site_2_lat_col, pref_site_2_lon_col):
        if col not in d.columns:
            d[col] = np.nan

    # Require non-null values in all fields except coordinates and suspension date
    exempt_cols = [
        pref_site_1_lat_col, pref_site_1_lon_col,
        pref_site_2_lat_col, pref_site_2_lon_col,
        susp_date_col,
    ]
    miss = d.drop(columns=exempt_cols, errors="ignore").isna().sum()
    bad = miss[miss > 0]
    assert bad.empty, (
        "Missing values in required columns:\n"
        + "\n".join(f"  - {col}: {int(n)} missing" for col, n in bad.items())
    )

    site1_missing = d[pref_site_1_lat_col].isna() | d[pref_site_1_lon_col].isna()
    site2_missing = d[pref_site_2_lat_col].isna() | d[pref_site_2_lon_col].isna()
    both_missing = site1_missing & site2_missing
    assert not both_missing.any(), (
        f"{both_missing.sum()} donors have no valid preferred site "
        "(both site 1 and site 2 coordinates are missing)."
    )

    assert not d[dn_col].duplicated().any(), (
        "Expected one row per donor; found duplicate IDs "
        f"(examples: {d.loc[d[dn_col].duplicated(keep=False), dn_col].head(10).tolist()})"
    )

    dn = pd.to_numeric(d[dn_col], errors="coerce")
    assert dn.notna().all() and (dn % 1 == 0).all(), f"Invalid integer IDs in {dn_col}"
    dn = dn.astype("int64")
    assert (dn > 0).all(), f"Non-positive donor IDs found in {dn_col}"
    d[dn_col] = dn

    bd = pd.to_datetime(d[birth_col], errors="coerce")
    assert bd.notna().all(), f"Unparseable dates found in {birth_col}"
    d[birth_col] = bd

    mage = pd.to_numeric(d[max_age_col], errors="coerce")
    assert mage.notna().all() and (mage % 1 == 0).all(), f"Invalid values in {max_age_col}"
    mage = mage.astype("int64")
    assert (mage > 0).all(), f"Non-positive values found in {max_age_col}"
    d[max_age_col] = mage

    # Filter to standard ABO groups while rejecting unexpected labels
    d[abo_col] = d[abo_col].astype(str).str.strip().str.upper()
    bad_mask = ~d[abo_col].isin(ALLOWED_ABO | DROP_ABO)
    assert not bad_mask.any(), (
        f"Invalid ABO values found: {d.loc[bad_mask, abo_col].unique().tolist()}"
    )
    dropped_df = d[~d[abo_col].isin(ALLOWED_ABO)]
    d = d[d[abo_col].isin(ALLOWED_ABO)].copy()
    if len(dropped_df) > 0:
        dropped_counts = dropped_df[abo_col].value_counts().to_dict()
        print(f"Dropped {len(dropped_df)} donors with unsupported ABO subtypes: {dropped_counts}")

    rh = d[rh_col].astype("string").str.strip().str.upper()
    bad_rh = rh.notna() & ~rh.isin(ALLOWED_RH)
    assert not bad_rh.any(), f"Invalid Rh values found (examples: {rh[bad_rh].head(10).tolist()})"
    d[rh_col] = rh

    sex = d[sex_col].astype("string").str.strip().str.upper()
    bad_sex = sex.notna() & ~sex.isin({"M", "F"})
    assert not bad_sex.any(), f"Invalid sex values found (examples: {sex[bad_sex].head(10).tolist()})"
    d[sex_col] = sex

    d[high_freq_col] = d[high_freq_col].astype(bool)
    d[severe_react_col] = d[severe_react_col].astype(bool)

    lat1 = pd.to_numeric(d[pref_site_1_lat_col], errors="coerce")
    lon1 = pd.to_numeric(d[pref_site_1_lon_col], errors="coerce")
    lat2 = pd.to_numeric(d[pref_site_2_lat_col], errors="coerce")
    lon2 = pd.to_numeric(d[pref_site_2_lon_col], errors="coerce")

    has_at_least_one = (lat1.notna() & lon1.notna()) | (lat2.notna() & lon2.notna())
    assert has_at_least_one.all(), (
        "Donors found without any valid site coordinates "
        f"(examples: {d.loc[~has_at_least_one, dn_col].head().tolist()})"
    )
    assert ((lat1.dropna() >= -90) & (lat1.dropna() <= 90)).all()
    assert ((lon1.dropna() >= -180) & (lon1.dropna() <= 180)).all()
    assert ((lat2.dropna() >= -90) & (lat2.dropna() <= 90)).all()
    assert ((lon2.dropna() >= -180) & (lon2.dropna() <= 180)).all()

    d[pref_site_1_lat_col] = lat1.astype(float)
    d[pref_site_1_lon_col] = lon1.astype(float)
    d[pref_site_2_lat_col] = lat2.astype(float)
    d[pref_site_2_lon_col] = lon2.astype(float)

    # Validate deferral durations; clear deferrals that ended before planning_start
    sdays = pd.to_numeric(d[susp_days_col], errors="coerce")
    assert sdays.notna().all() and (sdays % 1 == 0).all()
    sdays = sdays.astype("int64")
    assert (sdays >= 0).all(), f"Negative suspension days found in {susp_days_col}"
    d[susp_days_col] = sdays

    raw_missing_susp_date = d[susp_date_col].isna()
    sdt = pd.to_datetime(d[susp_date_col], errors="coerce")
    assert not (sdt.isna() & ~raw_missing_susp_date).any(), f"Unparseable dates in {susp_date_col}"
    invalid_missing_susp = raw_missing_susp_date & (sdays > 0)
    assert not invalid_missing_susp.any(), (
        f"Missing {susp_date_col} requires {susp_days_col} == 0"
    )
    d[susp_date_col] = sdt
    susp_end = d[susp_date_col] + pd.to_timedelta(d[susp_days_col], unit="D")
    d.loc[susp_end < planning_start, susp_days_col] = 0

    # Parse historical draw dates and ensure strict causality (< planning_start)
    sample = d[hist_col].dropna()
    if len(sample):
        t0 = type(sample.iloc[0])
        assert issubclass(t0, (np.ndarray, list, tuple)), (
            f"{hist_col} expected array/list/tuple per cell, got {t0}"
        )

    def _coerce_hist(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return []
        if isinstance(x, (list, tuple, pd.Series)):
            x = np.asarray(list(x), dtype=object)
        elif not isinstance(x, np.ndarray):
            raise TypeError(f"{hist_col} cell has unexpected type {type(x)}")
        if x.size == 0:
            return []
        dt = pd.to_datetime(x, errors="coerce")
        dt = dt[~pd.isna(dt)]
        out_dates = [t for t in dt.tolist() if t < planning_start]
        out_dates.sort()
        return out_dates

    past_lists = {}
    bad_ids = []
    for donor_id, hv in zip(d[dn_col].to_numpy(), d[hist_col].to_numpy()):
        lst = _coerce_hist(hv)
        if hv is not None and not (isinstance(hv, float) and pd.isna(hv)):
            raw_dt = pd.to_datetime(
                hv if isinstance(hv, np.ndarray) else list(hv), errors="coerce"
            )
            raw_dt = raw_dt[~pd.isna(raw_dt)]
            if (raw_dt >= planning_start).any():
                bad_ids.append(int(donor_id))
        past_lists[int(donor_id)] = lst

    assert not bad_ids, (
        f"{hist_col} contains dates >= planning_start (examples: {bad_ids[:10]})"
    )

    last = d.set_index(dn_col)
    out: list[Donor] = []
    for donor_id, row in last.iterrows():
        s_date = row[susp_date_col]
        s_days = int(row[susp_days_col])
        def_end = (s_date + pd.Timedelta(days=s_days)) if (s_days > 0 and pd.notna(s_date)) else None
        out.append(
            Donor(
                id=int(donor_id),
                abo=str(row[abo_col]),
                rh=str(row[rh_col]),
                birth_date=row[birth_col],
                max_donation_age=int(row[max_age_col]),
                sex=str(row[sex_col]),
                is_high_frequency=bool(row[high_freq_col]),
                had_severe_adverse_reaction=bool(row[severe_react_col]),
                prefered_donation_site_1_lat=float(row[pref_site_1_lat_col]),
                prefered_donation_site_1_long=float(row[pref_site_1_lon_col]),
                prefered_donation_site_2_lat=float(row[pref_site_2_lat_col]),
                prefered_donation_site_2_long=float(row[pref_site_2_lon_col]),
                last_suspension=(s_date, s_days),
                past_donations=past_lists.get(int(donor_id), []),
                deferral_end=def_end,
                donor_type=DonorType.PLACEHOLDER,
                yearly_invites_sent=0,
            )
        )

    # Optional municipality assignment when geo_utils is available
    try:
        from geo_utils import assign_concelhos

        lats = [donor.prefered_donation_site_1_lat for donor in out]
        lons = [donor.prefered_donation_site_1_long for donor in out]
        for donor, concelho in zip(out, assign_concelhos(lats, lons)):
            donor.concelho = concelho
    except Exception:
        pass

    return out
