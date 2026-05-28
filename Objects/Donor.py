from dataclasses import dataclass, field
from typing import List
import numpy as np
import pandas as pd
from enum import Enum

allowed_abo={"A", "B", "AB", "O",}
drop_abo = {"A1", "A2", "A1B", "A2B"}
allowed_rh  = {"+", "-"}

class DonorType(Enum):
    # (label, probability of this donor actually donating after being invited )
    REGULAR        = ("regular",        0.05)
    HIGH_FREQUENCY = ("high_frequency", 0.05)
    LAPSED         = ("lapsed",         0.05)
    NEW            = ("new",            0.05)
    ADVERSE        = ("adverse",        0.05)
    PLACEHOLDER    = ("placeholder",    0.05)

    @property
    def probability(self):
        return self.value[1]

@dataclass(slots=True)
class Donor:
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
    concelho: str = ""          # GADM level-2 municipality of preferred donation site
    show_up_prob: float = 0.05  # scenario-specific show-up probability for simulation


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
    pref_site_1_lat_col: str = "pref_lat",  # 1st prefered site Latitude e.g. Preferred Brigade
    pref_site_1_lon_col: str = "pref_long",  # 1st prefered site Longitude
    pref_site_2_lat_col: str = "pref_home_lat",  # 2nd  prefered site Latitude e.g. Home
    pref_site_2_lon_col: str = "pref_home_long",  # 2nd  prefered site Longitude
    max_age_col: str = "max_donation_age",
    susp_date_col: str = "last_donation_date",
    susp_days_col: str = "last_donation_suspension_days",
) -> list[Donor]:

    planning_start = pd.to_datetime(planning_start)

    required = [
        dn_col, abo_col, rh_col, birth_col, max_age_col, sex_col,
        hist_col, high_freq_col, severe_react_col,
        pref_site_1_lat_col, pref_site_1_lon_col,
        susp_date_col, susp_days_col,
    ]

    # 0) required columns must exist
    missing_cols = [c for c in required if c not in df.columns]
    assert not missing_cols, f"ERROR: missing required columns: {missing_cols}"

    # work on a copy of just what we need
    d = df[required].copy()

    # 1) no NaN/NA allowed in required columns, EXCEPT the four site coordinate columns.
    # Each donor has at least one valid site (site 1 or site 2), but either can be NaN.
    exempt_cols = [
        pref_site_1_lat_col, pref_site_1_lon_col,
        pref_site_2_lat_col, pref_site_2_lon_col,
        susp_date_col,
    ]
    miss = d.drop(columns=exempt_cols, errors="ignore").isna().sum()
    bad = miss[miss > 0]
    assert bad.empty, (
            "ERROR: missing values in required columns:\n"
            + "\n".join([f"  - {col}: {int(n)} missing" for col, n in bad.items()])
    )
    # At least one of the two preferred sites must be valid per donor
    site1_missing = d[pref_site_1_lat_col].isna() | d[pref_site_1_lon_col].isna()
    site2_missing = d[pref_site_2_lat_col].isna() | d[pref_site_2_lon_col].isna()
    both_missing  = site1_missing & site2_missing
    assert not both_missing.any(), (
        f"ERROR: {both_missing.sum()} donors have no valid preferred site "
        f"(both site 1 and site 2 coordinates are NaN)."
    )

    # 2) STRICT: must already be exactly 1 row per donor
    assert not d[dn_col].duplicated().any(), (
        f"ERROR: expected 1 row per donor, found duplicates (examples donor_ids: "
        f"{d.loc[d[dn_col].duplicated(keep=False), dn_col].head(10).tolist()})"
    )

    # 3) donor id must be integer-like
    dn = pd.to_numeric(d[dn_col], errors="coerce")
    assert dn.notna().all(), f"ERROR: non-numeric values found in {dn_col}"
    assert (dn % 1 == 0).all(), f"ERROR: non-integer values found in {dn_col}"
    dn = dn.astype("int64")
    assert (dn > 0).all(), f"ERROR: non-positive donor ids found in {dn_col}"
    d[dn_col] = dn

    # 4) birth date must parse
    bd = pd.to_datetime(d[birth_col], errors="coerce")
    assert bd.notna().all(), f"ERROR: unparseable dates found in {birth_col}"
    d[birth_col] = bd

    # 4.5) max donation age must be integer-like and positive
    mage = pd.to_numeric(d[max_age_col], errors="coerce")
    assert mage.notna().all(), f"ERROR: non-numeric values found in {max_age_col}"
    assert (mage % 1 == 0).all(), f"ERROR: non-integer values found in {max_age_col}"
    mage = mage.astype("int64")
    assert (mage > 0).all(), f"ERROR: non-positive or zero ages found in {max_age_col}"
    d[max_age_col] = mage

    # 5) ABO cleanup
    d[abo_col] = d[abo_col].astype(str).str.strip().str.upper()

    # 1. Ensure every value is either in the sets of allowed or not allowed ABO types
    #    (We do this before filtering so we don't silently hide data corruption)
    bad_mask = ~d[abo_col].isin(allowed_abo | drop_abo)
    assert not bad_mask.any(), (
        f"ERROR: invalid ABO values found: {d.loc[bad_mask, abo_col].unique().tolist()}"
    )

    # 1.5 Find out exactly who is about to be dropped so we can log it
    dropped_df = d[~d[abo_col].isin(allowed_abo)]

    # 2. Filter: Keep only the  types we want to mantain
    d = d[d[abo_col].isin(allowed_abo)].copy()

    n_dropped = len(dropped_df)
    if n_dropped > 0:
        # Get a breakdown of the dropped blood types
        dropped_counts = dropped_df[abo_col].value_counts().to_dict()
        print(f"Dropped {n_dropped} donors due to unsupported ABO subtypes: {dropped_counts}")

    # 6) Rh cleanup and check if we have umexpect Rh types in our data
    rh = d[rh_col].astype("string").str.strip().str.upper()
    bad = rh.notna() & ~rh.isin(allowed_rh)
    assert not bad.any(), f"ERROR: invalid Rh values found (examples: {rh[bad].head(10).tolist()})"
    d[rh_col] = rh

    # 7) Donor sex sanity check (already M/F)
    sex = d[sex_col].astype("string").str.strip().str.upper()
    allowed_sex = {"M", "F"}
    bad = sex.notna() & ~sex.isin(allowed_sex)
    assert not bad.any(), f"ERROR: invalid sex values found (examples: {sex[bad].head(10).tolist()})"
    d[sex_col] = sex

    # 8) flags must be boolean-like
    d[high_freq_col] = d[high_freq_col].astype(bool)
    d[severe_react_col] = d[severe_react_col].astype(bool)

    # 9) preferred site fields (pref_id can be NA)
    lat1 = pd.to_numeric(d[pref_site_1_lat_col], errors="coerce")
    lon1 = pd.to_numeric(d[pref_site_1_lon_col], errors="coerce")
    lat2 = pd.to_numeric(d[pref_site_2_lat_col], errors="coerce")
    lon2 = pd.to_numeric(d[pref_site_2_lon_col], errors="coerce")

    # Assert that the donor has atleast one prefered donation site
    has_site_1 = lat1.notna() & lon1.notna()
    has_site_2 = lat2.notna() & lon2.notna()
    has_at_least_one = has_site_1 | has_site_2

    assert has_at_least_one.all(), (
        f"ERROR: Donors found without ANY valid donation site coordinates. "
        f"(examples donor_ids: {d.loc[~has_at_least_one, dn_col].head().tolist()})"
    )

    # Range checks on the donation site coordinates (only applied to non-NaN values)
    assert ((lat1.dropna() >= -90) & (lat1.dropna() <= 90)).all(), f"ERROR: {pref_site_1_lat_col} out of [-90, 90]"
    assert ((lon1.dropna() >= -180) & (lon1.dropna() <= 180)).all(), f"ERROR: {pref_site_1_lon_col} out of [-180, 180]"
    assert ((lat2.dropna() >= -90) & (lat2.dropna() <= 90)).all(), f"ERROR: {pref_site_2_lat_col} out of [-90, 90]"
    assert ((lon2.dropna() >= -180) & (lon2.dropna() <= 180)).all(), f"ERROR: {pref_site_2_lon_col} out of [-180, 180]"

    d[pref_site_1_lat_col] = lat1.astype(float)
    d[pref_site_1_lon_col] = lon1.astype(float)
    d[pref_site_2_lat_col] = lat2.astype(float)
    d[pref_site_2_lon_col] = lon2.astype(float)

    # 10) suspension must be strict: days integer >= 0, and missing dates are only allowed when there is no carry-over suspension to enforce at planning_start.
    sdays = pd.to_numeric(d[susp_days_col], errors="coerce")
    assert sdays.notna().all(), f"ERROR: non-numeric values found in {susp_days_col}"
    assert (sdays % 1 == 0).all(), f"ERROR: non-integer values found in {susp_days_col}"
    sdays = sdays.astype("int64")
    assert (sdays >= 0).all(), f"ERROR: negative suspension days found in {susp_days_col}"
    d[susp_days_col] = sdays

    raw_missing_susp_date = d[susp_date_col].isna()
    sdt = pd.to_datetime(d[susp_date_col], errors="coerce")
    bad_susp_date = sdt.isna() & ~raw_missing_susp_date
    assert not bad_susp_date.any(), f"ERROR: unparseable dates found in {susp_date_col}"

    invalid_missing_susp = raw_missing_susp_date & (sdays > 0)
    assert not invalid_missing_susp.any(), (
        f"ERROR: missing {susp_date_col} requires {susp_days_col} == 0 "
        f"(examples donor_ids: {d.loc[invalid_missing_susp, dn_col].head(10).tolist()})"
    )
    d[susp_date_col] = sdt

    # OPT: if suspension ends before planning_start, treat it as 0 days this help us not calulate suspensions if the donor is no longer suspspended during the planning horizon
    susp_end = d[susp_date_col] + pd.to_timedelta(d[susp_days_col], unit="D")
    d.loc[susp_end < planning_start, susp_days_col] = 0

    # 11) past donations list comes from donor_donations_history; must be strictly < planning_start

    # OPTIONAL STRICT TYPE ASSERT
    sample = d[hist_col].dropna()
    if len(sample):
        t0 = type(sample.iloc[0])
        assert issubclass(t0, (np.ndarray, list, tuple)), (
            f"ERROR: {hist_col} expected numpy.ndarray/list/tuple per cell, got {t0}. "
            f"Example value: {sample.iloc[0]!r}"
        )

    #takes one donor’s history and turns it into a clean sorted list of pd.Timestamps only before planning_start
    def _coerce_hist_fast(x):
        # Handle NA / None
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return []

        if isinstance(x, (list, tuple, pd.Series)):
            x = np.asarray(list(x), dtype=object)
        elif isinstance(x, np.ndarray):
            pass
        else:
            raise TypeError(f"ERROR: {hist_col} cell has unexpected type {type(x)}: {x!r}")


        if x.size == 0:
            return []

        dt = pd.to_datetime(x, errors="coerce")
        dt = dt[~pd.isna(dt)]

        # Keep STRICT: do NOT include planning_start or after
        out = [t for t in dt.tolist() if t < planning_start]
        out.sort()
        return out

    donor_ids = d[dn_col].to_numpy()
    hist_vals = d[hist_col].to_numpy()

    past_lists = {}
    bad_ids = []

    for donor_id, hv in zip(donor_ids, hist_vals):
        lst = _coerce_hist_fast(hv)

        # STRICT check: if anything was >= planning_start in the raw data, flag it
        # (we detect this by comparing parsed valid dates with the filtered list length)

        raw_dt = pd.to_datetime(hv if isinstance(hv, np.ndarray) else list(hv), errors="coerce")
        raw_dt = raw_dt[~pd.isna(raw_dt)]
        if (raw_dt >= planning_start).any():
            bad_ids.append(int(donor_id))

        past_lists[int(donor_id)] = lst

    assert not bad_ids, (
        f"ERROR: {hist_col} contains dates >= planning_start "
        f"(examples donor_ids: {bad_ids[:10]})"
    )

    # 12) current donor row is the row itself
    last = d.set_index(dn_col)

    out: list[Donor] = []
    for donor_id, row in last.iterrows():
        pd_list = past_lists.get(donor_id, [])

        out.append(Donor(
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
            last_suspension=(row[susp_date_col], int(row[susp_days_col])),
            past_donations=pd_list,
            donor_type=DonorType.PLACEHOLDER,  # FIXED: Added placeholder so dataclass doesn't crash
            yearly_invites_sent=0,
        ))

    # Batch-assign GADM level-2 concelho from preferred donation site coordinates.
    try:
        from geo_utils import assign_concelhos
        lats = [d.prefered_donation_site_1_lat for d in out]
        lons = [d.prefered_donation_site_1_long for d in out]
        concelhos = assign_concelhos(lats, lons)
        for d, c in zip(out, concelhos):
            d.concelho = c
    except Exception as e:
        print(f"[Donor] Warning: concelho assignment skipped ({e})")

    return out
