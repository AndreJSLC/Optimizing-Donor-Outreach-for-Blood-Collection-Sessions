"""Collection session-window data model and DataFrame loader."""

from __future__ import annotations

import ast
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class Session:
    """Representation of a blood collection session-window.

    A session-window aggregates one or more active collection days at a single
    site within a short block (e.g., a two-week window). Eligibility and
    minimum-gap start checks use ``first_date``, while rolling 365-day limits
    and inter-session gap end checks conservatively use ``last_date``.
    """

    id: str
    capacity: float
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    dates: tuple
    distrito: str
    coords: tuple[float, float]
    concelho: str = ""


def sessions_from_parquet(
    df: pd.DataFrame,
    *,
    id_col: str = "session_id",
    capacity_col: str = "capacity",
    first_date_col: str = "first_date",
    last_date_col: str = "end_date",
    dates_col: str = "session_days",
    distrito_col: str = "distrito",
    lat_col: str = "Lat",
    lon_col: str = "Long",
) -> list[Session]:
    """Build validated ``Session`` objects from a session-window DataFrame."""
    required = [
        id_col, capacity_col, first_date_col, last_date_col,
        distrito_col, lat_col, lon_col,
    ]
    has_dates = dates_col in df.columns

    missing_cols = [c for c in required if c not in df.columns]
    assert not missing_cols, f"Missing required columns: {missing_cols}"

    d = df[required].copy()
    miss = d.isna().sum()
    bad = miss[miss > 0]
    assert bad.empty, (
        "Missing values in required columns:\n"
        + "\n".join(f"  - {col}: {int(n)} missing" for col, n in bad.items())
    )

    sid = d[id_col].astype("string").str.strip()
    assert (sid != "").all(), f"Empty strings found in {id_col}"

    cap = pd.to_numeric(d[capacity_col], errors="coerce")
    assert cap.notna().all(), f"Non-numeric values found in {capacity_col}"
    assert (cap >= 0).all(), f"Negative values found in {capacity_col}"

    fdt = pd.to_datetime(d[first_date_col], errors="coerce")
    ldt = pd.to_datetime(d[last_date_col], errors="coerce")
    assert fdt.notna().all(), f"Unparseable dates found in {first_date_col}"
    assert ldt.notna().all(), f"Unparseable dates found in {last_date_col}"
    assert (fdt <= ldt).all(), "Found session with first_date > last_date"

    dist = d[distrito_col].astype("string").str.strip()
    assert (dist != "").all(), f"Empty strings found in {distrito_col}"

    lat = pd.to_numeric(d[lat_col], errors="coerce")
    lon = pd.to_numeric(d[lon_col], errors="coerce")
    assert lat.notna().all() and lon.notna().all(), "Invalid coordinates"
    assert ((lat >= -90) & (lat <= 90)).all(), f"{lat_col} out of [-90, 90]"
    assert ((lon >= -180) & (lon <= 180)).all(), f"{lon_col} out of [-180, 180]"

    coords = list(zip(lat.astype(float).tolist(), lon.astype(float).tolist()))

    out: list[Session] = []
    for i in range(len(d)):
        if has_dates:
            raw = df[dates_col].iloc[i]
            parsed = ast.literal_eval(raw) if isinstance(raw, str) else raw
            days = tuple(sorted(pd.to_datetime(parsed).tolist()))
        else:
            days = (fdt.iloc[i],)

        cap_val = float(cap.iloc[i])
        out.append(
            Session(
                id=str(sid.iloc[i]),
                capacity=int(cap_val) if cap_val.is_integer() else cap_val,
                first_date=fdt.iloc[i],
                last_date=ldt.iloc[i],
                dates=days,
                distrito=str(dist.iloc[i]),
                coords=coords[i],
            )
        )

    # Optional municipality assignment when geo_utils is available
    try:
        from geo_utils import assign_concelhos

        lats = [s.coords[0] for s in out]
        lons = [s.coords[1] for s in out]
        out = [
            Session(
                id=s.id,
                capacity=s.capacity,
                first_date=s.first_date,
                last_date=s.last_date,
                dates=s.dates,
                distrito=s.distrito,
                coords=s.coords,
                concelho=concelho,
            )
            for s, concelho in zip(out, assign_concelhos(lats, lons))
        ]
    except Exception:
        pass

    return out
