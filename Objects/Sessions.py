from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    capacity: int
    first_date: pd.Timestamp      # first day of window (eligibility check)
    last_date: pd.Timestamp       # last day of window (assumed donation date)
    dates: tuple                   # all active days in the window (for debugging)
    distrito: str
    coords: tuple[float, float]
    concelho: str = ""            # GADM level-2 municipality (assigned via geo_utils)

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

    required = [id_col, capacity_col, first_date_col, last_date_col, distrito_col, lat_col, lon_col]

    # dates_col is optional — daily mode won't have it
    has_dates = dates_col in df.columns

    missing_cols = [c for c in required if c not in df.columns]
    assert not missing_cols, f"ERROR: missing required columns: {missing_cols}"

    d = df[required].copy()

    miss = d.isna().sum()
    bad = miss[miss > 0]
    assert bad.empty, (
        "ERROR: missing values in required columns:\n"
        + "\n".join([f"  - {col}: {int(n)} missing" for col, n in bad.items()])
    )

    sid = d[id_col].astype("string").str.strip()
    assert (sid != "").all(), f"ERROR: empty strings found in {id_col}"

    cap = pd.to_numeric(d[capacity_col], errors="coerce")
    assert cap.notna().all(), f"ERROR: non-numeric values found in {capacity_col}"
    assert (cap % 1 == 0).all(), f"ERROR: non-integer values found in {capacity_col}"
    cap = cap.astype("int64")

    fdt = pd.to_datetime(d[first_date_col], errors="coerce")
    assert fdt.notna().all(), f"ERROR: unparseable dates found in {first_date_col}"

    ldt = pd.to_datetime(d[last_date_col], errors="coerce")
    assert ldt.notna().all(), f"ERROR: unparseable dates found in {last_date_col}"

    assert (fdt <= ldt).all(), "ERROR: first_date > last_date found (window is backwards)"

    dist = d[distrito_col].astype("string").str.strip()
    assert (dist != "").all(), f"ERROR: empty strings found in {distrito_col}"

    lat = pd.to_numeric(d[lat_col], errors="coerce")
    lon = pd.to_numeric(d[lon_col], errors="coerce")
    assert lat.notna().all(), f"ERROR: non-numeric values found in {lat_col}"
    assert lon.notna().all(), f"ERROR: non-numeric values found in {lon_col}"
    assert ((lat >= -90) & (lat <= 90)).all(), f"ERROR: {lat_col} out of [-90, 90]"
    assert ((lon >= -180) & (lon <= 180)).all(), f"ERROR: {lon_col} out of [-180, 180]"

    coords = list(zip(lat.astype(float).tolist(), lon.astype(float).tolist()))

    out: list[Session] = []
    for i in range(len(d)):
        if has_dates:
            raw = df[dates_col].iloc[i]
            # handle both list and string representations
            if isinstance(raw, str):
                days = tuple(sorted(pd.to_datetime(eval(raw)).tolist()))
            else:
                days = tuple(sorted(pd.to_datetime(raw).tolist()))
        else:
            # daily mode: dates is just the single day
            days = (fdt.iloc[i],)

        out.append(Session(
            id=str(sid.iloc[i]),
            capacity=int(cap.iloc[i]),
            first_date=fdt.iloc[i],
            last_date=ldt.iloc[i],
            dates=days,
            distrito=str(dist.iloc[i]),
            coords=coords[i],
        ))
    # Batch-assign GADM level-2 concelho from session coordinates.
    try:
        from geo_utils import assign_concelhos
        lats = [s.coords[0] for s in out]
        lons = [s.coords[1] for s in out]
        concelhos = assign_concelhos(lats, lons)
        out = [
            Session(
                id=s.id, capacity=s.capacity,
                first_date=s.first_date, last_date=s.last_date,
                dates=s.dates, distrito=s.distrito,
                coords=s.coords, concelho=c,
            )
            for s, c in zip(out, concelhos)
        ]
    except Exception as e:
        print(f"[Session] Warning: concelho assignment skipped ({e})")

    return out