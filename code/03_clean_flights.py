"""Clean the monthly BTS files into one table.

Keeps flights with origin and destination in the airport set. Scheduled departure times are local, so they
are converted to UTC with the airport time zone. Scheduled arrival in UTC is departure plus scheduled
elapsed time, which avoids errors on overnight flights and across time zones.
"""
from __future__ import annotations

import sys
from pathlib import Path
import zipfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root
from airport_tz import AIRPORT_TZ

log = get_logger("clean_bts")

KEEP_COLS = [
    "FlightDate", "Reporting_Airline", "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin", "Dest",
    "CRSDepTime", "DepTime", "DepDelay", "DepDelayMinutes",
    "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn",
    "CRSArrTime", "ArrTime", "ArrDelay", "ArrDelayMinutes",
    "Cancelled", "CancellationCode", "Diverted",
    "CRSElapsedTime", "ActualElapsedTime", "AirTime",
    "Distance",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]


def parse_hhmm(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    hh = (s // 100).clip(lower=0, upper=23)
    mm = (s % 100).clip(lower=0, upper=59)
    return hh * 60 + mm


def localize_to_utc(naive_series: pd.Series, airport_series: pd.Series,
                    tz_map: dict) -> pd.Series:
    """Group by airport, localize each subgroup to its IANA tz, convert to UTC."""
    out = pd.Series(pd.NaT, index=naive_series.index, dtype="datetime64[ns, UTC]")
    naive_dt = pd.to_datetime(naive_series, errors="coerce")
    for ap, idx in airport_series.groupby(airport_series).groups.items():
        tz = tz_map.get(ap)
        if tz is None:
            continue
        sub = naive_dt.loc[idx]
        try:
            local = sub.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
            out.loc[idx] = local.dt.tz_convert("UTC")
        except Exception as e:
            log.warning(f"[tz  ] {ap} localization failed: {e}")
    return out


def clean_one_month(zip_path: Path, airport_set: set) -> pd.DataFrame:
    log.info(f"[read] {zip_path.name}")
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name) as fh:
            df = pd.read_csv(fh, usecols=lambda c: c in KEEP_COLS,
                             encoding="latin-1", low_memory=False)

    n_before = len(df)
    df = df[df["Origin"].isin(airport_set) & df["Dest"].isin(airport_set)].copy()
    log.info(f"[filt] {n_before:,} -> {len(df):,} flights kept after AND filter")

    df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")

    for col in ["CRSDepTime", "DepTime", "WheelsOff", "WheelsOn",
                "CRSArrTime", "ArrTime"]:
        df[col + "_min"] = parse_hhmm(df[col])

    df["CRSDepDateTime"] = df["FlightDate"] + pd.to_timedelta(
        df["CRSDepTime_min"], unit="m")
    df["CRSArrDateTime"] = df["FlightDate"] + pd.to_timedelta(
        df["CRSArrTime_min"], unit="m")
    overnight = df["CRSArrTime_min"] < df["CRSDepTime_min"]
    df.loc[overnight, "CRSArrDateTime"] += pd.Timedelta(days=1)

    log.info(f"[tz  ] localizing {len(df):,} flights to UTC ...")
    df["CRSDepDateTime_UTC"] = localize_to_utc(
        df["CRSDepDateTime"], df["Origin"], AIRPORT_TZ)
    elapsed = pd.to_numeric(df["CRSElapsedTime"], errors="coerce")
    df["CRSArrDateTime_UTC"] = df["CRSDepDateTime_UTC"] + pd.to_timedelta(
        elapsed, unit="m")
    nan_mask = df["CRSArrDateTime_UTC"].isna() & df["CRSArrDateTime"].notna()
    if nan_mask.any():
        df.loc[nan_mask, "CRSArrDateTime_UTC"] = localize_to_utc(
            df.loc[nan_mask, "CRSArrDateTime"], df.loc[nan_mask, "Dest"], AIRPORT_TZ)

    df["Cancelled"] = df["Cancelled"].fillna(0).astype(int)
    df["Diverted"] = df["Diverted"].fillna(0).astype(int)

    log.info(f"[ok  ] {zip_path.name}: {len(df):,} flights, UTC coverage "
             f"dep={df['CRSDepDateTime_UTC'].notna().mean():.1%} "
             f"arr={df['CRSArrDateTime_UTC'].notna().mean():.1%}")
    return df


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    airport_set = set(cfg["airports"])
    raw = get_repo_root() / cfg["paths"]["raw"] / "bts"
    out = ensure_dir(get_repo_root() / cfg["paths"]["interim"])

    months = cfg["months"]
    parts = []
    for m in months:
        z = raw / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{m}.zip"
        if not z.exists():
            log.warning(f"[skip] missing {z.name}")
            continue
        parts.append(clean_one_month(z, airport_set))

    if not parts:
        log.error("No months processed - did you run 01_download_flights.py first?")
        return 1

    df = pd.concat(parts, ignore_index=True)
    target = out / f"flights_{year}.parquet"
    df.to_parquet(target, index=False)
    log.info(f"[done] wrote {target} ({len(df):,} flights, "
             f"{df['Origin'].nunique()} origins / {df['Dest'].nunique()} destinations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
