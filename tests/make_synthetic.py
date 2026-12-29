"""Write a small synthetic year of flights and weather, in the format of the real files, to test the scripts.

    python tests/make_synthetic.py [flights per day]

The numbers have no meaning. The script stops if data/raw already holds files.
"""
from __future__ import annotations

import gzip
import io
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from utils import load_config, get_logger, ensure_dir, get_repo_root, AIRPORT_COORDS, haversine_km

log = get_logger("synthetic")
RNG = np.random.default_rng(42)


def hhmm_int(dt: datetime) -> int:
    return dt.hour * 100 + dt.minute


def synth_month(year: int, month: int, airports: list[str],
                flights_per_day: int = 600) -> pd.DataFrame:
    """Generate ~flights_per_day flights per day for the given month."""
    days = pd.date_range(f"{year}-{month:02d}-01",
                         periods=pd.Period(f"{year}-{month:02d}").days_in_month,
                         freq="D")
    rows = []

    # Pre-compute distances
    pair_dist = {}
    for o in airports:
        for d in airports:
            if o == d:
                continue
            la, lo = AIRPORT_COORDS[o]; lb, lob = AIRPORT_COORDS[d]
            pair_dist[(o, d)] = haversine_km(la, lo, lb, lob)

    carriers = ["AA", "DL", "UA", "WN", "B6"]
    tails = {c: [f"N{c}{i:03d}" for i in range(1, 401)] for c in carriers}

    flight_id = 0
    for day in days:
        # Choose origin-dest pairs roughly proportional to airport "size"
        n = flights_per_day
        # bias top airports to have more flights
        weights = np.array([1.0 + 2 * (a in {"ATL","ORD","DFW","DEN","LAX"}) for a in airports])
        weights = weights / weights.sum()
        origins = RNG.choice(airports, size=n, p=weights)
        dests = []
        for o in origins:
            d = RNG.choice([a for a in airports if a != o])
            dests.append(d)
        for o, d in zip(origins, dests):
            flight_id += 1
            carrier = RNG.choice(carriers)
            tail = RNG.choice(tails[carrier])
            # CRSDepTime, uniform over operational hours, weighted toward 06:00 to 22:00
            dep_min = int(RNG.normal(loc=14*60, scale=4*60)) % (24*60)
            dep_hh, dep_mm = divmod(dep_min, 60)
            dist_km = pair_dist[(o, d)]
            block_min = max(45, int(dist_km / 800.0 * 60 + 30))  # rough block time
            crs_dep = day.replace(hour=dep_hh, minute=dep_mm)
            crs_arr = crs_dep + timedelta(minutes=block_min)
            # Stochastic delay, heavy-tailed; afternoon flights more delayed
            base_delay = max(0, RNG.normal(2 + (dep_hh > 12) * 4, 12))
            # Hub effect, big airports propagate more
            if o in {"ATL","ORD","EWR"}:
                base_delay *= RNG.uniform(1.0, 1.6)
            dep_delay = base_delay + RNG.exponential(3) - 2
            arr_delay = dep_delay + RNG.normal(0, 5)
            taxi_out = max(8, RNG.normal(15, 5))
            taxi_in = max(4, RNG.normal(7, 3))
            cancelled = int(RNG.random() < 0.012)
            diverted = int(RNG.random() < 0.003)

            actual_dep = crs_dep + timedelta(minutes=float(dep_delay))
            actual_arr = crs_arr + timedelta(minutes=float(arr_delay))
            wheels_off = actual_dep + timedelta(minutes=float(taxi_out))
            wheels_on = actual_arr - timedelta(minutes=float(taxi_in))

            rows.append({
                "FlightDate": day.strftime("%Y-%m-%d"),
                "Reporting_Airline": carrier,
                "Tail_Number": tail,
                "Flight_Number_Reporting_Airline": flight_id,
                "Origin": o, "Dest": d,
                "CRSDepTime": hhmm_int(crs_dep),
                "DepTime": hhmm_int(actual_dep) if not cancelled else "",
                "DepDelay": round(dep_delay, 1) if not cancelled else "",
                "DepDelayMinutes": max(0, round(dep_delay, 1)) if not cancelled else "",
                "TaxiOut": round(taxi_out, 1) if not cancelled else "",
                "WheelsOff": hhmm_int(wheels_off) if not cancelled else "",
                "WheelsOn": hhmm_int(wheels_on) if not cancelled else "",
                "TaxiIn": round(taxi_in, 1) if not cancelled else "",
                "CRSArrTime": hhmm_int(crs_arr),
                "ArrTime": hhmm_int(actual_arr) if not cancelled else "",
                "ArrDelay": round(arr_delay, 1) if not cancelled else "",
                "ArrDelayMinutes": max(0, round(arr_delay, 1)) if not cancelled else "",
                "Cancelled": float(cancelled),
                "CancellationCode": "" if not cancelled else RNG.choice(["A","B","C","D"]),
                "Diverted": float(diverted),
                "CRSElapsedTime": block_min,
                "ActualElapsedTime": block_min + (arr_delay - dep_delay) if not cancelled else "",
                "AirTime": (block_min - taxi_out - taxi_in) if not cancelled else "",
                "Distance": int(dist_km * 0.621),  # miles
                "CarrierDelay": "" if not cancelled else 0,
                "WeatherDelay": "",
                "NASDelay": "",
                "SecurityDelay": "",
                "LateAircraftDelay": "",
            })

    df = pd.DataFrame(rows)
    log.info(f"  synth month {year}-{month:02d}: {len(df):,} rows")
    return df


def write_bts_zip(df: pd.DataFrame, year: int, month: int, dest_dir: Path) -> Path:
    target = dest_dir / (
        f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")
    csv_buf = io.BytesIO()
    df.to_csv(csv_buf, index=False, encoding="latin-1")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"On_Time_Reporting_Carrier_On_Time_Performance_{year}_{month}.csv",
                    csv_buf.getvalue())
    return target


def write_synth_weather(year: int, airports: list[str], dest_dir: Path) -> None:
    """One CSV per airport with hourly synthetic METAR rows for the year."""
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz="UTC")
    for ap in airports:
        rows = pd.DataFrame({
            "station": ap,
            "valid": hours,
            "tmpf": 30 + 30 * np.sin(np.linspace(0, 6.28*4, len(hours))) + RNG.normal(0,3,len(hours)),
            "dwpf": 20 + 20 * np.sin(np.linspace(0, 6.28*4, len(hours))) + RNG.normal(0,3,len(hours)),
            "relh": 60 + RNG.normal(0,15,len(hours)).clip(-60,40),
            "drct": (RNG.uniform(0,360,len(hours))).round(0),
            "sknt": np.abs(RNG.normal(8,4,len(hours))).round(1),
            "p01i": np.where(RNG.random(len(hours))<0.05, RNG.exponential(0.05,len(hours)), 0).round(2),
            "alti": (29.92 + RNG.normal(0,0.1,len(hours))).round(2),
            "mslp": (1013 + RNG.normal(0,5,len(hours))).round(1),
            "vsby": (10 - RNG.exponential(0.6, len(hours))).clip(0.5, 10).round(1),
            "gust": np.where(RNG.random(len(hours))<0.1,
                             np.abs(RNG.normal(15,5,len(hours))), 0).round(1),
        })
        target = dest_dir / f"{ap}_{year}.csv.gz"
        rows.to_csv(target, index=False, compression="gzip")
    log.info(f"  synth weather: wrote {len(airports)} airport files")


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    airports = cfg["airports"]
    bts_dir = ensure_dir(get_repo_root() / cfg["paths"]["raw"] / "bts")
    wx_dir  = ensure_dir(get_repo_root() / cfg["paths"]["raw"] / "weather")

    if any(bts_dir.iterdir()) or any(wx_dir.iterdir()):
        log.error("data/raw is not empty. Synthetic files are never mixed with real ones.")
        return 1
    per_day = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    for m in cfg["months"]:
        write_bts_zip(synth_month(year, m, airports, flights_per_day=per_day), year, m, bts_dir)
    write_synth_weather(year, airports, wx_dir)
    log.info("Synthetic data written. Run scripts 03 to 17.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
