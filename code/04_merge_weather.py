"""Join hourly weather to each flight at the origin and the destination, on UTC hours.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("merge_weather")

WEATHER_COLS = ["tmpf", "dwpf", "relh", "drct", "sknt", "p01i", "alti", "mslp",
                "vsby", "gust"]


def load_weather_for_airport(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "valid" not in df.columns:
        return pd.DataFrame()
    df["valid"] = pd.to_datetime(df["valid"], errors="coerce", utc=True)
    df = df.dropna(subset=["valid"])
    for c in WEATHER_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].replace("M", None), errors="coerce")
    df["hour"] = df["valid"].dt.floor("h")
    agg = df.groupby(["station", "hour"], as_index=False)[WEATHER_COLS].mean()
    agg = agg.rename(columns={"station": "airport"})
    return agg


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    interim = get_repo_root() / cfg["paths"]["interim"]
    raw = get_repo_root() / cfg["paths"]["raw"] / "weather"
    out = ensure_dir(get_repo_root() / cfg["paths"]["processed"])

    flights_path = interim / f"flights_{year}.parquet"
    if not flights_path.exists():
        log.error(f"Missing {flights_path}; run 03_clean_flights.py first.")
        return 1

    log.info(f"[read] {flights_path}")
    fl = pd.read_parquet(flights_path)

    if "CRSDepDateTime_UTC" not in fl.columns:
        log.error("CRSDepDateTime_UTC column missing. Run 03_clean_flights.py again.")
        return 1

    parts = []
    for ap in cfg["airports"]:
        w = raw / f"{ap}_{year}.csv.gz"
        if not w.exists():
            log.warning(f"[skip] missing {w}")
            continue
        parts.append(load_weather_for_airport(w))
    if not parts:
        log.error("No weather files; run 02_download_weather.py first.")
        return 1
    weather = pd.concat(parts, ignore_index=True)
    log.info(f"[wx  ] {len(weather):,} airport-hour weather rows")

    fl["dep_hour"] = fl["CRSDepDateTime_UTC"].dt.floor("h")
    fl["arr_hour"] = fl["CRSArrDateTime_UTC"].dt.floor("h")

    o_w = weather.rename(columns={c: c + "_orig" for c in WEATHER_COLS}).rename(
        columns={"airport": "Origin", "hour": "dep_hour"})
    fl = fl.merge(o_w, on=["Origin", "dep_hour"], how="left")
    d_w = weather.rename(columns={c: c + "_dest" for c in WEATHER_COLS}).rename(
        columns={"airport": "Dest", "hour": "arr_hour"})
    fl = fl.merge(d_w, on=["Dest", "arr_hour"], how="left")

    target = out / f"flights_with_weather_{year}.parquet"
    fl.to_parquet(target, index=False)
    log.info(f"[done] wrote {target} ({len(fl):,} flights)")
    cov_o = fl["tmpf_orig"].notna().mean()
    cov_d = fl["tmpf_dest"].notna().mean()
    log.info(f"[stat] weather coverage origin={cov_o:.1%} dest={cov_d:.1%}")
    if cov_o < 0.7 or cov_d < 0.7:
        log.warning("Weather coverage below 70% - unexpected. "
                    "Check 03_clean_flights.py output and the weather file year range.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
