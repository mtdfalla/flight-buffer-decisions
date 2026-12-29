"""Build flight-level features: time of day and season, traffic, lagged delays, taxi times and rotation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("build_features")


def cyclic(values: pd.Series, period: int) -> pd.DataFrame:
    """Return sin/cos encoding of a periodic integer series."""
    rad = 2 * np.pi * values / period
    return pd.DataFrame({f"_sin": np.sin(rad), f"_cos": np.cos(rad)})


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    proc = get_repo_root() / cfg["paths"]["processed"]
    src = proc / f"flights_with_weather_{year}.parquet"
    if not src.exists():
        log.error(f"Missing {src}; run 04_merge_weather.py first.")
        return 1

    log.info(f"[read] {src}")
    df = pd.read_parquet(src)

    # ---------------- temporal features ----------------
    dep = pd.to_datetime(df["CRSDepDateTime"], utc=True, errors="coerce")
    df["hour_of_day"] = dep.dt.hour
    df["day_of_week"] = dep.dt.dayofweek
    df["month"]       = dep.dt.month
    df = pd.concat([df, cyclic(df["hour_of_day"], 24).add_prefix("hod")], axis=1)
    df = pd.concat([df, cyclic(df["day_of_week"], 7).add_prefix("dow")], axis=1)
    df = pd.concat([df, cyclic(df["month"], 12).add_prefix("mon")], axis=1)

    # ---------------- traffic density ------------------
    # Number of departures from origin in lookback window
    look = cfg["features"]["traffic_lookback_hours"]
    df = df.sort_values(["Origin", "dep_hour"]).reset_index(drop=True)

    # Build a hour-bucket departure count panel.
    dep_count = (df.groupby(["Origin", "dep_hour"]).size()
                   .rename("dep_in_hour").reset_index())
    # Rolling sum over the last `look` hours per airport.
    dep_count = dep_count.sort_values(["Origin", "dep_hour"])
    dep_count["traffic_orig"] = (
        dep_count.groupby("Origin")["dep_in_hour"]
        .rolling(window=look, min_periods=1).sum().reset_index(0, drop=True))
    df = df.merge(
        dep_count[["Origin", "dep_hour", "traffic_orig"]],
        on=["Origin", "dep_hour"], how="left")

    # ---------------- lagged delay ---------------------
    # Hourly mean origin departure delay then shifted by lag hours.
    hourly = (df.groupby(["Origin", "dep_hour"])["DepDelayMinutes"]
                .mean().rename("dep_delay_mean").reset_index()
                .sort_values(["Origin", "dep_hour"]))
    for lag in cfg["features"]["delay_lags_hours"]:
        col = f"dep_delay_lag_{lag}h"
        # Shift by `lag` rows where rows are hourly buckets per airport.
        hourly[col] = hourly.groupby("Origin")["dep_delay_mean"].shift(lag)
    df = df.merge(hourly.drop(columns=["dep_delay_mean"]),
                  on=["Origin", "dep_hour"], how="left")

    # ---------------- taxi statistics ------------------
    taxi_o = (df.groupby(["Origin", "hour_of_day"])["TaxiOut"]
                .median().rename("taxi_out_median").reset_index())
    taxi_i = (df.groupby(["Dest", "hour_of_day"])["TaxiIn"]
                .median().rename("taxi_in_median").reset_index())
    df = df.merge(taxi_o, on=["Origin", "hour_of_day"], how="left")
    df = df.merge(taxi_i, on=["Dest", "hour_of_day"], how="left")

    # ---------------- rotation feature ------------------
    # For each tail, sort by scheduled departure, compute previous flight's arrival delay.
    df = df.sort_values(["Tail_Number", "CRSDepDateTime"]).reset_index(drop=True)
    df["prev_tail_arr_delay"] = (
        df.groupby("Tail_Number")["ArrDelayMinutes"].shift(1))
    df["prev_tail_dest"] = df.groupby("Tail_Number")["Dest"].shift(1)
    df["prev_tail_consistency"] = (df["prev_tail_dest"] == df["Origin"]).astype(int)

    # ---------------- target columns -------------------
    df["target_arr_delay"]   = df["ArrDelayMinutes"].astype(float)
    df["target_late15"]      = (df["ArrDelayMinutes"] >= 15).astype(int)

    out = proc / f"flights_features_{year}.parquet"
    df.to_parquet(out, index=False)
    log.info(f"[done] wrote {out} ({len(df):,} rows, {df.shape[1]} cols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
