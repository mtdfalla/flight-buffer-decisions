"""Give each test flight the forecast of its destination hour, and count its later flights.

The standard deviation is the Gaussian equivalent of the 80% conformal half-width. n_r is the number of flights
the same aircraft is scheduled to depart within 24 hours after arrival.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("map_to_flights")

ROTATION_WINDOW_HOURS = 24


def main() -> int:
    cfg = load_config()
    proc = get_repo_root() / cfg["paths"]["processed"]
    pred_dir = proc / "predictions"
    out_dir = ensure_dir(proc / "buffer")

    # 1) Load STPN calibrated predictions (airport-hour level).
    stpn_path = pred_dir / "stpn_test_calibrated.parquet"
    if not stpn_path.exists():
        log.error(f"Missing {stpn_path}; run 12_train_stpn.py and 14_calibrate_intervals.py first.")
        return 1
    stpn = pd.read_parquet(stpn_path)
    # Convert q80 to a Gaussian-equivalent sigma: 80% interval = ±1.2816 sigma
    stpn["q80_halfwidth"] = (stpn["hi80"] - stpn["lo80"]) / 2.0
    stpn["sigma_from_q80"] = stpn["q80_halfwidth"] / norm.ppf(0.90)  # 0.90 = (1+0.80)/2
    log.info(f"[stpn] loaded {len(stpn):,} airport-hour predictions; "
             f"median sigma={stpn['sigma_from_q80'].median():.2f} min")

    # 2) Load test flights (raw, with all metadata).
    fl_path = proc / f"flights_features_{cfg['year']}.parquet"
    if not fl_path.exists():
        log.error(f"Missing {fl_path}; run 05_build_features.py first.")
        return 1
    fl = pd.read_parquet(fl_path)
    fl = fl[(fl["Cancelled"] == 0) & (fl["Diverted"] == 0)].copy()
    fl = fl.dropna(subset=["target_arr_delay"])
    fl_test = fl[fl["month"].isin(cfg["splits"]["test_months"])].copy()
    log.info(f"[flights] {len(fl_test):,} test flights to map")

    # 3) Build the join keys.
    fl_test["arr_hour"] = pd.to_datetime(fl_test["CRSArrDateTime_UTC"], utc=True,
                                          errors="coerce").dt.floor("h")
    keep = ["FlightDate", "Reporting_Airline", "Tail_Number",
            "Flight_Number_Reporting_Airline", "Origin", "Dest",
            "CRSDepDateTime_UTC", "CRSArrDateTime_UTC", "CRSElapsedTime",
            "ActualElapsedTime", "ArrDelayMinutes", "arr_hour"]
    fl_sub = fl_test[keep].copy()
    fl_sub = fl_sub.rename(columns={"Dest": "airport"})

    # 4) Join STPN predictions onto flights.
    pred_cols = ["airport", "arr_hour", "pred_mean_delay", "sigma_from_q80",
                 "lo80", "hi80", "lo95", "hi95"]
    merged = fl_sub.merge(stpn[pred_cols], on=["airport", "arr_hour"], how="left")
    merged = merged.rename(columns={"airport": "Dest",
                                    "pred_mean_delay": "predicted_mu",
                                    "sigma_from_q80": "predicted_sigma"})

    # Drop flights without a STPN prediction (missing airport-hour cell).
    n0 = len(merged)
    merged = merged.dropna(subset=["predicted_mu", "predicted_sigma"])
    log.info(f"[merge] {n0:,} -> {len(merged):,} flights after dropping unmapped predictions")

    # 5) Compute observed buffer per flight.
    # We define observed_buffer = CRSElapsedTime - typical_actual_elapsed_time
    # where typical = 50th percentile of ActualElapsedTime per (Origin, Dest) pair.
    typical = (fl[["Origin", "Dest", "ActualElapsedTime"]]
               .dropna()
               .groupby(["Origin", "Dest"])["ActualElapsedTime"]
               .median().rename("typical_elapsed").reset_index())
    merged = merged.merge(typical, on=["Origin", "Dest"], how="left")
    merged["observed_buffer"] = merged["CRSElapsedTime"] - merged["typical_elapsed"]
    # A schedule shorter than the typical flight time counts as no buffer.
    merged["observed_buffer"] = merged["observed_buffer"].clip(lower=0)

    # 6) Compute n_r = number of downstream same-tail flights within 24h after arrival.
    log.info("[rot ] computing rotation chain length n_r per flight ...")
    fl_sorted = fl.sort_values(["Tail_Number", "CRSDepDateTime_UTC"]).reset_index(drop=True)
    fl_sorted["dep_utc"] = pd.to_datetime(fl_sorted["CRSDepDateTime_UTC"], utc=True, errors="coerce")
    # For each flight, count subsequent same-tail flights departing within 24h after arrival.
    fl_sorted["arr_utc"] = pd.to_datetime(fl_sorted["CRSArrDateTime_UTC"], utc=True, errors="coerce")
    n_r_map = {}
    grouped = fl_sorted.groupby("Tail_Number")
    for tail, g in grouped:
        deps = g["dep_utc"].values
        arrs = g["arr_utc"].values
        flight_keys = list(zip(g["FlightDate"].astype(str), g["Flight_Number_Reporting_Airline"],
                               g["Origin"], g["Dest"]))
        for i, key in enumerate(flight_keys):
            arr_i = arrs[i]
            if pd.isna(arr_i):
                n_r_map[key] = 0
                continue
            window_end = arr_i + np.timedelta64(ROTATION_WINDOW_HOURS, "h")
            count = int(((deps[i + 1:] >= arr_i) & (deps[i + 1:] <= window_end)).sum())
            n_r_map[key] = count

    merged["flight_key"] = list(zip(merged["FlightDate"].astype(str),
                                    merged["Flight_Number_Reporting_Airline"],
                                    merged["Origin"], merged["Dest"]))
    merged["n_r"] = merged["flight_key"].map(n_r_map).fillna(0).astype(int)
    merged = merged.drop(columns=["flight_key"])
    log.info(f"[rot ] n_r distribution: mean={merged['n_r'].mean():.2f} "
             f"median={merged['n_r'].median():.0f} max={merged['n_r'].max()}")

    # 7) Save.
    merged = merged.rename(columns={"ArrDelayMinutes": "true_arr_delay"})
    keep_out = ["FlightDate", "Reporting_Airline", "Tail_Number",
                "Flight_Number_Reporting_Airline", "Origin", "Dest",
                "CRSDepDateTime_UTC", "CRSArrDateTime_UTC", "CRSElapsedTime",
                "typical_elapsed", "observed_buffer",
                "predicted_mu", "predicted_sigma",
                "lo80", "hi80", "lo95", "hi95",
                "n_r", "true_arr_delay"]
    merged = merged[[c for c in keep_out if c in merged.columns]]
    target = out_dir / "flight_level_test_predictions.parquet"
    merged.to_parquet(target, index=False)
    log.info(f"[done] wrote {target} ({len(merged):,} flights, {merged.shape[1]} cols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
