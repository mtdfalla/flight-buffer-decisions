"""Prepare the train, validation and test tables for the flight-level models.

Months 1 to 8 train, 9 and 10 validation, 11 and 12 test. Cancelled and diverted flights are removed,
and so are the columns known only after departure. Missing values and scaling use the training months. The
taxi-time medians come from step 05 and use the whole year.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("prepare_modeling")

# Columns known only after departure.
LEAKAGE_COLS = [
    "DepTime", "DepTime_min", "DepDelay", "DepDelayMinutes",
    "TaxiOut", "WheelsOff", "WheelsOff_min", "WheelsOn", "WheelsOn_min", "TaxiIn",
    "ArrTime", "ArrTime_min",
    "ActualElapsedTime", "AirTime",
    "Cancelled", "CancellationCode", "Diverted",
    "ArrDelay", "ArrDelayMinutes",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]
ID_COLS = [
    "FlightDate", "Tail_Number", "Flight_Number_Reporting_Airline",
    "prev_tail_dest",
    "CRSDepDateTime", "CRSArrDateTime",
    "CRSDepDateTime_UTC", "CRSArrDateTime_UTC",
    "dep_hour", "arr_hour",
]
CATEGORICAL_COLS = ["Origin", "Dest", "Reporting_Airline"]
TARGETS = ["target_arr_delay", "target_late15"]


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    proc = get_repo_root() / cfg["paths"]["processed"]
    out = ensure_dir(proc / "modeling")

    src = proc / f"flights_features_{year}.parquet"
    cent_path = proc / "graphs" / "centrality.csv"
    if not src.exists():
        log.error(f"Missing {src}; run 05_build_features.py first.")
        return 1
    if not cent_path.exists():
        log.error(f"Missing {cent_path}; run 06_build_graphs.py first.")
        return 1

    log.info(f"[read] {src}")
    df = pd.read_parquet(src)
    log.info(f"[read] {cent_path}")
    cent = pd.read_csv(cent_path)

    # --- 1. drop cancelled / diverted (target undefined) ---
    n0 = len(df)
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)].copy()
    log.info(f"[filt] dropped cancelled/diverted: {n0:,} -> {len(df):,}")

    # --- 2. drop rows with missing target ---
    df = df.dropna(subset=["target_arr_delay"])
    log.info(f"[filt] after dropping missing target: {len(df):,}")

    # --- 3. merge centrality features at Origin and Dest ---
    cent_o = cent.add_prefix("origin_").rename(columns={"origin_airport": "Origin"})
    cent_d = cent.add_prefix("dest_").rename(columns={"dest_airport": "Dest"})
    df = df.merge(cent_o, on="Origin", how="left").merge(cent_d, on="Dest", how="left")
    log.info(f"[feat] merged centrality features: {df.shape[1]} cols")

    # --- 4. label-encode categoricals ---
    cat_maps = {}
    for c in CATEGORICAL_COLS:
        if c in df.columns:
            cat = pd.Categorical(df[c])
            df[c + "_id"] = cat.codes.astype(np.int32)
            cat_maps[c] = list(cat.categories)
    log.info(f"[feat] encoded categoricals: {list(cat_maps.keys())}")

    # --- 5. drop leakage / id / raw categorical columns ---
    drop_cols = [c for c in (LEAKAGE_COLS + ID_COLS + CATEGORICAL_COLS) if c in df.columns]
    df = df.drop(columns=drop_cols)
    log.info(f"[drop] removed {len(drop_cols)} leakage/id/categorical columns")

    # --- 6. coerce all-numeric, fill remaining NaNs with column median ---
    for c in df.columns:
        if c in TARGETS or c.endswith("_id"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Persist month for temporal split (it was a feature, keep it as id too).
    if "month" not in df.columns:
        log.error("month column missing; expected from 05_build_features.py")
        return 1

    # --- 7. split by month ---
    train_months = set(cfg["splits"]["train_months"])
    val_months   = set(cfg["splits"]["val_months"])
    test_months  = set(cfg["splits"]["test_months"])

    train = df[df["month"].isin(train_months)].copy()
    val   = df[df["month"].isin(val_months)].copy()
    test  = df[df["month"].isin(test_months)].copy()
    log.info(f"[split] train={len(train):,} val={len(val):,} test={len(test):,}")

    # --- 8. fill NaNs in features using training medians ---
    feature_cols = [c for c in train.columns if c not in TARGETS]
    medians = {}
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(train[c]):
            m = train[c].median()
            medians[c] = float(m) if pd.notna(m) else 0.0
            for d in (train, val, test):
                d[c] = d[c].fillna(medians[c])
    log.info(f"[fill] filled NaNs using train medians for {len(medians)} numeric cols")

    # --- 9. standardize numeric features (fit on train, transform val/test) ---
    numeric_cols = [c for c in feature_cols
                    if not c.endswith("_id") and pd.api.types.is_numeric_dtype(train[c])
                    and c != "month"]
    scaler = StandardScaler()
    scaler.fit(train[numeric_cols].values)
    for d in (train, val, test):
        if len(d) == 0:
            continue
        d[numeric_cols] = scaler.transform(d[numeric_cols].values)
    log.info(f"[scale] standardized {len(numeric_cols)} numeric cols")

    # --- 10. save outputs ---
    train.to_parquet(out / "train.parquet", index=False)
    val.to_parquet(out / "val.parquet", index=False)
    test.to_parquet(out / "test.parquet", index=False)
    joblib.dump(scaler, out / "scaler.joblib")

    meta = {
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_id_cols": [c + "_id" for c in CATEGORICAL_COLS if c + "_id" in train.columns],
        "targets": TARGETS,
        "categorical_maps": {k: list(v) for k, v in cat_maps.items()},
        "train_months": sorted(train_months),
        "val_months":   sorted(val_months),
        "test_months":  sorted(test_months),
        "n_train": int(len(train)),
        "n_val":   int(len(val)),
        "n_test":  int(len(test)),
        "feature_medians_train": medians,
    }
    (out / "feature_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log.info(f"[done] wrote {out}/{{train,val,test}}.parquet, scaler.joblib, feature_meta.json")
    log.info(f"  features: {len(feature_cols)}  targets: {TARGETS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
