"""Turn the forecasts into flight buffers and measure the retrospective saving (Tables 5 and 6, Figures 3 and 4).

Exposure of a flight is its signed arrival delay plus the buffer already in its schedule. The scheduled buffer is
the scheduled elapsed time minus the median actual elapsed time of the route in the training months. Every result
is reported under both cost accountings (see policy.py).

Writes outputs/buffer/: flight_audit.parquet, forecast_sigma.json, results.json and the two sensitivity tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import ACCOUNTINGS, C_DELAY, C_IDLE, C_PROP, policy_row, recommended_buffer, saving_pct, sensitivity
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("buffer_audit")
KEY = ["FlightDate", "Flight_Number_Reporting_Airline", "Origin", "Dest"]


def utc_hour(s):
    s = pd.to_datetime(s, utc=True, errors="coerce")
    return s.dt.floor("h").dt.tz_localize(None).astype("datetime64[ns]")


def load_forecast(pred_dir, name):
    d = pd.read_parquet(pred_dir / f"{name}_test_calibrated.parquet")
    d["arr_hour"] = utc_hour(d["arr_hour"])
    d["sigma"] = (d["hi80"] - d["lo80"]) / 2.0 / norm.ppf(0.90)
    return d


def expected_saving(beta, observed, mean, sigma, c_late):
    """Saving implied by the forecast distribution itself, with idle cost on every minute."""
    def late(b):
        z = (b - mean) / np.maximum(sigma, 1e-6)
        return np.maximum(sigma, 1e-6) * (norm.pdf(z) - z * norm.sf(z))
    return 100 * (1 - (C_IDLE * beta + c_late * late(beta)).sum() / (C_IDLE * observed + c_late * late(observed)).sum())


def main() -> int:
    cfg = load_config()
    root = get_repo_root()
    proc = root / cfg["paths"]["processed"]
    pred_dir = proc / "predictions"
    out = ensure_dir(root / cfg["paths"]["outputs"] / "buffer")
    train, test = cfg["splits"]["train_months"], cfg["splits"]["test_months"]
    rng = np.random.default_rng(cfg["seed"])

    fl = pd.read_parquet(proc / "buffer" / "flight_level_test_predictions.parquet")
    fl["FlightDate"] = fl["FlightDate"].astype(str)
    raw = pd.read_parquet(proc / f"flights_features_{cfg['year']}.parquet",
                          columns=KEY + ["ActualElapsedTime", "ArrDelay", "ArrDelayMinutes", "month", "Cancelled",
                                         "Diverted", "CRSArrDateTime_UTC"])
    raw = raw[(raw["Cancelled"] == 0) & (raw["Diverted"] == 0)]
    raw["FlightDate"] = raw["FlightDate"].astype(str)
    in_train = raw["month"].isin(train)

    typical = (raw[in_train].dropna(subset=["ActualElapsedTime"]).groupby(["Origin", "Dest"])["ActualElapsedTime"]
               .median().rename("typical_train").reset_index())
    signed = raw[raw["month"].isin(test)][KEY + ["ArrDelay"]].drop_duplicates(KEY)
    fl = fl.merge(signed, on=KEY, how="left").merge(typical, on=["Origin", "Dest"], how="left")
    fl["typical_train"] = fl["typical_train"].fillna(fl["typical_elapsed"])
    fl["obs_buffer"] = (fl["CRSElapsedTime"] - fl["typical_train"]).clip(lower=0)
    fl = fl.dropna(subset=["ArrDelay"]).reset_index(drop=True)
    fl["arr_hour"] = utc_hour(fl["CRSArrDateTime_UTC"])

    n_r = fl["n_r"].to_numpy(float)
    observed = fl["obs_buffer"].to_numpy(float)
    exposure = fl["ArrDelay"].to_numpy(float) + observed
    c_late = C_DELAY + C_PROP * n_r

    # Forecasts of the three airport-hour models, and the historical mean by destination and hour of day.
    policies = {"stpn": (fl["predicted_mu"].to_numpy(float), fl["predicted_sigma"].to_numpy(float))}
    for name in ["lstm", "gcn"]:
        d = load_forecast(pred_dir, name)[["airport", "arr_hour", "pred_mean_delay", "sigma"]]
        m = fl[["Dest", "arr_hour"]].merge(d.rename(columns={"airport": "Dest"}), on=["Dest", "arr_hour"], how="left")
        policies[name] = (m["pred_mean_delay"].to_numpy(float), m["sigma"].to_numpy(float))
        fl[f"{name}_mu"], fl[f"{name}_sigma"] = policies[name]
    raw["hour"] = pd.to_datetime(raw["CRSArrDateTime_UTC"], utc=True, errors="coerce").dt.hour
    past = raw[in_train].dropna(subset=["ArrDelayMinutes"])
    clim = past.groupby(["Dest", "hour"])["ArrDelayMinutes"].mean().rename("historical_mu").reset_index()
    fl["hour"] = fl["arr_hour"].dt.hour
    fl["historical_mu"] = fl.merge(clim, on=["Dest", "hour"], how="left")["historical_mu"].fillna(
        past["ArrDelayMinutes"].mean()).to_numpy(float)
    policies["historical"] = (fl["historical_mu"].to_numpy(float),
                              np.full(len(fl), np.median(policies["stpn"][1])))

    results = {"n_flights": len(fl), "median_observed_buffer": float(np.median(observed))}
    mu, sigma = policies["stpn"]
    for acc in ACCOUNTINGS:
        grid = pd.DataFrame(sensitivity(mu, sigma, observed, exposure, n_r, acc))
        grid.to_csv(out / f"sensitivity_{acc}.csv", index=False)
        s = grid["saving_pct"]
        beta = recommended_buffer(mu + observed, sigma, C_IDLE, c_late, acc)
        results[acc] = {
            "median_buffer_change": float(np.median(beta - observed)),
            "policies": {k: policy_row(m, sd, observed, exposure, n_r, acc) for k, (m, sd) in policies.items()},
            "sensitivity": {"positive": int((s > 0).sum()), "settings": len(s), "min": float(s.min()),
                            "median": float(s.median()), "max": float(s.max())}}
        if acc == "every_minute":
            fl["recommended_buffer"] = beta
            results[acc]["model_implied_saving_pct"] = float(expected_saving(beta, observed, mu + observed, sigma, c_late))

    # Buffer from the empirical distribution of the exposure residual instead of the Gaussian, at the
    # c_late / (c_idle + c_late) service level and with idle cost on every minute, as reported in the paper.
    q = np.linspace(0.5, 0.999, 500)
    resid = exposure - (mu + observed)
    b = np.maximum(mu + observed + np.interp(c_late / (C_IDLE + c_late), q, np.quantile(resid, q)), 0.0)
    results["empirical_quantile_buffer"] = {"median_buffer": float(np.median(b)),
                                            "saving_pct": saving_pct(b, observed, exposure, C_IDLE, c_late)}

    # Paired bootstrap of the airport-hour MAE gap.
    err = {}
    for name in ["stpn", "lstm", "gcn"]:
        d = load_forecast(pred_dir, name).set_index(["airport", "arr_hour"])
        err[name] = (d["pred_mean_delay"] - d["true_mean_delay"]).abs()
    common = err["stpn"].index.intersection(err["lstm"].index).intersection(err["gcn"].index)
    e = {k: v.loc[common].to_numpy() for k, v in err.items()}
    gap = {"cells": len(common), "mae": {k: float(v.mean()) for k, v in e.items()}}
    for other in ["lstm", "gcn"]:
        diff = e["stpn"] - e[other]
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        gap[f"stpn_minus_{other}"] = {"mae": float(diff.mean()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                                      "p_paired_t": float(stats.ttest_rel(e["stpn"], e[other]).pvalue)}
    results["forecast_gap"] = gap

    # Coverage of the static interval and of a trailing window of past residuals.
    d = load_forecast(pred_dir, "stpn").sort_values("arr_hour").reset_index(drop=True)
    r = (d["true_mean_delay"] - d["pred_mean_delay"]).abs()
    half = (d["hi80"] - d["lo80"]) / 2
    cover = {"static": float((r <= half).mean())}
    for w in [500, 1000, 2000]:
        cover[f"trailing_{w}"] = float((r <= r.shift(1).rolling(w, min_periods=50).quantile(0.8).fillna(half)).mean())
    results["coverage_80"] = cover

    keep = KEY + ["Reporting_Airline", "arr_hour", "n_r", "obs_buffer", "ArrDelay", "predicted_mu", "predicted_sigma",
                  "lstm_mu", "lstm_sigma", "gcn_mu", "gcn_sigma", "historical_mu", "recommended_buffer"]
    names = {"Reporting_Airline": "carrier", "Flight_Number_Reporting_Airline": "flight_number",
             "arr_hour": "arr_hour_utc", "predicted_mu": "stpn_mu", "predicted_sigma": "stpn_sigma"}
    audit = fl[keep].rename(columns=names)
    audit.to_parquet(out / "flight_audit.parquet", index=False)
    (out / "forecast_sigma.json").write_text(json.dumps(
        {m: float(audit[f"{m}_sigma"].median()) for m in ["stpn", "lstm", "gcn"]}, indent=2))
    (out / "results.json").write_text(json.dumps(results, indent=2))
    log.info("\n" + json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
