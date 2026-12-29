"""Recompute the published buffer results from results/flight_audit.parquet. Takes seconds and needs no download.

    python code/check_results.py

Recomputes the forecast policies of Table 6 and the 36 cost settings under both cost accountings, a flat addition
to every schedule, and the effect of the propagation cost. The tables are written to results/ only if every value
agrees with the expected one, otherwise the script stops with an error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy import ACCOUNTINGS, C_DELAY, C_IDLE, C_PROP, policy_row, saving_pct, sensitivity

RESULTS = HERE.parent / "results"
# "every_minute" values are those of the paper. "unused_minutes" values are those of the README.
EXPECTED = {
    "every_minute": {"stpn": (22.9, 16.0), "lstm": (22.4, 16.5), "gcn": (26.0, 16.4),
                     "positive": 33, "min": -2.6, "median": 13.7, "max": 30.2},
    "unused_minutes": {"stpn": (23.6, 21.8), "lstm": (23.1, 22.3), "gcn": (26.7, 22.6),
                       "positive": 36, "min": 1.1, "median": 19.5, "max": 33.3}}


def main() -> int:
    d = pd.read_parquet(RESULTS / "flight_audit.parquet")
    n_r = d["n_r"].to_numpy(float)
    observed = d["obs_buffer"].to_numpy(float)
    exposure = d["ArrDelay"].to_numpy(float) + observed
    sigma = json.loads((RESULTS / "forecast_sigma.json").read_text())
    table, summary, grids, prop = [], {}, {}, []
    for acc in ACCOUNTINGS:
        for m in ["stpn", "lstm", "gcn"]:
            r = policy_row(d[f"{m}_mu"].to_numpy(float), np.full(len(d), sigma[m]), observed, exposure, n_r, acc)
            table.append({"accounting": acc, "policy": m, **r})
        g = pd.DataFrame(sensitivity(d["stpn_mu"].to_numpy(float), np.full(len(d), sigma["stpn"]), observed,
                                     exposure, n_r, acc))
        grids[acc] = g
        for cp in [0, 20, 50, 80, 120]:
            r = policy_row(d["stpn_mu"].to_numpy(float), np.full(len(d), sigma["stpn"]), observed, exposure, n_r, acc,
                           c_prop=cp)
            prop.append({"accounting": acc, "c_prop": cp, **r})
        s = g["saving_pct"]
        summary[acc] = {"positive": int((s > 0).sum()), "settings": len(s), "min": s.min(), "median": s.median(),
                        "max": s.max()}
    table = pd.DataFrame(table)
    prop = pd.DataFrame(prop)
    flat = pd.DataFrame([{"accounting": acc, "added_minutes": x,
                          "saving_pct": saving_pct(observed + x, observed, exposure, C_IDLE, C_DELAY + C_PROP * n_r, acc)}
                         for acc in ACCOUNTINGS for x in range(0, 41, 5)])
    print(f"{len(d):,} flights, median scheduled buffer {np.median(observed):.1f} min\n")
    print(table.round(2).to_string(index=False), "\n")
    print(pd.DataFrame(summary).T.round(1).to_string())

    print("\nPropagation cost (EUR per minute and later flight)")
    print(prop.pivot(index="accounting", columns="c_prop", values="saving_pct").round(1).to_string())
    print("\nThe same minutes added to every schedule")
    print(flat.pivot(index="accounting", columns="added_minutes", values="saving_pct").round(1).to_string())

    ok = len(d) == 650091 and round(float(np.median(observed)), 1) == 9.0
    for r in table.itertuples():
        ok &= (round(r.median_buffer, 1), round(r.saving_pct, 1)) == EXPECTED[r.accounting][r.policy]
    for acc, s in summary.items():
        ok &= s["positive"] == EXPECTED[acc]["positive"]
        ok &= all(round(s[k], 1) == EXPECTED[acc][k] for k in ["min", "median", "max"])
    if not ok:
        print("\nA value DIFFERS from the expected one. Nothing was written.")
        return 1
    table.round(4).to_csv(RESULTS / "policies.csv", index=False)
    prop.round(4).to_csv(RESULTS / "propagation_cost.csv", index=False)
    flat.round(4).to_csv(RESULTS / "flat_addition.csv", index=False)
    for acc, g in grids.items():
        g.round(4).to_csv(RESULTS / f"sensitivity_{acc}.csv", index=False)
    print("\nAll values agree.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
