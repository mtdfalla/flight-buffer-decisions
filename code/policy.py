"""Buffer rule, cost accounting and savings, shared by the audit and the result check.

Two ways to charge for slack are available.

"every_minute"  idle cost on every buffer minute. The cost-minimising service level is 1 - c_idle / c_late.
                This is the accounting behind the savings reported in the paper.
"unused_minutes" idle cost only on buffer minutes that the delay does not use, as in the expected-cost equation of
                the paper. The cost-minimising service level is c_late / (c_idle + c_late).

c_late = c_delay + c_prop * n_r, where n_r is the number of later flights of the same aircraft within 24 hours.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

C_IDLE, C_DELAY, C_PROP = 50.0, 100.0, 80.0          # EUR per minute
C_IDLE_GRID = [30, 50, 75, 100]
C_DELAY_GRID = [75, 100, 150]
C_PROP_GRID = [50, 80, 120]
ACCOUNTINGS = ("every_minute", "unused_minutes")


def service_level(c_idle, c_late, accounting):
    if accounting == "every_minute":
        tau = 1.0 - c_idle / np.maximum(c_late, 1e-9)
    elif accounting == "unused_minutes":
        tau = c_late / (c_idle + c_late)
    else:
        raise ValueError(accounting)
    return np.clip(tau, 1e-6, 1 - 1e-6)


def recommended_buffer(mean, sigma, c_idle, c_late, accounting="every_minute"):
    """Gaussian newsvendor buffer for a delay exposure with the given mean and standard deviation."""
    return np.maximum(mean + np.maximum(sigma, 1e-6) * norm.ppf(service_level(c_idle, c_late, accounting)), 0.0)


def total_cost(buffer, exposure, c_idle, c_late, accounting="every_minute"):
    """Total cost over all flights. Exposure is floored at zero, so an early arrival is never a credit."""
    z = np.maximum(exposure, 0.0)
    idle = buffer if accounting == "every_minute" else np.maximum(buffer - z, 0.0)
    return float(np.sum(c_idle * idle + c_late * np.maximum(z - buffer, 0.0)))


def saving_pct(buffer, observed, exposure, c_idle, c_late, accounting="every_minute"):
    return 100.0 * (1.0 - total_cost(buffer, exposure, c_idle, c_late, accounting)
                    / total_cost(observed, exposure, c_idle, c_late, accounting))


def policy_row(mean_delay, sigma, observed, exposure, n_r, accounting="every_minute",
               c_idle=C_IDLE, c_delay=C_DELAY, c_prop=C_PROP):
    """Median buffer and saving of one policy. A flight without a forecast keeps its scheduled buffer."""
    c_late = c_delay + c_prop * n_r
    ok = ~np.isnan(mean_delay)
    b = recommended_buffer(np.where(ok, mean_delay, 0.0) + observed, np.where(ok, sigma, 1.0),
                           c_idle, c_late, accounting)
    b = np.where(ok, b, observed)
    return {"median_buffer": float(np.median(b)),
            "saving_pct": saving_pct(b, observed, exposure, c_idle, c_late, accounting)}


def sensitivity(mean_delay, sigma, observed, exposure, n_r, accounting="every_minute"):
    rows = []
    for ci in C_IDLE_GRID:
        for cd in C_DELAY_GRID:
            for cp in C_PROP_GRID:
                r = policy_row(mean_delay, sigma, observed, exposure, n_r, accounting, ci, cd, cp)
                rows.append({"c_idle": ci, "c_delay": cd, "c_prop": cp, **r})
    return rows
