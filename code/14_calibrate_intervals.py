"""Split-conformal prediction intervals for the airport-hour models.

The absolute residuals of the validation months give the 80% and 95% half-widths, with the finite-sample
correction. Coverage is then measured on the test months.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("calibrate")
ALPHAS = [(0.20, "80"), (0.05, "95")]


def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile with finite-sample (n+1)/n correction."""
    n = len(residuals)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(k, n)
    return float(np.sort(residuals)[k - 1])


def evaluate_one_model(model: str, pred_dir: Path, out_dir: Path) -> dict:
    val_path = pred_dir / f"{model}_val.parquet"
    test_path = pred_dir / f"{model}_test.parquet"
    if not val_path.exists() or not test_path.exists():
        log.warning(f"[skip] {model}: missing val or test parquet")
        return {}

    v = pd.read_parquet(val_path)
    t = pd.read_parquet(test_path)
    v = v.dropna(subset=["true_mean_delay", "pred_mean_delay"])
    t = t.dropna(subset=["true_mean_delay", "pred_mean_delay"])

    residuals_val = np.abs(v["true_mean_delay"].values - v["pred_mean_delay"].values)
    log.info(f"[{model}] val n={len(v):,}, test n={len(t):,}")
    log.info(f"[{model}] val residual quantiles: 50%={np.median(residuals_val):.2f} "
             f"80%={np.quantile(residuals_val, 0.8):.2f} "
             f"95%={np.quantile(residuals_val, 0.95):.2f}")

    metrics = {"model": model}
    out_t = t.copy()
    for alpha, label in ALPHAS:
        q = conformal_quantile(residuals_val, alpha)
        lo = t["pred_mean_delay"].values - q
        hi = t["pred_mean_delay"].values + q
        covered = ((t["true_mean_delay"].values >= lo) & (t["true_mean_delay"].values <= hi))
        emp_cov = float(covered.mean())
        width = 2 * q

        metrics[f"q{label}"] = float(q)
        metrics[f"width{label}"] = float(width)
        metrics[f"target_coverage{label}"] = float(1 - alpha)
        metrics[f"empirical_coverage{label}"] = emp_cov
        metrics[f"valid{label}"] = bool(emp_cov >= (1 - alpha) - 0.01)  # tolerance 1pp

        out_t[f"lo{label}"] = lo
        out_t[f"hi{label}"] = hi
        out_t[f"covered{label}"] = covered.astype(int)
        log.info(f"[{model}] {label}% interval: q={q:.2f} width={width:.2f} "
                 f"empirical_coverage={emp_cov:.3f} target={1-alpha:.2f} "
                 f"{'VALID' if emp_cov >= (1-alpha) - 0.01 else 'UNDER-COVERED'}")

    out_t.to_parquet(pred_dir / f"{model}_test_calibrated.parquet", index=False)
    return metrics


def main() -> int:
    cfg = load_config()
    proc = get_repo_root() / cfg["paths"]["processed"]
    pred_dir = proc / "predictions"
    out_dir = ensure_dir(get_repo_root() / cfg["paths"]["outputs"] / "baselines")

    models = ["lstm", "gcn", "stpn"]
    rows = []
    for m in models:
        metrics = evaluate_one_model(m, pred_dir, out_dir)
        if metrics:
            rows.append(metrics)

    if not rows:
        log.error("No models had predictions in pred_dir")
        return 1

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "calibration_table.csv", index=False)
    log.info(f"[ok  ] wrote {out_dir / 'calibration_table.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
