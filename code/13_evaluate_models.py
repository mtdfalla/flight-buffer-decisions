"""Accuracy of every forecasting model on each split (Tables 2 and 3).

The flight-level classifiers use the probability threshold that maximises F1 on the validation months. The
airport-hour models predict minutes, so an hour counts as late when the predicted mean is at least 15 minutes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error, precision_recall_curve,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("evaluate")


def best_threshold(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1)
    return float(thr[int(np.argmax(f1[:-1]))])


def scores(true_min, pred_min, late, score, called_late):
    two = len(np.unique(late)) > 1
    return {"MAE": mean_absolute_error(true_min, pred_min),
            "RMSE": np.sqrt(mean_squared_error(true_min, pred_min)),
            "AUC": roc_auc_score(late, score) if two else np.nan,
            "F1": f1_score(late, called_late, zero_division=0) if two else np.nan}


def main() -> int:
    cfg = load_config()
    pred = get_repo_root() / cfg["paths"]["processed"] / "predictions"
    out = ensure_dir(get_repo_root() / cfg["paths"]["outputs"] / "baselines")
    rows = []
    for model in ["xgb", "lgbm"]:
        val = pred / f"{model}_val.parquet"
        if not val.exists():
            log.warning(f"[skip] {model}: no predictions")
            continue
        v = pd.read_parquet(val)
        thr = best_threshold(v["target_late15"], v["pred_late15_proba"])
        for split in ["train", "val", "test"]:
            d = pd.read_parquet(pred / f"{model}_{split}.parquet")
            rows.append({"model": model.upper(), "scope": "flight", "split": split,
                         **scores(d["target_arr_delay"], d["pred_arr_delay"], d["target_late15"],
                                  d["pred_late15_proba"], (d["pred_late15_proba"] >= thr).astype(int)),
                         "threshold": thr})
    for model in ["lstm", "gcn", "stpn"]:
        for split in ["train", "val", "test"]:
            f = pred / f"{model}_{split}.parquet"
            if not f.exists():
                log.warning(f"[skip] {f.name}")
                continue
            d = pd.read_parquet(f)
            rows.append({"model": model.upper(), "scope": "airport-hour", "split": split,
                         **scores(d["true_mean_delay"], d["pred_mean_delay"],
                                  (d["true_mean_delay"] >= 15).astype(int), d["pred_mean_delay"],
                                  (d["pred_mean_delay"] >= 15).astype(int))})
    table = pd.DataFrame(rows)
    table.to_csv(out / "accuracy.csv", index=False)
    log.info("\n" + table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
