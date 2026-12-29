"""Train the LightGBM flight-level models: arrival delay in minutes, and arrival at least 15 minutes late.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("lgbm")


def load_splits(modeling_dir: Path):
    meta = json.loads((modeling_dir / "feature_meta.json").read_text())
    train = pd.read_parquet(modeling_dir / "train.parquet")
    val   = pd.read_parquet(modeling_dir / "val.parquet")
    test  = pd.read_parquet(modeling_dir / "test.parquet")
    feature_cols = meta["feature_cols"]
    return train, val, test, feature_cols, meta


def train_regression(Xtr, ytr, Xv, yv) -> lgb.LGBMRegressor:
    log.info(f"[reg ] training LightGBM regression on {len(Xtr):,} rows ...")
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        max_depth=-1,
        num_leaves=127,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="regression_l1",  # MAE-aligned
        n_jobs=-1,
        random_state=42,
        verbosity=-1,
    )
    if len(Xv) > 0:
        model.fit(Xtr, ytr, eval_set=[(Xv, yv)], eval_metric="mae",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        log.warning("[reg ] empty val set; training without early stopping")
        model.fit(Xtr, ytr)
    try:
        bi = getattr(model, "best_iteration_", None)
        bs = getattr(model, "best_score_", None)
        log.info(f"[reg ] best_iteration_={bi} best_score={bs}")
    except Exception:
        log.info("[reg ] training complete")
    return model


def train_classification(Xtr, ytr, Xv, yv) -> lgb.LGBMClassifier:
    log.info(f"[clf ] training LightGBM classification on {len(Xtr):,} rows ...")
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        num_leaves=127,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary",
        is_unbalance=True,
        n_jobs=-1,
        random_state=42,
        verbosity=-1,
    )
    if len(Xv) > 0:
        model.fit(Xtr, ytr, eval_set=[(Xv, yv)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        log.warning("[clf ] empty val set; training without early stopping")
        model.fit(Xtr, ytr)
    try:
        bi = getattr(model, "best_iteration_", None)
        bs = getattr(model, "best_score_", None)
        log.info(f"[clf ] best_iteration_={bi} best_score={bs}")
    except Exception:
        log.info("[clf ] training complete")
    return model


def evaluate(name, y_true_reg, y_pred_reg, y_true_cls, y_pred_proba) -> dict:
    mae  = float(mean_absolute_error(y_true_reg, y_pred_reg))
    rmse = float(np.sqrt(mean_squared_error(y_true_reg, y_pred_reg)))
    auc  = float(roc_auc_score(y_true_cls, y_pred_proba)) if pd.Series(y_true_cls).nunique() > 1 else float("nan")
    f1   = float(f1_score(y_true_cls, (y_pred_proba >= 0.5).astype(int), zero_division=0))
    log.info(f"[eval] {name}: MAE={mae:.3f} RMSE={rmse:.3f} AUC={auc:.4f} F1={f1:.4f}")
    return {"split": name, "MAE": mae, "RMSE": rmse, "AUC": auc, "F1": f1}


def main() -> int:
    cfg = load_config()
    proc = get_repo_root() / cfg["paths"]["processed"]
    pred_dir = ensure_dir(proc / "predictions")
    model_dir = ensure_dir(proc / "models")
    out_dir = ensure_dir(get_repo_root() / cfg["paths"]["outputs"] / "baselines")

    train, val, test, feature_cols, meta = load_splits(proc / "modeling")
    log.info(f"[load] train={len(train):,} val={len(val):,} test={len(test):,} "
             f"features={len(feature_cols)}")

    Xtr = train[feature_cols].values
    Xv  = val[feature_cols].values
    Xte = test[feature_cols].values

    ytr_r = train["target_arr_delay"].values
    yv_r  = val["target_arr_delay"].values
    yte_r = test["target_arr_delay"].values
    reg = train_regression(Xtr, ytr_r, Xv, yv_r)
    reg.booster_.save_model(str(model_dir / "lgbm_regression.txt"))

    ytr_c = train["target_late15"].values.astype(int)
    yv_c  = val["target_late15"].values.astype(int)
    yte_c = test["target_late15"].values.astype(int)
    clf = train_classification(Xtr, ytr_c, Xv, yv_c)
    clf.booster_.save_model(str(model_dir / "lgbm_classification.txt"))

    metrics = []
    for split_name, df_split, X, y_r, y_c in [
        ("train", train, Xtr, ytr_r, ytr_c),
        ("val",   val,   Xv,  yv_r,  yv_c),
        ("test",  test,  Xte, yte_r, yte_c),
    ]:
        if len(df_split) == 0:
            continue
        p_r = reg.predict(X)
        p_c = clf.predict_proba(X)[:, 1]
        out = pd.DataFrame({
            "target_arr_delay": y_r,
            "target_late15": y_c,
            "pred_arr_delay": p_r,
            "pred_late15_proba": p_c,
        })
        out.to_parquet(pred_dir / f"lgbm_{split_name}.parquet", index=False)
        metrics.append(evaluate(split_name, y_r, p_r, y_c, p_c))

    (out_dir / "lgbm_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info(f"[done] saved predictions and metrics to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
