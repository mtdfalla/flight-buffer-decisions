"""LSTM baseline on airport-hour aggregated arrival delays.

Predicts the next-hour mean arrival delay at each airport given the previous
twelve hours of delay, traffic, weather and calendar features at that airport. No graph is used.

Train on months 1-8, val 9-10, test 11-12. Same temporal split as the tabular
baselines.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("lstm")
torch.manual_seed(42)
np.random.seed(42)

LOOKBACK = 12
EPOCHS = 30
BATCH = 256
HIDDEN = 64
LR = 1e-3


def aggregate_to_hourly(flights: pd.DataFrame, airports: list[str]) -> pd.DataFrame:
    """Build airport-hour panel: mean arrival delay, count, mean weather."""
    fl = flights.copy()
    fl["arr_hour"] = pd.to_datetime(fl["CRSArrDateTime_UTC"], utc=True, errors="coerce").dt.floor("h")
    grp = fl.groupby(["Dest", "arr_hour"]).agg(
        mean_delay=("ArrDelayMinutes", "mean"),
        count=("ArrDelayMinutes", "size"),
        mean_tmpf=("tmpf_dest", "mean"),
        mean_vsby=("vsby_dest", "mean"),
        mean_sknt=("sknt_dest", "mean"),
    ).reset_index().rename(columns={"Dest": "airport"})
    grp["hour_of_day"] = grp["arr_hour"].dt.hour
    grp["dow"] = grp["arr_hour"].dt.dayofweek
    grp["month"] = grp["arr_hour"].dt.month
    return grp


def build_sequences(panel: pd.DataFrame, airports: list[str], lookback: int):
    """Return X tensor (N, lookback, F), y tensor (N,), and (airport, target_hour) index."""
    feature_cols = ["mean_delay", "count", "mean_tmpf", "mean_vsby", "mean_sknt",
                    "hour_of_day", "dow", "month"]
    panel = panel.fillna(panel.median(numeric_only=True))
    X_list, y_list, idx_list = [], [], []
    for ap in airports:
        sub = panel[panel["airport"] == ap].sort_values("arr_hour").reset_index(drop=True)
        if len(sub) < lookback + 1:
            continue
        arr = sub[feature_cols].values.astype(np.float32)
        targ = sub["mean_delay"].values.astype(np.float32)
        hours = sub["arr_hour"].values
        for i in range(lookback, len(sub)):
            X_list.append(arr[i - lookback:i])
            y_list.append(targ[i])
            idx_list.append((ap, hours[i]))
    X = np.stack(X_list)
    y = np.array(y_list)
    return X, y, idx_list, feature_cols


def predict_batched(model, X, device, batch=512):
    """Run model.forward in chunks to limit memory use."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


class LSTMModel(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def train_lstm(Xtr, ytr, Xv, yv, in_dim, device) -> nn.Module:
    model = LSTMModel(in_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.L1Loss()
    tr_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    best_val = float("inf")
    best_state = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            p = model(xb)
            loss = loss_fn(p, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        if len(Xv) > 0:
            pv = predict_batched(model, Xv, device, batch=512)
            v_mae = mean_absolute_error(yv, pv)
            log.info(f"  ep {ep:02d}: train MAE={total/n:.3f} val MAE={v_mae:.3f}")
            if v_mae < best_val:
                best_val = v_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            log.info(f"  ep {ep:02d}: train MAE={total/n:.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def save_checkpoint(model, path):
    torch.save({"state_dict": model.state_dict()}, path)


def main() -> int:
    cfg = load_config()
    proc = get_repo_root() / cfg["paths"]["processed"]
    pred_dir = ensure_dir(proc / "predictions")
    out_dir = ensure_dir(get_repo_root() / cfg["paths"]["outputs"] / "baselines")

    src = proc / f"flights_with_weather_{cfg['year']}.parquet"
    if not src.exists():
        log.error(f"Missing {src}; run 04_merge_weather.py first.")
        return 1
    log.info(f"[read] {src}")
    fl = pd.read_parquet(src)
    fl = fl[(fl["Cancelled"] == 0) & (fl["Diverted"] == 0)].dropna(subset=["ArrDelayMinutes"])
    log.info(f"[read] {len(fl):,} usable flights")

    airports = sorted(cfg["airports"])
    log.info("[agg ] aggregating to airport-hour panel ...")
    panel = aggregate_to_hourly(fl, airports)
    panel["month"] = panel["month"].astype(int)

    train_p = panel[panel["month"].isin(cfg["splits"]["train_months"])].copy()
    val_p   = panel[panel["month"].isin(cfg["splits"]["val_months"])].copy()
    test_p  = panel[panel["month"].isin(cfg["splits"]["test_months"])].copy()
    log.info(f"[split] train cells={len(train_p):,} val={len(val_p):,} test={len(test_p):,}")

    # Standardize features using train stats.
    feature_cols = ["mean_delay", "count", "mean_tmpf", "mean_vsby", "mean_sknt",
                    "hour_of_day", "dow", "month"]
    means = train_p[feature_cols].mean()
    stds = train_p[feature_cols].std().replace(0, 1)
    for d in (train_p, val_p, test_p):
        for c in feature_cols:
            d[c] = (d[c] - means[c]) / stds[c]

    Xtr, ytr, idx_tr, _ = build_sequences(train_p, airports, LOOKBACK)
    Xv,  yv,  idx_v, _  = build_sequences(val_p, airports, LOOKBACK) if len(val_p) > 0 else (np.empty((0, LOOKBACK, len(feature_cols)), dtype=np.float32), np.empty(0, dtype=np.float32), [], None)
    Xte, yte, idx_te, _ = build_sequences(test_p, airports, LOOKBACK) if len(test_p) > 0 else (np.empty((0, LOOKBACK, len(feature_cols)), dtype=np.float32), np.empty(0, dtype=np.float32), [], None)
    log.info(f"[seq ] train={Xtr.shape}, val={Xv.shape}, test={Xte.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"[dev ] using {device}")
    model = train_lstm(Xtr, ytr, Xv, yv, Xtr.shape[2], device)
    ckpt_path = ensure_dir(proc / "models") / "lstm.pt"
    save_checkpoint(model, ckpt_path)
    log.info(f"[save] checkpoint -> {ckpt_path}")

    # Predict and de-standardize the target back to minutes.
    target_mean = means["mean_delay"]
    target_std = stds["mean_delay"]

    metrics = []
    for split_name, X, y, idx in [
        ("train", Xtr, ytr, idx_tr),
        ("val",   Xv,  yv,  idx_v),
        ("test",  Xte, yte, idx_te),
    ]:
        if len(X) == 0:
            continue
        preds = predict_batched(model, X, device, batch=512)
        # Convert to per-flight predictions: each flight inherits its dest-hour mean prediction.
        pred_min = preds * target_std + target_mean
        true_min = y * target_std + target_mean
        mae  = float(mean_absolute_error(true_min, pred_min))
        rmse = float(np.sqrt(mean_squared_error(true_min, pred_min)))
        # Binary >15min from the predicted mean.
        pred_late = (pred_min >= 15).astype(int)
        true_late = (true_min >= 15).astype(int)
        auc = float(roc_auc_score(true_late, pred_min)) if len(set(true_late)) > 1 else float("nan")
        f1 = float(f1_score(true_late, pred_late, zero_division=0))
        log.info(f"[eval] {split_name}: MAE={mae:.3f} RMSE={rmse:.3f} AUC={auc:.4f} F1={f1:.4f}")
        metrics.append({"split": split_name, "MAE": mae, "RMSE": rmse, "AUC": auc, "F1": f1})

        # Save airport-hour-level predictions for downstream merging in 13.
        out = pd.DataFrame({
            "airport":   [a for (a, _) in idx],
            "arr_hour":  [h for (_, h) in idx],
            "true_mean_delay": true_min,
            "pred_mean_delay": pred_min,
        })
        out.to_parquet(pred_dir / f"lstm_{split_name}.parquet", index=False)

    (out_dir / "lstm_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info(f"[done] saved predictions and metrics to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
