"""Train the graph convolution (GCN) baseline on airport-hour mean arrival delay.

Two layers over the scheduled-flight graph, with no temporal model. Delay and flight count are lagged one hour.
Weather and calendar features are those of the target hour.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("gcn")
torch.manual_seed(42)
np.random.seed(42)

EPOCHS = 30
LR = 1e-3
HIDDEN = 64


def aggregate_panel(fl: pd.DataFrame) -> pd.DataFrame:
    fl = fl.copy()
    fl["arr_hour"] = pd.to_datetime(fl["CRSArrDateTime_UTC"], utc=True, errors="coerce").dt.floor("h")
    return fl.groupby(["Dest", "arr_hour"]).agg(
        mean_delay=("ArrDelayMinutes", "mean"),
        count=("ArrDelayMinutes", "size"),
        mean_tmpf=("tmpf_dest", "mean"),
        mean_vsby=("vsby_dest", "mean"),
        mean_sknt=("sknt_dest", "mean"),
    ).reset_index().rename(columns={"Dest": "airport"})


def normalize_adj(A: np.ndarray) -> np.ndarray:
    """Symmetric normalization: D^-0.5 (A + I) D^-0.5."""
    A = A + np.eye(A.shape[0])
    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5)          # every degree is at least 1, from the self-loop
    D = np.diag(d_inv_sqrt)
    return D @ A @ D


class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, A_norm):
        super().__init__()
        self.A = nn.Parameter(torch.from_numpy(A_norm.astype(np.float32)), requires_grad=False)
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, X):
        # X: (B, N, F). Apply (A @ X) per-batch using bmm.
        B, N, F = X.shape
        AX = torch.einsum("nm,bmf->bnf", self.A, X)
        h = torch.relu(self.lin1(AX))
        h = torch.einsum("nm,bmf->bnf", self.A, h)
        h = torch.relu(self.lin2(h))
        return self.head(h).squeeze(-1)


def build_hourly_tensor(panel: pd.DataFrame, airports: list[str], feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray, list]:
    """Returns X (T, N, F), y (T, N), and a list of (airport, target_hour) tuples."""
    panel = panel.fillna(panel.median(numeric_only=True))
    ap_idx = {a: i for i, a in enumerate(airports)}
    hours = sorted(panel["arr_hour"].unique())
    N = len(airports)
    F = len(feature_cols)
    X = np.zeros((len(hours), N, F), dtype=np.float32)
    y = np.full((len(hours), N), np.nan, dtype=np.float32)
    for ti, h in enumerate(hours):
        sub = panel[panel["arr_hour"] == h]
        for _, row in sub.iterrows():
            ap = row["airport"]
            if ap in ap_idx:
                X[ti, ap_idx[ap]] = [row[c] for c in feature_cols]
                y[ti, ap_idx[ap]] = row["mean_delay"]
    return X, y, hours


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

    airports = sorted(cfg["airports"])
    A_sched = np.load(proc / "graphs" / "A_sched.npy")
    A_norm = normalize_adj(A_sched)
    log.info(f"[graph] A_sched normalized, nnz={(A_norm > 0).sum()}")

    panel = aggregate_panel(fl)
    panel["month"] = panel["arr_hour"].dt.month
    panel["hour_of_day"] = panel["arr_hour"].dt.hour
    panel["dow"] = panel["arr_hour"].dt.dayofweek
    # Delay and count come from the previous hour. Weather and calendar are those of the target hour.
    panel = panel.sort_values(["airport", "arr_hour"]).reset_index(drop=True)
    panel["mean_delay_lag1"] = panel.groupby("airport")["mean_delay"].shift(1)
    panel["count_lag1"]      = panel.groupby("airport")["count"].shift(1)
    panel = panel.dropna(subset=["mean_delay_lag1"])
    feature_cols = ["mean_delay_lag1", "count_lag1", "mean_tmpf", "mean_vsby", "mean_sknt",
                    "hour_of_day", "dow", "month"]
    train_p = panel[panel["month"].isin(cfg["splits"]["train_months"])].copy()
    val_p   = panel[panel["month"].isin(cfg["splits"]["val_months"])].copy()
    test_p  = panel[panel["month"].isin(cfg["splits"]["test_months"])].copy()

    means = train_p[feature_cols].mean()
    stds = train_p[feature_cols].std().replace(0, 1)
    for d in (train_p, val_p, test_p):
        for c in feature_cols:
            d[c] = (d[c] - means[c]) / stds[c]

    Xtr, ytr, htr = build_hourly_tensor(train_p, airports, feature_cols)
    Xv, yv, hv   = build_hourly_tensor(val_p, airports, feature_cols)
    Xte, yte, hte = build_hourly_tensor(test_p, airports, feature_cols)
    log.info(f"[seq ] train={Xtr.shape}, val={Xv.shape}, test={Xte.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"[dev ] using {device}")
    model = GCN(len(feature_cols), HIDDEN, 1, A_norm).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.L1Loss(reduction="none")

    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    mask_tr = ~torch.isnan(ytr_t)
    Xv_t = torch.from_numpy(Xv).to(device) if len(Xv) > 0 else None
    yv_t = torch.from_numpy(yv).to(device) if len(yv) > 0 else None
    if yv_t is not None:
        mask_v = ~torch.isnan(yv_t)

    best_val = float("inf")
    best_state = None
    BATCH = 64
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(Xtr_t.shape[0])
        total = 0.0
        n = 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb = Xtr_t[idx]
            yb = ytr_t[idx]
            mb = mask_tr[idx]
            opt.zero_grad()
            p = model(xb)
            loss = (loss_fn(p, torch.nan_to_num(yb)) * mb.float()).sum() / mb.float().sum().clamp(min=1)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        if Xv_t is not None and len(Xv_t) > 0:
            model.eval()
            pv_list = []
            with torch.no_grad():
                for i in range(0, len(Xv_t), 512):
                    pv_list.append(model(Xv_t[i:i + 512]).cpu().numpy())
            pv = np.concatenate(pv_list) if pv_list else np.empty((0, Xv_t.shape[1]), dtype=np.float32)
            yv_np = yv_t.cpu().numpy()
            mask_np = mask_v.cpu().numpy()
            v_mae = mean_absolute_error(yv_np[mask_np], pv[mask_np])
            log.info(f"  ep {ep:02d}: train MAE={total/n:.3f} val MAE={v_mae:.3f}")
            if v_mae < best_val:
                best_val = v_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            log.info(f"  ep {ep:02d}: train MAE={total/n:.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt_path = ensure_dir(proc / "models") / "gcn.pt"
    torch.save({"state_dict": model.state_dict()}, ckpt_path)
    log.info(f"[save] checkpoint -> {ckpt_path}")

    # The target is in minutes and was not standardised.
    target_mean = 0.0
    target_std = 1.0

    metrics = []
    for split_name, X, y, hours in [
        ("train", Xtr, ytr, htr),
        ("val",   Xv,  yv,  hv),
        ("test",  Xte, yte, hte),
    ]:
        if len(X) == 0:
            continue
        model.eval()
        preds_list = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                xb = torch.from_numpy(X[i:i + 512]).to(device)
                preds_list.append(model(xb).cpu().numpy())
        preds = np.concatenate(preds_list) if preds_list else np.empty((0, X.shape[1]), dtype=np.float32)
        mask = ~np.isnan(y)
        true_min = y * target_std + target_mean
        pred_min = preds * target_std + target_mean
        # Flatten and filter.
        flat_true = true_min[mask]
        flat_pred = pred_min[mask]
        mae = float(mean_absolute_error(flat_true, flat_pred))
        rmse = float(np.sqrt(mean_squared_error(flat_true, flat_pred)))
        true_late = (flat_true >= 15).astype(int)
        auc = float(roc_auc_score(true_late, flat_pred)) if len(set(true_late)) > 1 else float("nan")
        f1 = float(f1_score(true_late, (flat_pred >= 15).astype(int), zero_division=0))
        log.info(f"[eval] {split_name}: MAE={mae:.3f} RMSE={rmse:.3f} AUC={auc:.4f} F1={f1:.4f}")
        metrics.append({"split": split_name, "MAE": mae, "RMSE": rmse, "AUC": auc, "F1": f1})

        # Save per-(airport, hour) predictions for evaluation merging.
        rows = []
        for ti, h in enumerate(hours):
            for ai, ap in enumerate(airports):
                if mask[ti, ai]:
                    rows.append((ap, h, true_min[ti, ai], pred_min[ti, ai]))
        out = pd.DataFrame(rows, columns=["airport", "arr_hour", "true_mean_delay", "pred_mean_delay"])
        out.to_parquet(pred_dir / f"gcn_{split_name}.parquet", index=False)

    (out_dir / "gcn_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info(f"[done] saved predictions and metrics to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
