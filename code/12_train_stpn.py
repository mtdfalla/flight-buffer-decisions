"""Train the spatiotemporal propagation network (STPN) on airport-hour mean arrival delay.

Twelve hours of history are passed through the geographic and scheduled-flight graphs, encoded with a residual
projection of the raw airport features, and read by temporal attention (four heads). The mean head is trained with
the L1 loss. The scale head is not trained and is kept as a diagnostic output only.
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

log = get_logger("stpn")
torch.manual_seed(42)
np.random.seed(42)

LOOKBACK = 12
EPOCHS = 30
BATCH = 32
HIDDEN = 64
ATTN_HEADS = 4
LR = 1e-3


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
    A = A + np.eye(A.shape[0])
    deg = A.sum(axis=1)
    d_inv_sqrt = np.zeros_like(deg)
    pos = deg > 0
    d_inv_sqrt[pos] = np.power(deg[pos], -0.5)
    D = np.diag(d_inv_sqrt)
    return D @ A @ D


def build_panel_tensor(panel: pd.DataFrame, airports: list, feature_cols: list):
    """Returns dense X (T, N, F) and y (T, N) over sorted unique hours."""
    panel = panel.fillna(panel.median(numeric_only=True))
    ap_idx = {a: i for i, a in enumerate(airports)}
    hours = sorted(panel["arr_hour"].unique())
    h_idx = {h: i for i, h in enumerate(hours)}
    T = len(hours)
    N = len(airports)
    F = len(feature_cols)
    X = np.zeros((T, N, F), dtype=np.float32)
    y = np.full((T, N), np.nan, dtype=np.float32)
    for _, row in panel.iterrows():
        ti = h_idx[row["arr_hour"]]
        ap = row["airport"]
        if ap in ap_idx:
            X[ti, ap_idx[ap]] = [row[c] for c in feature_cols]
            y[ti, ap_idx[ap]] = row["mean_delay"]
    return X, y, hours


def build_sequences(X: np.ndarray, y: np.ndarray, hours: list, lookback: int):
    """Slide a window of `lookback` hours; target is y[t]."""
    T, N, F = X.shape
    if T < lookback + 1:
        return (np.empty((0, lookback, N, F), dtype=np.float32),
                np.empty((0, N), dtype=np.float32),
                [])
    Xs = np.stack([X[i - lookback:i] for i in range(lookback, T)])
    ys = np.stack([y[i] for i in range(lookback, T)])
    target_hours = [hours[i] for i in range(lookback, T)]
    return Xs, ys, target_hours


class STPN(nn.Module):
    def __init__(self, in_dim, n_graphs, hidden=HIDDEN, heads=ATTN_HEADS, lookback=LOOKBACK,
                 A_list=None):
        super().__init__()
        self.lookback = lookback
        self.A = nn.ParameterList([
            nn.Parameter(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
            for A in A_list
        ])
        # Spatial encoder: takes (B*L, N, in_dim * K) → (B*L, N, hidden)
        self.spatial1 = nn.Linear(in_dim * n_graphs, hidden)
        self.spatial2 = nn.Linear(hidden, hidden)
        # Residual projection: keeps each airport's own signal beside the graph average.
        self.raw_proj = nn.Linear(in_dim, hidden)
        # Temporal attention: input (B*N, L, hidden)
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=heads,
                                          batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(hidden)
        # Output heads
        self.mu_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                     nn.Linear(hidden // 2, 1))
        self.log_sigma_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                            nn.Linear(hidden // 2, 1))

    def forward(self, X):
        # X: (B, L, N, F)
        B, L, N, F = X.shape
        # Multi-graph spatial conv per timestep.
        Xf = X.reshape(B * L, N, F)
        outs = []
        for A in self.A:
            outs.append(torch.einsum("nm,bmf->bnf", A, Xf))
        Xs = torch.cat(outs, dim=-1)  # (B*L, N, F*K)
        # Spatial encoder.
        h = torch.relu(self.spatial1(Xs))
        h = torch.relu(self.spatial2(h))           # (B*L, N, H)
        h = h.reshape(B, L, N, -1).permute(0, 2, 1, 3)  # (B, N, L, H)
        X_raw = X.permute(0, 2, 1, 3)                  # (B, N, L, F)
        X_raw_proj = self.raw_proj(X_raw)              # (B, N, L, H)
        h = h + X_raw_proj
        h_node = h.reshape(B * N, L, -1)
        # Temporal multi-head attention.
        attn_out, _ = self.attn(h_node, h_node, h_node)
        attn_out = self.norm(attn_out + h_node)
        last = attn_out[:, -1, :]                  # (B*N, H)
        last = last.reshape(B, N, -1)
        mu = self.mu_head(last).squeeze(-1)
        log_sigma = self.log_sigma_head(last).squeeze(-1).clamp(-3, 3)
        return mu, log_sigma


def predict_batched(model, X, device, batch=256):
    model.eval()
    mus, sigmas = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            mu, log_sigma = model(xb)
            mus.append(mu.cpu().numpy())
            sigmas.append(torch.exp(log_sigma).cpu().numpy())
    return (np.concatenate(mus) if mus else np.empty((0,)),
            np.concatenate(sigmas) if sigmas else np.empty((0,)))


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
    A_geo = np.load(proc / "graphs" / "A_geo.npy")
    A_sched = np.load(proc / "graphs" / "A_sched.npy")
    A_geo_n = normalize_adj(A_geo)
    A_sched_n = normalize_adj(A_sched)
    log.info(f"[graph] using A_geo + A_sched (n_graphs=2)")

    panel = aggregate_panel(fl)
    panel["month"] = panel["arr_hour"].dt.month
    panel["hour_of_day"] = panel["arr_hour"].dt.hour
    panel["dow"] = panel["arr_hour"].dt.dayofweek
    feature_cols = ["mean_delay", "count", "mean_tmpf", "mean_vsby", "mean_sknt",
                    "hour_of_day", "dow", "month"]

    train_p = panel[panel["month"].isin(cfg["splits"]["train_months"])].copy()
    val_p   = panel[panel["month"].isin(cfg["splits"]["val_months"])].copy()
    test_p  = panel[panel["month"].isin(cfg["splits"]["test_months"])].copy()

    means = train_p[feature_cols].mean()
    stds = train_p[feature_cols].std().replace(0, 1)
    target_mean = float(train_p["mean_delay"].mean())
    target_std = float(train_p["mean_delay"].std() or 1.0)
    # The target column is standardised once, together with the features.
    for d in (train_p, val_p, test_p):
        for c in feature_cols:
            d[c] = (d[c] - means[c]) / stds[c]

    Xtr_panel, ytr_panel, htr = build_panel_tensor(train_p, airports, feature_cols)
    Xv_panel,  yv_panel,  hv  = build_panel_tensor(val_p, airports, feature_cols)
    Xte_panel, yte_panel, hte = build_panel_tensor(test_p, airports, feature_cols)

    Xtr, ytr, htr_target = build_sequences(Xtr_panel, ytr_panel, htr, LOOKBACK)
    Xv,  yv,  hv_target  = build_sequences(Xv_panel,  yv_panel,  hv,  LOOKBACK)
    Xte, yte, hte_target = build_sequences(Xte_panel, yte_panel, hte, LOOKBACK)
    log.info(f"[seq ] train={Xtr.shape}, val={Xv.shape}, test={Xte.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"[dev ] using {device}")

    model = STPN(in_dim=len(feature_cols), n_graphs=2,
                 hidden=HIDDEN, heads=ATTN_HEADS, lookback=LOOKBACK,
                 A_list=[A_geo_n, A_sched_n]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    mask_tr = ~torch.isnan(ytr_t)

    best_val_mae = float("inf")
    best_state = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        n = 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb = Xtr_t[idx]
            yb = ytr_t[idx]
            mb = mask_tr[idx]
            opt.zero_grad()
            mu, log_sigma = model(xb)
            # L1 loss on the mean, as for the LSTM and GCN. Intervals come from 14_calibrate_intervals.py.
            mb_f = mb.float()
            loss = (torch.abs(mu - torch.nan_to_num(yb)) * mb_f).sum() / mb_f.sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        # Validation MAE on the mean prediction.
        if len(Xv) > 0:
            mu_v, _ = predict_batched(model, Xv, device, batch=256)
            mask_v = ~np.isnan(yv)
            true_v = yv[mask_v] * target_std + target_mean
            pred_v = mu_v[mask_v] * target_std + target_mean
            v_mae = mean_absolute_error(true_v, pred_v)
            log.info(f"  ep {ep:02d}: train L1={total/n:.4f} val MAE={v_mae:.3f}")
            if v_mae < best_val_mae:
                best_val_mae = v_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            log.info(f"  ep {ep:02d}: train L1={total/n:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = ensure_dir(proc / "models") / "stpn.pt"
    torch.save({"state_dict": model.state_dict()}, ckpt)
    log.info(f"[save] checkpoint -> {ckpt}")

    metrics = []
    for split_name, X, y, target_hours in [
        ("train", Xtr, ytr, htr_target),
        ("val",   Xv,  yv,  hv_target),
        ("test",  Xte, yte, hte_target),
    ]:
        if len(X) == 0:
            continue
        mu, sigma = predict_batched(model, X, device, batch=256)
        mask = ~np.isnan(y)
        true_min = y * target_std + target_mean
        pred_min = mu * target_std + target_mean
        pred_std = sigma * target_std

        flat_true = true_min[mask]
        flat_pred = pred_min[mask]
        mae = float(mean_absolute_error(flat_true, flat_pred))
        rmse = float(np.sqrt(mean_squared_error(flat_true, flat_pred)))
        true_late = (flat_true >= 15).astype(int)
        auc = float(roc_auc_score(true_late, flat_pred)) if len(set(true_late)) > 1 else float("nan")
        f1 = float(f1_score(true_late, (flat_pred >= 15).astype(int), zero_division=0))
        log.info(f"[eval] {split_name}: MAE={mae:.3f} RMSE={rmse:.3f} AUC={auc:.4f} F1={f1:.4f}")
        metrics.append({"split": split_name, "MAE": mae, "RMSE": rmse, "AUC": auc, "F1": f1})

        rows = []
        for ti, h in enumerate(target_hours):
            for ai, ap in enumerate(airports):
                if mask[ti, ai]:
                    rows.append((ap, h, true_min[ti, ai], pred_min[ti, ai], pred_std[ti, ai]))
        out = pd.DataFrame(rows, columns=["airport", "arr_hour",
                                          "true_mean_delay", "pred_mean_delay", "pred_std_delay"])
        out.to_parquet(pred_dir / f"stpn_{split_name}.parquet", index=False)

    (out_dir / "stpn_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info(f"[done] saved predictions and metrics to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
