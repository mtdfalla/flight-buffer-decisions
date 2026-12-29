"""Figures 2, 3 and 4 of the paper: a week of forecasts at Atlanta, the buffer distributions and the cost settings.

Uses outputs/ after a full run. Without it, Figures 3 and 4 are drawn from results/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import C_DELAY, C_IDLE, C_PROP, recommended_buffer
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("figures")
BLUE, RED = "#5b8db8", "#cc6677"
plt.rcParams.update({"font.family": "serif", "font.size": 11, "savefig.dpi": 300, "savefig.bbox": "tight"})


def forecast_week(path, out):
    d = pd.read_parquet(path)
    d = d[d["airport"] == "ATL"].sort_values("arr_hour")
    d["arr_hour"] = pd.to_datetime(d["arr_hour"], utc=True)
    mid = d["arr_hour"].iloc[len(d) // 2]
    d = d[d["arr_hour"].between(mid - pd.Timedelta(days=3), mid + pd.Timedelta(days=4))]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(d["arr_hour"], d["lo80"], d["hi80"], alpha=0.25, color=BLUE, label="80% interval")
    ax.plot(d["arr_hour"], d["pred_mean_delay"], color="#1f4e79", label="STPN forecast")
    ax.plot(d["arr_hour"], d["true_mean_delay"], color=RED, linestyle="--", label="Observed")
    ax.set(xlabel="Time (UTC)", ylabel="Mean arrival delay (min)")
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(out / "figure2_forecast_week.png")
    plt.close(fig)


def buffers(observed, recommended, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for v, c, name in [(observed, BLUE, "Scheduled"), (recommended, RED, "Recommended")]:
        ax.hist(v, bins=60, range=(0, 60), alpha=0.55, color=c, edgecolor="black", linewidth=0.3,
                label=f"{name}, median {np.median(v):.1f} min")
    ax.set(xlabel="Buffer (min)", ylabel="Flights")
    ax.legend()
    fig.savefig(out / "figure3_buffers.png")
    plt.close(fig)


def cost_settings(csv, out):
    g = pd.read_csv(csv)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    lim = g["saving_pct"].abs().max()
    for ax, (cp, sub) in zip(axes, g.groupby("c_prop")):
        p = sub.pivot(index="c_idle", columns="c_delay", values="saving_pct")
        im = ax.imshow(p.values, cmap="RdYlGn", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), p.index)
        ax.set(xlabel="Primary delay (EUR/min)", title=f"Propagation {cp} EUR/min")
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.values[i, j]:.1f}", ha="center", va="center", fontsize=9)
    axes[0].set_ylabel("Idle slack (EUR/min)")
    fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02, label="Saving (%)")
    fig.savefig(out / "figure4_cost_settings.png")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    root = get_repo_root()
    out = ensure_dir(root / cfg["paths"]["outputs"] / "figures")
    full = root / cfg["paths"]["outputs"] / "buffer"
    week = root / cfg["paths"]["processed"] / "predictions" / "stpn_test_calibrated.parquet"
    if week.exists():
        forecast_week(week, out)
    if (full / "flight_audit.parquet").exists():
        d = pd.read_parquet(full / "flight_audit.parquet")
        buffers(d["obs_buffer"], d["recommended_buffer"], out)
        cost_settings(full / "sensitivity_every_minute.csv", out)
    else:
        import json
        d = pd.read_parquet(root / "results" / "flight_audit.parquet")
        sigma = json.loads((root / "results" / "forecast_sigma.json").read_text())["stpn"]
        b = recommended_buffer((d["stpn_mu"] + d["obs_buffer"]).to_numpy(float), np.full(len(d), sigma), C_IDLE,
                               C_DELAY + C_PROP * d["n_r"].to_numpy(float))
        buffers(d["obs_buffer"], b, out)
        cost_settings(root / "results" / "sensitivity_every_minute.csv", out)
    log.info(f"[done] figures in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
