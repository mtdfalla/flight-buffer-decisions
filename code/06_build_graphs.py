"""Build the airport graphs and the centrality table.

A_geo: Gaussian kernel of great-circle distance, eight nearest neighbours. A_sched: scheduled flights between
airports, row-normalised (raw counts are saved too). A_rot: same-aircraft connections, saved for reference.
Betweenness uses 1 / flights as the edge length, so busy links are short.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root, AIRPORT_COORDS, haversine_km

log = get_logger("build_graphs")


def build_A_geo(airports, sigma_km, knn):
    n = len(airports)
    D = np.zeros((n, n))
    for i, a in enumerate(airports):
        for j, b in enumerate(airports):
            if i == j:
                continue
            la, lo = AIRPORT_COORDS[a]
            lb, lob = AIRPORT_COORDS[b]
            D[i, j] = haversine_km(la, lo, lb, lob)
    A = np.exp(-(D ** 2) / (sigma_km ** 2))
    np.fill_diagonal(A, 0.0)
    if knn > 0 and knn < n - 1:
        keep = np.argsort(-A, axis=1)[:, :knn]
        mask = np.zeros_like(A, dtype=bool)
        for i in range(n):
            mask[i, keep[i]] = True
        A = np.where(mask, A, 0.0)
    A = (A + A.T) / 2
    return A


def build_A_sched(flights, airports):
    """Returns (A_norm, A_raw)."""
    idx = {a: i for i, a in enumerate(airports)}
    n = len(airports)
    A = np.zeros((n, n))
    sub = flights[flights["Origin"].isin(idx) & flights["Dest"].isin(idx)]
    counts = sub.groupby(["Origin", "Dest"]).size()
    for (o, d), c in counts.items():
        A[idx[o], idx[d]] = c
    rs = A.sum(axis=1, keepdims=True)
    A_norm = np.divide(A, rs, out=np.zeros_like(A), where=rs > 0)
    return A_norm, A


def build_A_rot(flights, airports):
    """Returns (A_norm, A_raw)."""
    idx = {a: i for i, a in enumerate(airports)}
    n = len(airports)
    A = np.zeros((n, n))
    f = (flights[flights["Origin"].isin(idx) & flights["Dest"].isin(idx)]
         .sort_values(["Tail_Number", "CRSDepDateTime"]))
    f["next_dest"] = f.groupby("Tail_Number")["Dest"].shift(-1)
    rot = f.dropna(subset=["next_dest"])
    rot = rot[rot["next_dest"].isin(idx)]
    for (a, b), c in rot.groupby(["Dest", "next_dest"]).size().items():
        A[idx[a], idx[b]] = c
    rs = A.sum(axis=1, keepdims=True)
    A_norm = np.divide(A, rs, out=np.zeros_like(A), where=rs > 0)
    return A_norm, A


def compute_centrality(A_raw, airports):
    """Betweenness on 1 / flights, PageRank and eigenvector centrality on flights."""
    n = len(airports)

    G_strength = nx.DiGraph()
    G_strength.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if A_raw[i, j] > 0:
                G_strength.add_edge(i, j, weight=float(A_raw[i, j]))

    G_distance = nx.DiGraph()
    G_distance.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if A_raw[i, j] > 0:
                G_distance.add_edge(i, j, weight=1.0 / float(A_raw[i, j]))

    bc = nx.betweenness_centrality(G_distance, weight="weight", normalized=True)
    try:
        pr = nx.pagerank(G_strength, weight="weight")
    except Exception:
        pr = nx.pagerank(G_strength)
    try:
        ev = nx.eigenvector_centrality_numpy(G_strength, weight="weight")
    except Exception:
        ev = {i: float("nan") for i in range(n)}

    return pd.DataFrame({
        "airport":     airports,
        "betweenness": [bc.get(i, 0.0) for i in range(n)],
        "pagerank":    [pr.get(i, 0.0) for i in range(n)],
        "eigenvector": [ev.get(i, float("nan")) for i in range(n)],
        "degree_in":   [G_strength.in_degree(i, weight="weight") for i in range(n)],
        "degree_out":  [G_strength.out_degree(i, weight="weight") for i in range(n)],
    })


def main():
    cfg = load_config()
    year = cfg["year"]
    proc = ensure_dir(get_repo_root() / cfg["paths"]["processed"] / "graphs")
    src = get_repo_root() / cfg["paths"]["processed"] / f"flights_features_{year}.parquet"
    if not src.exists():
        log.error(f"Missing {src}; run 05_build_features.py first.")
        return 1

    log.info(f"[read] {src}")
    fl = pd.read_parquet(src)

    airports = sorted(cfg["airports"])
    pd.DataFrame({"airport": airports}).to_csv(proc / "airport_index.csv", index=False)

    log.info("Building A_geo ...")
    A_geo = build_A_geo(airports,
                        cfg["graph"]["geo_kernel_sigma_km"],
                        cfg["graph"]["geo_knn"])
    np.save(proc / "A_geo.npy", A_geo)

    log.info("Building A_sched (raw + normalized) ...")
    A_sched_norm, A_sched_raw = build_A_sched(fl, airports)
    np.save(proc / "A_sched.npy", A_sched_norm)
    np.save(proc / "A_sched_raw.npy", A_sched_raw)

    log.info("Building A_rot (raw + normalized) ...")
    A_rot_norm, A_rot_raw = build_A_rot(fl, airports)
    np.save(proc / "A_rot.npy", A_rot_norm)
    np.save(proc / "A_rot_raw.npy", A_rot_raw)

    log.info("Computing centrality on raw scheduled-flight counts ...")
    cent = compute_centrality(A_sched_raw, airports)
    cent.to_csv(proc / "centrality.csv", index=False)

    log.info("[done] graphs written to %s", proc)
    log.info("  A_geo nnz=%d", (A_geo > 0).sum())
    log.info("  A_sched nnz=%d  total flights=%d", (A_sched_raw > 0).sum(), int(A_sched_raw.sum()))
    log.info("  A_rot nnz=%d  total rotations=%d", (A_rot_raw > 0).sum(), int(A_rot_raw.sum()))
    log.info("Top 5 by betweenness: %s",
             cent.sort_values("betweenness", ascending=False).head(5)["airport"].tolist())
    log.info("Top 5 by raw out-degree: %s",
             cent.sort_values("degree_out", ascending=False).head(5)["airport"].tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
