"""Shared utilities: config loading, paths, logging, airport coordinates."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml


def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        path = get_repo_root() / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def get_logger(name: str) -> logging.Logger:
    fmt = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, datefmt="%H:%M:%S")
    return logging.getLogger(name)


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Airport reference data
# ---------------------------------------------------------------------------
# IATA code -> (lat, lon) for the airports in our default scope.
# Public airport coordinates.
AIRPORT_COORDS: dict[str, tuple[float, float]] = {
    "ATL": (33.6407, -84.4277), "BOS": (42.3656, -71.0096), "BWI": (39.1774, -76.6684),
    "CLT": (35.2140, -80.9431), "DCA": (38.8521, -77.0377), "DEN": (39.8561, -104.6737),
    "DFW": (32.8998, -97.0403), "DTW": (42.2124, -83.3534), "EWR": (40.6895, -74.1745),
    "FLL": (26.0726, -80.1527), "HNL": (21.3187, -157.9224), "IAD": (38.9531, -77.4565),
    "IAH": (29.9844, -95.3414), "JFK": (40.6413, -73.7781), "LAS": (36.0840, -115.1537),
    "LAX": (33.9416, -118.4085), "LGA": (40.7769, -73.8740), "MCO": (28.4312, -81.3081),
    "MDW": (41.7868, -87.7522), "MEM": (35.0421, -89.9792), "MIA": (25.7959, -80.2870),
    "MSP": (44.8848, -93.2223), "ORD": (41.9742, -87.9073), "PDX": (45.5898, -122.5951),
    "PHL": (39.8729, -75.2437), "PHX": (33.4373, -112.0078), "SAN": (32.7338, -117.1933),
    "SEA": (47.4502, -122.3088), "SFO": (37.6213, -122.3790), "SLC": (40.7899, -111.9791),
    "STL": (38.7487, -90.3700), "TPA": (27.9755, -82.5332),
    "AUS": (30.1975, -97.6664), "BNA": (36.1245, -86.6782), "DAL": (32.8471, -96.8517),
    "HOU": (29.6454, -95.2789), "IND": (39.7173, -86.2944), "MCI": (39.2976, -94.7139),
    "MKE": (42.9472, -87.8966), "MSY": (29.9934, -90.2580), "OAK": (37.7126, -122.2197),
    "ONT": (34.0560, -117.6012), "PIT": (40.4915, -80.2329), "PVD": (41.7240, -71.4282),
    "RDU": (35.8801, -78.7880), "RSW": (26.5362, -81.7552), "SAT": (29.5337, -98.4698),
    "SJC": (37.3626, -121.9290), "SMF": (38.6951, -121.5908), "SNA": (33.6757, -117.8682),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two lat/lon points."""
    import math
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))
