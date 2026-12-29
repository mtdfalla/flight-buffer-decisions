"""Download hourly airport weather (METAR) from the Iowa Environmental Mesonet.

Both routine (3) and special (4) reports are requested for each configured airport.
Source: https://mesonet.agron.iastate.edu/request/download.phtml
"""
from __future__ import annotations

import gzip
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("download_weather")

MESONET_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

DEFAULT_VARS = ["tmpf", "dwpf", "relh", "drct", "sknt", "p01i", "alti", "mslp",
                "vsby", "gust", "skyc1", "skyl1", "wxcodes"]


def download_airport_year(airport: str, year: int, dest_dir: Path,
                          retries: int = 3) -> Path | None:
    target = dest_dir / f"{airport}_{year}.csv.gz"
    if target.exists():
        log.info(f"[skip] {target.name} already present")
        return target

    # Routine (3) and special (4) reports.
    params = {
        "station": airport,
        "data": ",".join(DEFAULT_VARS),
        "year1": year, "month1": 1, "day1": 1,
        "year2": year, "month2": 12, "day2": 31,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "missing": "M",
        "trace": "T",
        "report_type": [3, 4],
    }

    for attempt in range(1, retries + 1):
        try:
            log.info(f"[get ] {airport} {year} (attempt {attempt})")
            r = requests.get(MESONET_URL, params=params, timeout=180)
            if r.status_code != 200 or len(r.content) < 200:
                log.warning(f"[fail] {airport} HTTP {r.status_code} size={len(r.content)}")
                time.sleep(5)
                continue
            tmp = target.with_suffix(".part")
            with gzip.open(tmp, "wb") as f:
                f.write(r.content)
            tmp.rename(target)
            # Quick row sanity check.
            line_count = r.content.count(b"\n")
            log.info(f"[ok  ] {target.name} -> {target.stat().st_size/1e6:.2f} MB, "
                     f"~{line_count:,} rows")
            return target
        except requests.RequestException as e:
            log.warning(f"[err ] {airport}: {e}")
            time.sleep(5)

    log.error(f"[fail] could not download {airport} {year}")
    return None


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    airports = cfg["airports"]
    dest = ensure_dir(get_repo_root() / cfg["paths"]["raw"] / "weather")

    log.info(f"Downloading hourly METAR for {len(airports)} airports, year {year}")
    failures = []
    for ap in airports:
        result = download_airport_year(ap, year, dest)
        if result is None:
            failures.append(ap)
        time.sleep(1)

    if failures:
        log.error(f"FAILED airports: {failures}")
        return 1
    log.info("All airports downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
