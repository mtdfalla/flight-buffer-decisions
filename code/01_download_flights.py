"""Download the monthly on-time performance files of the Bureau of Transportation Statistics (BTS).

One ZIP per month of the configured year, saved in data/raw/bts/. Files already present are skipped.
Source: https://www.transtats.bts.gov (Reporting Carrier On-Time Performance).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, get_logger, ensure_dir, get_repo_root

log = get_logger("download_bts")

# Public download address. If it changes, see the BTS on-time performance page.
BTS_DOWNLOAD_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)


def download_one(year: int, month: int, dest_dir: Path, retries: int = 3) -> Path | None:
    fname = f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
    target = dest_dir / fname
    if target.exists():
        log.info(f"[skip] {fname} already present ({target.stat().st_size/1e6:.1f} MB)")
        return target

    url = BTS_DOWNLOAD_URL.format(year=year, month=month)
    for attempt in range(1, retries + 1):
        try:
            log.info(f"[get ] {url}")
            with requests.get(url, stream=True, timeout=60) as r:
                if r.status_code != 200:
                    log.warning(f"[fail] HTTP {r.status_code} on attempt {attempt}")
                    time.sleep(5)
                    continue
                total = int(r.headers.get("content-length", 0))
                tmp = target.with_suffix(".part")
                with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                                desc=f"{year}-{month:02d}") as pbar:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                tmp.rename(target)
                log.info(f"[ok  ] {fname} -> {target.stat().st_size/1e6:.1f} MB")
                return target
        except requests.RequestException as e:
            log.warning(f"[err ] {e} (attempt {attempt}/{retries})")
            time.sleep(5)

    log.error(f"[fail] could not download {fname} after {retries} attempts")
    return None


def main() -> int:
    cfg = load_config()
    year = cfg["year"]
    months = cfg["months"]
    raw = ensure_dir(get_repo_root() / cfg["paths"]["raw"] / "bts")

    log.info(f"Downloading BTS for {year}, months {months} -> {raw}")
    failures = []
    for m in months:
        result = download_one(year, m, raw)
        if result is None:
            failures.append(m)

    if failures:
        log.error(f"FAILED months: {failures}. Re-run later or check URL availability.")
        return 1
    log.info("All months downloaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
