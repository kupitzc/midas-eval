#!/usr/bin/env python3
"""Fetch and SHA-256-pin all 6 Bucket C public datasets for DAIRA-20 Wave 5 Completion.

Downloads strictly login-free public upstream files into gitignored `data/raw/daira20/`
and writes verified SHA-256 snapshot receipts to
`docs/daira20_results/wave5_completion/bucket_c_snapshot_receipts.json`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_RECEIPT = REPO_ROOT / "docs" / "daira20_results" / "wave5_completion" / "bucket_c_snapshot_receipts.json"

BUCKET_C_SOURCES: list[dict[str, str]] = [
    {
        "domain": "Q4",
        "rel_path": "Q4_tennis/atp_matches_2022.csv",
        "url": "https://raw.githubusercontent.com/Kadantte/tennis_atp/master/atp_matches_2022.csv",
        "license": "CC-BY-NC-SA-4.0 (Sackmann ATP mirror)",
    },
    {
        "domain": "Q4",
        "rel_path": "Q4_tennis/atp_matches_2023.csv",
        "url": "https://raw.githubusercontent.com/Kadantte/tennis_atp/master/atp_matches_2023.csv",
        "license": "CC-BY-NC-SA-4.0 (Sackmann ATP mirror)",
    },
    {
        "domain": "Q4",
        "rel_path": "Q4_tennis/atp_matches_2024.csv",
        "url": "https://raw.githubusercontent.com/Kadantte/tennis_atp/master/atp_matches_2024.csv",
        "license": "CC-BY-NC-SA-4.0 (Sackmann ATP mirror)",
    },
    {
        "domain": "Q5",
        "rel_path": "Q5_support2/support2.csv",
        "url": "https://raw.githubusercontent.com/sahirbhatnagar/sail/master/manuscript/raw_data/support2.csv",
        "license": "Public Vanderbilt Biostat / UCI 880 SUPPORT2",
    },
    {
        "domain": "Q10",
        "rel_path": "Q10_pmlb/sklearn-benchmark5-data-edited.tsv.gz",
        "url": "https://raw.githubusercontent.com/rhiever/sklearn-benchmarks/master/notebooks/sklearn-benchmark5-data-edited.tsv.gz",
        "license": "MIT (Olson et al. 2017 PMLB scikit-learn benchmarks)",
    },
    {
        "domain": "U1",
        "rel_path": "U1_openreview/iclr24v2.parquet",
        "url": "https://raw.githubusercontent.com/berenslab/iclr-dataset/main/data/iclr24v2.parquet",
        "license": "Public OpenReview ICLR 2024 snapshot (berenslab/iclr-dataset)",
    },
    {
        "domain": "U5",
        "rel_path": "U5_chocolate/chocolate.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2022/2022-01-18/chocolate.csv",
        "license": "Public TidyTuesday / Flavors of Cacao",
    },
    {
        "domain": "U7",
        "rel_path": "U7_shelter/austin_intakes.csv",
        "url": "https://data.austintexas.gov/api/views/wter-evkm/rows.csv?accessType=DOWNLOAD",
        "license": "City of Austin Open Data (Public Domain)",
    },
    {
        "domain": "U7",
        "rel_path": "U7_shelter/austin_outcomes.csv",
        "url": "https://data.austintexas.gov/api/views/9t4d-g238/rows.csv?accessType=DOWNLOAD",
        "license": "City of Austin Open Data (Public Domain)",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    receipts = []
    for item in BUCKET_C_SOURCES:
        dest = RAW_ROOT / item["rel_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not dest.exists() or dest.stat().st_size == 0:
            print(f"Fetching {item['domain']} -> {item['rel_path']} ...", flush=True)
            cmd = ["curl.exe", "-fsSL", "-H", "User-Agent: midas-eval-daira20", "-o", str(dest), item["url"]]
            subprocess.run(cmd, check=True)
        else:
            print(f"Cached {item['domain']} -> {item['rel_path']} ({dest.stat().st_size:,} B)", flush=True)
        completed = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        sha = _sha256_file(dest)
        size = dest.stat().st_size
        receipts.append(
            {
                **item,
                "bytes": size,
                "sha256": sha,
                "retrieved_started_utc": started,
                "retrieved_completed_utc": completed,
            }
        )
        print(f"  OK {item['rel_path']} | {size:,} B | sha256={sha[:16]}...", flush=True)

    OUT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_RECEIPT.write_text(json.dumps({"wave": "wave5_bucket_c_fetch", "files": receipts}, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_RECEIPT}")


if __name__ == "__main__":
    main()
