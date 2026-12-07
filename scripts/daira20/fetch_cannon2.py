#!/usr/bin/env python3
"""Fetch immutable pinned upstream datasets for DAIRA-20 Cannon 2 (Q2, Q3, Q6, U3).

Writes strictly into `.gitignore`d `data/raw/daira20/` (never committed to git) and
records exact byte sizes and SHA-256 checksums to `data/raw/daira20/cannon2_manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"

SOURCES: list[dict[str, str]] = [
    {
        "domain": "Q2",
        "rel_path": "Q2_verbagg/VerbAgg.csv",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/lme4/VerbAgg.csv",
        "pin": "git:vincentarelbundock/Rdatasets@cc03c29690889dbe83089f5206e2422db8c3f71f:csv/lme4/VerbAgg.csv",
    },
    {
        "domain": "Q3",
        "rel_path": "Q3_lichess/chess.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/d54ea404bbf7bfc786c2aada117650a7b86d327b/data/2024/2024-10-01/chess.csv",
        "pin": "git:rfordatascience/tidytuesday@d54ea404bbf7bfc786c2aada117650a7b86d327b:data/2024/2024-10-01/chess.csv",
    },
    {
        "domain": "U3",
        "rel_path": "U3_eurovision/eurovision.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/da166df8840a64349af9ddec717bdc0214a502bc/data/2022/2022-05-17/eurovision.csv",
        "pin": "git:rfordatascience/tidytuesday@da166df8840a64349af9ddec717bdc0214a502bc:data/2022/2022-05-17/eurovision.csv",
    },
    {
        "domain": "U3",
        "rel_path": "U3_eurovision/eurovision-votes.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/da166df8840a64349af9ddec717bdc0214a502bc/data/2022/2022-05-17/eurovision-votes.csv",
        "pin": "git:rfordatascience/tidytuesday@da166df8840a64349af9ddec717bdc0214a502bc:data/2022/2022-05-17/eurovision-votes.csv",
    },
    {
        "domain": "Q6",
        "rel_path": "Q6_cipriani/Cipriani_GRISELDA_2018.xlsx",
        "url": "https://data.mendeley.com/public-files/datasets/83rthbp8ys/files/8bd604c3-6b8f-4d32-a904-5e191a80b859/file_downloaded",
        "pin": "doi:10.17632/83rthbp8ys.2/file:8bd604c3-6b8f-4d32-a904-5e191a80b859/Cipriani et al_GRISELDA_Lancet 2018_Open data.xlsx",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "midas-eval-daira20-fetcher/1.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)


def main() -> None:
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for item in SOURCES:
        dest = RAW_ROOT / item["rel_path"]
        if not dest.is_file() or dest.stat().st_size == 0:
            print(f"Downloading {item['domain']} -> {item['rel_path']} ...")
            download_file(item["url"], dest)
        else:
            print(f"Cached      {item['domain']} -> {item['rel_path']}")
        size = dest.stat().st_size
        digest = sha256_file(dest)
        print(f"  OK: {size:,} bytes | SHA-256: {digest[:16]}...")
        records.append(
            {
                "domain": item["domain"],
                "rel_path": item["rel_path"],
                "url": item["url"],
                "pin": item["pin"],
                "bytes": size,
                "sha256": digest,
            }
        )

    manifest_path = RAW_ROOT / "cannon2_manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
