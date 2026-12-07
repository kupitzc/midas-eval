"""Fetch and audit the 4 Wave 1 DAIRA-20 open datasets into gitignored data/raw/daira20/."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"

WAVE1_FILES: dict[str, dict[str, str]] = {
    "Q1_cavanagh": {
        "cavanagh_theta_nn.csv": (
            "https://raw.githubusercontent.com/hddm-devs/hddm/master/"
            "hddm/examples/cavanagh_theta_nn.csv"
        ),
    },
    "U2_skating": {
        "performances.csv": (
            "https://raw.githubusercontent.com/BuzzFeedNews/figure-skating-scores/"
            "master/data/tidy/performances.csv"
        ),
        "judged-aspects.csv": (
            "https://raw.githubusercontent.com/BuzzFeedNews/figure-skating-scores/"
            "master/data/tidy/judged-aspects.csv"
        ),
        "judge-scores.csv": (
            "https://raw.githubusercontent.com/BuzzFeedNews/figure-skating-scores/"
            "master/data/tidy/judge-scores.csv"
        ),
        "judges.csv": (
            "https://raw.githubusercontent.com/BuzzFeedNews/2018-02-figure-skating-analysis/"
            "master/data/processed/judges.csv"
        ),
        "judge-goe.csv": (
            "https://raw.githubusercontent.com/BuzzFeedNews/2018-02-figure-skating-analysis/"
            "master/data/processed/judge-goe.csv"
        ),
    },
    "U4_coffee": {
        "arabica_data_cleaned.csv": (
            "https://raw.githubusercontent.com/jldbc/coffee-quality-database/"
            "master/data/arabica_data_cleaned.csv"
        ),
    },
    "U10_mariokart": {
        "records.csv": (
            "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
            "main/data/2021/2021-05-25/records.csv"
        ),
        "drivers.csv": (
            "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
            "main/data/2021/2021-05-25/drivers.csv"
        ),
    },
}


def download_file(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "midas-eval-daira20/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            dest.write_bytes(resp.read())
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  [WARN] Failed {url}: {exc}")
        return False


def main() -> None:
    summary: dict[str, dict[str, object]] = {}
    for domain_dir, files in WAVE1_FILES.items():
        print(f"\n=== Fetching {domain_dir} ===")
        dom_info: dict[str, object] = {}
        for fname, url in files.items():
            dest = RAW_ROOT / domain_dir / fname
            ok = download_file(url, dest)
            if ok:
                df = pd.read_csv(dest, low_memory=False)
                print(
                    f"  [OK] {fname}: {len(df):,} rows x {len(df.columns)} cols | "
                    f"cols={list(df.columns[:12])}"
                )
                dom_info[fname] = {
                    "rows": len(df),
                    "cols": list(df.columns),
                    "head2": df.head(2).astype(str).to_dict(orient="records"),
                }
            else:
                dom_info[fname] = {"error": f"Failed to fetch {url}"}
        summary[domain_dir] = dom_info

    # If BuzzFeed skating tidy/ path differs, list GitHub tree for figure-skating-scores
    if any("error" in v for v in summary["U2_skating"].values()):
        print("\n=== Probing BuzzFeedNews/figure-skating-scores repo tree ===")
        api_url = (
            "https://api.github.com/repos/BuzzFeedNews/figure-skating-scores/"
            "git/trees/master?recursive=1"
        )
        req = urllib.request.Request(api_url, headers={"User-Agent": "midas-eval-daira20/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            tree = json.loads(resp.read().decode("utf-8"))
        csvs = [t["path"] for t in tree.get("tree", []) if t["path"].endswith(".csv")]
        print("  Found CSVs in BuzzFeedNews/figure-skating-scores:", csvs[:25])

    audit_path = RAW_ROOT / "wave1_schema_audit.json"
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved schema audit -> {audit_path}")


if __name__ == "__main__":
    main()
