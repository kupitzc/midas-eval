"""Download and audit the public METR eval-analysis-public `runs.jsonl` dataset.

Produces a complete MIDAS integrative design-overlap report across models, suites
(e.g., HCAST, RE-Bench, SWAA), scaffolds, right-censoring, and fatal error flags
without modifying raw records.
"""

from __future__ import annotations

import sys
from pathlib import Path

from midas_eval.design import audit_design_overlap
from midas_eval.schema import fetch_metr_runs_jsonl, load_metr_runs_jsonl


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    raw_path = repo_root / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"

    print(f"Fetching/locating METR time-horizon-1-1 runs.jsonl -> {raw_path}")
    fetch_metr_runs_jsonl(raw_path, overwrite=False)

    df = load_metr_runs_jsonl(raw_path, compute_metric="tokens", drop_fatal_errors=False)
    audit = audit_design_overlap(df)

    print("\n" + audit.format_report())
    print("\n--- Model x Suite Trial Counts ---")
    print(audit.model_suite_counts.to_string())
    print("\n--- Top Scaffolds by Trial Count ---")
    print(df["scaffold"].value_counts().head(10).to_string())
    if audit.n_fatal_errors > 0:
        print("\n--- Fatal Error Sources ---")
        print(df["fatal_error_from"].dropna().value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
