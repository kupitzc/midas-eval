#!/usr/bin/env python3
"""Execute DAIRA-20 Cannon 2 (Q2, Q3, Q6, U3) against frozen pre-data contract c370ce1.

Reads strictly from `.gitignore`d `data/raw/daira20/` populated by `fetch_cannon2.py`,
executes each domain under the exact locked v1.1.1 convergence-only retry schedule
(4 chains x 1,000 tune + 1,000 draws, target_accept=0.90 -> 0.95), and checkpoints
structured results incrementally to `docs/daira20_results/cannon2_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_q2_verbagg as q2
import run_q3_lichess as q3
import run_q6_cipriani as q6
import run_u3_eurovision as u3

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_JSON = REPO_ROOT / "docs" / "daira20_results" / "cannon2_summary.json"


def _fmt4(val: float | None) -> str:
    return "None" if val is None else f"{val:.4f}"


def _git_provenance() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN", True
    else:
        return sha, dirty


def _save(payload: dict[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute DAIRA-20 Cannon 2 (Q2, Q3, Q6, U3).")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["Q2", "Q3", "Q6", "U3"],
        choices=["Q2", "Q3", "Q6", "U3"],
        help="Subset of domains to run.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_JSON,
        help="Output JSON receipt path (use a distinct path to avoid overwriting Run-1).",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Explicitly allow updating an existing output JSON file.",
    )
    args = parser.parse_args()
    out_json = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    if out_json.is_file() and not args.allow_overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing receipt {out_json}; pass --out <new_path> or --allow-overwrite."
        )

    manifest_path = RAW_ROOT / "cannon2_manifest.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    results: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}

    reg_path = REPO_ROOT / "docs" / "daira20_registry.json"
    reg_rev = json.loads(reg_path.read_text(encoding="utf-8")).get("contract_revision") if reg_path.is_file() else None
    head_sha, git_dirty = _git_provenance()

    results["meta"] = {
        "contract_commit": head_sha,
        "git_dirty": git_dirty,
        "registry_revision": reg_rev,
        "cli_args": sys.argv[1:],
        "output_path": str(out_json.relative_to(REPO_ROOT)) if out_json.is_relative_to(REPO_ROOT) else str(out_json),
        "sampler_schedule": {
            "attempt_1": {
                "chains": 4,
                "tune": 1000,
                "draws": 1000,
                "target_accept": 0.90,
                "sampler_seed": 20261207,
                "runtime_cap_sec": 600.0,
            },
            "attempt_2": {
                "chains": 4,
                "tune": 1500,
                "draws": 1000,
                "target_accept": 0.95,
                "sampler_seed": 20261208,
                "runtime_cap_sec": 900.0,
            },
            "hard_deadline_enforced": True,
        },
        "executed_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_manifest": raw_manifest,
    }
    _save(results, out_json)

    if "Q2" in args.domains:
        print("\n=== [Q2] VerbAgg IRT (20% primary + 50% secondary) ===", flush=True)
        t0 = time.perf_counter()
        raw_q2 = pd.read_csv(RAW_ROOT / "Q2_verbagg" / "VerbAgg.csv")
        res_q2_20 = q2.evaluate_q2_dataset(raw_q2, observed_fraction=0.20, split_seeds=(101, 202, 303))
        res_q2_50 = q2.evaluate_q2_dataset(raw_q2, observed_fraction=0.50, split_seeds=(101, 202, 303))
        elapsed = round(time.perf_counter() - t0, 1)
        results["Q2"] = {
            **res_q2_20,
            "secondary_50pct_observed": {
                "execution_status": res_q2_50["execution_status"],
                "vs_summary_band": res_q2_50["vs_summary_band"],
                "vs_domain_band": res_q2_50["vs_domain_band"],
                "summary_nll_mean": res_q2_50["summary_nll_mean"],
                "domain_nll_mean": res_q2_50["domain_nll_mean"],
                "midas_nll_mean": res_q2_50["midas_nll_mean"],
                "bootstrap_vs_summary": res_q2_50["bootstrap_vs_summary"],
                "bootstrap_vs_domain": res_q2_50["bootstrap_vs_domain"],
            },
            "elapsed_sec": elapsed,
        }
        _save(results, out_json)
        print(
            f"[Q2 DONE {elapsed}s] status={res_q2_20['execution_status']} | "
            f"20%: sum={_fmt4(res_q2_20['summary_nll_mean'])} dom={_fmt4(res_q2_20['domain_nll_mean'])} "
            f"midas={_fmt4(res_q2_20['midas_nll_mean'])} ({res_q2_20['vs_summary_band']} / {res_q2_20['vs_domain_band']}) | "
            f"50%: midas={_fmt4(res_q2_50['midas_nll_mean'])} vs dom={_fmt4(res_q2_50['domain_nll_mean'])}",
            flush=True,
        )

    if "Q3" in args.domains:
        print("\n=== [Q3] Lichess Open Games (chronological 70/30 info-time cutoff) ===", flush=True)
        t0 = time.perf_counter()
        raw_q3 = pd.read_csv(RAW_ROOT / "Q3_lichess" / "chess.csv")
        res_q3 = q3.evaluate_q3_dataset(
            raw_q3,
            train_fraction=0.70,
            n_temporal_blocks=20,
            deduplicate_identical_or_ts_only=True,
        )
        elapsed = round(time.perf_counter() - t0, 1)
        results["Q3"] = {**res_q3, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[Q3 DONE {elapsed}s] status={res_q3['execution_status']} | "
            f"sum={_fmt4(res_q3['summary_nll_mean'])} dom_eq={_fmt4(res_q3['domain_equal_info_nll_mean'])} "
            f"glicko_ref={_fmt4(res_q3['richer_info_glicko_nll_mean'])} midas={_fmt4(res_q3['midas_nll_mean'])} "
            f"({res_q3['vs_summary_band']} / {res_q3['vs_domain_band']})",
            flush=True,
        )

    if "Q6" in args.domains:
        print("\n=== [Q6] Cipriani 2018 Antidepressant NMA (5-fold x 3 seeds arm-completion) ===", flush=True)
        t0 = time.perf_counter()
        q6_arms_raw, xlsx_meta = q6.load_cipriani_griselda_xlsx(
            RAW_ROOT / "Q6_cipriani" / "Cipriani_GRISELDA_2018.xlsx"
        )
        res_q6 = q6.evaluate_q6_dataset(q6_arms_raw, n_folds=5, split_seeds=(101, 202, 303))
        elapsed = round(time.perf_counter() - t0, 1)
        results["Q6"] = {**res_q6, "xlsx_load_meta": xlsx_meta, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[Q6 DONE {elapsed}s] status={res_q6['execution_status']} | "
            f"sum={_fmt4(res_q6['summary_nll_mean'])} dom={_fmt4(res_q6['domain_nll_mean'])} "
            f"midas={_fmt4(res_q6['midas_nll_mean'])} ({res_q6['vs_summary_band']} / {res_q6['vs_domain_band']})",
            flush=True,
        )

    if "U3" in args.domains:
        print("\n=== [U3] Eurovision Jury vs Televote 2016-2019 (5-fold x 3 seeds whole-ballot) ===", flush=True)
        t0 = time.perf_counter()
        e3 = pd.read_csv(RAW_ROOT / "U3_eurovision" / "eurovision.csv")
        v3 = pd.read_csv(RAW_ROOT / "U3_eurovision" / "eurovision-votes.csv")
        res_u3 = u3.evaluate_u3_dataset(
            e3, v3, min_year=2016, max_year=2019, n_folds=5, split_seeds=(101, 202, 303)
        )
        elapsed = round(time.perf_counter() - t0, 1)
        results["U3"] = {**res_u3, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[U3 DONE {elapsed}s] status={res_u3['execution_status']} | "
            f"sum={_fmt4(res_u3['summary_nll_mean'])} dom={_fmt4(res_u3['domain_nll_mean'])} "
            f"midas={_fmt4(res_u3['midas_nll_mean'])} (ballot_eq={_fmt4(res_u3['ballot_eq_midas_nll_mean'])}) "
            f"({res_u3['vs_summary_band']} / {res_u3['vs_domain_band']})",
            flush=True,
        )

    print(f"\nAll requested Cannon 2 domains finished -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
