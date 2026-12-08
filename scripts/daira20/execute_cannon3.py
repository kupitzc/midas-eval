#!/usr/bin/env python3
"""Execute DAIRA-20 Phase 3 / Cannon 3 (`v0.2` opt-in extension batch: Q7, Q8, Q9, U9, U8, U6).

Reads strictly from `.gitignore`d `data/raw/daira20/` populated by `fetch_cannon3.py`,
executes each domain under the locked DAIRA-20 convergence-only retry schedule
(4 chains x 1,000 tune + 1,000 draws, target_accept=0.90 -> 0.95, hard wall-clock
deadlines enforced via spawned worker subprocess), and checkpoints structured results
incrementally to `docs/daira20_results/cannon3_v02_summary.json`.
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

import run_q7_ai4i as q7
import run_q8_rain as q8
import run_q9_credit as q9
import run_u6_311 as u6
import run_u8_restaurants as u8
import run_u9_compas as u9

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
RESULTS_DIR = REPO_ROOT / "docs" / "daira20_results"
OUT_JSON = RESULTS_DIR / "cannon3_v02_summary.json"
ALL_DOMAINS: tuple[str, ...] = ("Q7", "Q8", "Q9", "U9", "U8", "U6")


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
    parser = argparse.ArgumentParser(description="Execute DAIRA-20 Phase 3 / Cannon 3 (v0.2).")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(ALL_DOMAINS),
        choices=list(ALL_DOMAINS),
        help="Subset of Phase 3 domains to run.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_JSON,
        help="Output JSON receipt path (refuses overwrite without --allow-overwrite).",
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

    manifest_path = RAW_ROOT / "cannon3_manifest.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    results: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}

    reg_path = REPO_ROOT / "docs" / "daira20_registry.json"
    reg_rev = json.loads(reg_path.read_text(encoding="utf-8")).get("contract_revision") if reg_path.is_file() else None
    head_sha, git_dirty = _git_provenance()

    results["meta"] = {
        "batch_tag": "phase3_v0_2_opt_in_extension",
        "engine_version": "0.2.0",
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

    if "Q7" in args.domains:
        print("\n=== [Q7] UCI AI4I 2020 Predictive Maintenance (synthetic benchmark, 5f x 3s + UDI seq) ===", flush=True)
        t0 = time.perf_counter()
        raw_q7 = pd.read_csv(RAW_ROOT / "Q7_ai4i" / "ai4i2020.csv")
        res_q7 = q7.evaluate_q7_dataset(raw_q7, n_folds=5, split_seeds=(101, 202, 303), split_mode="stratified")
        res_q7_seq = q7.evaluate_q7_dataset(raw_q7, n_folds=5, split_seeds=(101,), split_mode="udi_sequence_blocks")
        elapsed = round(time.perf_counter() - t0, 1)
        results["Q7"] = {**res_q7, "sequence_block_sensitivity": res_q7_seq, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[Q7 DONE {elapsed}s] status={res_q7['execution_status']} | "
            f"sum={_fmt4(res_q7['summary_nll_mean'])} dom(HGBDT)={_fmt4(res_q7['domain_nll_mean'])} "
            f"l2={_fmt4(res_q7['secondary_l2_nll_mean'])} midas={_fmt4(res_q7['midas_nll_mean'])} "
            f"({res_q7['vs_summary_band']} / {res_q7['vs_domain_band']})",
            flush=True,
        )

    if "Q8" in args.domains:
        print("\n=== [Q8] Australian Rain (49 stations, chronological t*-1 day cutoff) ===", flush=True)
        t0 = time.perf_counter()
        raw_q8 = pd.read_csv(RAW_ROOT / "Q8_rain" / "weatherAUS.csv")
        res_q8 = q8.evaluate_q8_dataset(raw_q8)
        elapsed = round(time.perf_counter() - t0, 1)
        results["Q8"] = {**res_q8, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[Q8 DONE {elapsed}s] status={res_q8['execution_status']} | "
            f"sum={_fmt4(res_q8['summary_nll_mean'])} dom(HGBDT)={_fmt4(res_q8['domain_nll_mean'])} "
            f"l2={_fmt4(res_q8['secondary_l2_nll_mean'])} midas={_fmt4(res_q8['midas_nll_mean'])} "
            f"({res_q8['vs_summary_band']} / {res_q8['vs_domain_band']})",
            flush=True,
        )

    if "Q9" in args.domains:
        print("\n=== [Q9] UCI 350 Credit Default (5f x 3s within-cohort account CV) ===", flush=True)
        t0 = time.perf_counter()
        raw_q9, xls_meta = q9.load_uci350_xls(RAW_ROOT / "Q9_credit" / "default of credit card clients.xls")
        res_q9 = q9.evaluate_q9_dataset(raw_q9, n_folds=5, split_seeds=(101, 202, 303))
        elapsed = round(time.perf_counter() - t0, 1)
        results["Q9"] = {**res_q9, "xls_load_meta": xls_meta, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[Q9 DONE {elapsed}s] status={res_q9['execution_status']} | "
            f"sum={_fmt4(res_q9['summary_nll_mean'])} dom(HGBDT)={_fmt4(res_q9['domain_nll_mean'])} "
            f"l2={_fmt4(res_q9['secondary_l2_nll_mean'])} midas={_fmt4(res_q9['midas_nll_mean'])} "
            f"({res_q9['vs_summary_band']} / {res_q9['vs_domain_band']})",
            flush=True,
        )

    if "U9" in args.domains:
        print("\n=== [U9] ProPublica COMPAS Recidivism Calibration & Subgroup-Slope Audit ===", flush=True)
        t0 = time.perf_counter()
        raw_u9 = pd.read_csv(RAW_ROOT / "U9_compas" / "compas-scores-two-years.csv")
        res_u9 = u9.evaluate_u9_dataset(raw_u9, n_folds=5, split_seeds=(101, 202, 303))
        elapsed = round(time.perf_counter() - t0, 1)
        results["U9"] = {**res_u9, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[U9 DONE {elapsed}s] status={res_u9['execution_status']} | "
            f"sum={_fmt4(res_u9['summary_nll_mean'])} dom(awareL2)={_fmt4(res_u9['domain_nll_mean'])} "
            f"blindL2={_fmt4(res_u9['group_blind_nll_mean'])} midas={_fmt4(res_u9['midas_nll_mean'])} "
            f"({res_u9['vs_summary_band']} / {res_u9['vs_domain_band']})",
            flush=True,
        )

    if "U8" in args.domains:
        print("\n=== [U8] NYC DOHMH Restaurant Grading (43nn-pn8j, 2024-2025 conditional A/B/C) ===", flush=True)
        t0 = time.perf_counter()
        raw_u8 = pd.read_csv(RAW_ROOT / "U8_restaurants" / "dohmh_43nn_pn8j_2024_2025.csv", dtype={"camis": str}, low_memory=False)
        res_u8 = u8.evaluate_u8_dataset(raw_u8)
        elapsed = round(time.perf_counter() - t0, 1)
        u8_rcpt = RESULTS_DIR / "u8_snapshot_receipt.json"
        if u8_rcpt.is_file():
            res_u8["snapshot_receipt"] = json.loads(u8_rcpt.read_text(encoding="utf-8"))
        results["U8"] = {**res_u8, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[U8 DONE {elapsed}s] status={res_u8['execution_status']} | "
            f"sum={_fmt4(res_u8['summary_nll_mean'])} dom(sparseL2)={_fmt4(res_u8['domain_nll_mean'])} "
            f"midas={_fmt4(res_u8['midas_nll_mean'])} ({res_u8['vs_summary_band']} / {res_u8['vs_domain_band']})",
            flush=True,
        )

    if "U6" in args.domains:
        print("\n=== [U6] NYC 311 Administrative-Closure Duration (erm2-nwe9, 2025 1% subsample) ===", flush=True)
        t0 = time.perf_counter()
        raw_u6 = pd.read_csv(RAW_ROOT / "U6_311" / "nyc311_erm2_nwe9_2025_1pct.csv", dtype={"unique_key": str}, low_memory=False)
        u6_rcpt_path = RESULTS_DIR / "u6_snapshot_receipt.json"
        u6_rcpt = json.loads(u6_rcpt_path.read_text(encoding="utf-8")) if u6_rcpt_path.is_file() else None
        snap_utc = u6_rcpt.get("retrieved_completed_utc") if isinstance(u6_rcpt, dict) else None
        res_u6 = u6.evaluate_u6_dataset(raw_u6, snapshot_utc=snap_utc)
        elapsed = round(time.perf_counter() - t0, 1)
        if u6_rcpt is not None:
            res_u6["snapshot_receipt"] = u6_rcpt
        results["U6"] = {**res_u6, "elapsed_sec": elapsed}
        _save(results, out_json)
        print(
            f"[U6 DONE {elapsed}s] status={res_u6['execution_status']} | "
            f"sum(uncens)={_fmt4(res_u6['summary_lpd_mean'])} dom(censAFT)={_fmt4(res_u6['domain_lpd_mean'])} "
            f"midas={_fmt4(res_u6['midas_lpd_mean'])} ({res_u6['vs_summary_band']} / {res_u6['vs_domain_band']}; "
            f"0.05 sens: {res_u6['sensitivity_0_05_vs_summary_band']} / {res_u6['sensitivity_0_05_vs_domain_band']})",
            flush=True,
        )

    print(f"\nAll requested Cannon 3 domains finished -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
