# DAIRA-20 Data-Access & Deviation Log

**Last Updated:** December 7, 2026  
**Original Pre-Registration Commit:** [`d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f`](https://github.com/kupitzc/midas-eval/commit/d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f) (December 7, 2026, 10:38:56 AM PT)

This document records verified data access, model execution, and protocol deviations for DAIRA-20 with zero retroactive relabeling. Prior analysis history outside this repository checkout and verified local logs is marked `unknown` where not directly verifiable.

---

## 1. Verified Session Chronology (December 7, 2026)

1. **10:38:56 AM PT (`d3508d0`):** Committed and pushed v1.0 `docs/PREREGISTRATION_DAIRA20.md` and `docs/daira20_registry.json` to `kupitzc/midas-eval` (`main`). Zero DAIRA-20 datasets had been downloaded into `data/raw/daira20/` at commit time.
2. **10:39 AM – 11:05 AM PT (Wave 1 Engineering Pilot):** Executed `scripts/daira20/fetch_wave1.py` and `scripts/daira20/run_wave1.py` on four domains (`Q1, U2, U4, U10`), storing raw upstream tables in `.gitignore`d `data/raw/daira20/` and writing outputs to `docs/daira20_results/wave1_summary.json` and `docs/figures/fig13_daira20_wave1_pilot.png`.
   - Performed one post-diagnostic sensitivity check on `U2` (Senior Ladies Singles single-discipline subset) after inspecting pooled 4-discipline convergence (`max_rhat = 1.1261`).
   - Fixed a presentation sorting bug (`top5_raw_wr_count` alphabetical indexing in `U10`) and figure text-box clearance in `fig13`.
3. **11:15 AM PT (Separate-Context AI-Assisted Preregistration Audit Received):** Received separate-context AI-assisted preregistration and code-contract audit identifying specification gaps in v1.0 (`d3508d0`).
4. **11:18 AM – 11:30 AM PT (Amendment v1.1 & Synthetic Contract Validation):**
   - Reclassified Wave 1 (`Q1, U2, U4, U10`) permanently as **`exploratory_pilot_accessed`** (never counted as untouched confirmatory wins).
   - Implemented four backwards-compatible engine/validation fixes in `src/midas_eval/` (`judge_bt_midas.py`, `unified_manifold.py`, `design.py`, `fast_wiener_op.py`, `wiener_fpt.py`) validated strictly on synthetic unit tests (`tests/test_wiener_op_regressions.py`, `tests/test_daira20_contracts.py`).
   - Authored Amendment v1.1 (`docs/DAIRA20_AMENDMENT_V1_1.md`), expanded 9-part registry (`docs/daira20_registry.json`), and contract validator (`scripts/daira20/validate_registry.py`).
5. **1:20 PM – 1:45 PM PT (R01 Pre-Fit Audit & D01–D05 Executable Contract Hardening):**
   - Received separate-context AI-assisted R01 pre-fit audit approving the v1.1 architecture and flagging five pre-data contract items (`D01–D05`) prior to `Q2, Q3, Q6, U3` execution.
   - Resolved immutable upstream source commit SHAs / Mendeley v2 file metadata (`Q2, Q3, Q6, U3`) strictly via metadata APIs and README dictionaries—**zero confirmatory CSV/XLSX data rows downloaded, opened, or fitted**.
   - Hardened `validate_registry.py` (strict `[0, 1]` split bounds, non-empty typed contracts, immutable source pins, runner/test paths, explicit author sign-off gate for `ready`), added backwards-compatible `target_accept` & `require_style_cols` in `judge_bt_midas.py` and `audit_entity_item_graph()` in `design.py`, narrowed `U3` primary to entry skills + Jury/Televote sharpness (omitting non-identified running order), and built four synthetic-verified pre-data runners under `scripts/daira20/`.

---

## 2. Per-Domain Data & Outcome Access Ledger

| Domain IDs | Raw Table Downloaded Locally? | Any Model Fitted / Held-Out Score Inspected? | Confirmatory Eligibility Under v1.1 | Notes |
|---|---|---|---|---|
| **`Q1, U2, U4, U10`** | **Yes** (`data/raw/daira20/` gitignored, 2026-12-07 10:39 AM PT) | **Yes** (`scripts/daira20/run_wave1.py` + `U2` Ladies sensitivity check) | **No — Permanently `exploratory_pilot_accessed`** | Results preserved verbatim in `docs/daira20_results/wave1_summary.json`; never relabeled untouched confirmatory. |
| **`Q2, Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10`** | **No** (verified absent from `data/raw/daira20/`) | **No** (zero fits, zero outcome downloads in this session; prior outside-workspace access `unknown`) | **Preserved** (subject to individual domain contract sign-off / blocker resolution) | Only public URLs/documentation metadata were checked during planning. |
| **`U1, U3, U5, U6, U7, U8, U9`** | **No** (verified absent from `data/raw/daira20/`) | **No** (zero fits, zero outcome downloads in this session; prior outside-workspace access `unknown`) | **Preserved** (subject to individual domain contract sign-off / blocker resolution) | Only public URLs/documentation metadata were checked during planning. |

---

## 3. Explicit Deviations from v1.0 (`d3508d0`) in Wave 1 Pilot

1. **`Q1` (`cavanagh_theta_nn.csv`):** Pilot used direct `WienerUQLogpOp` in a custom script rather than `human_ai_wdm.py` wrapper, included an exploratory trial-level EEG `theta × DBS` fit alongside the UQ-compressed model, and evaluated 1 seed (`101`) 5-fold CV with posterior mean point parameters instead of posterior predictive log-density (`log mean exp`).
2. **`U2` (`figure-skating-scores` + `judges.csv`):** Pilot added `BuzzFeedNews/2018-02-figure-skating-analysis/data/processed/judges.csv` to recover judge nationalities, expanded pairwise comparisons across all 4 senior disciplines simultaneously (causing disconnected components and `max_rhat = 1.1261`), and evaluated held-out panel seats rather than segment-level event holdouts.
3. **`U4` (`arabica_data_cleaned.csv`):** Pilot dichotomized `Total.Cup.Points >= 83.0` as a binary threshold and fitted a custom PyMC model with `Country + Certifier + Process + Altitude + AltMissing` rather than passing raw continuous scores to v0.1 `agent_midas.py`.
4. **`U10` (`records.csv`):** Pilot fitted a custom censored log-duration Normal model (`U10-A`) and a chronological WR-takeover 2D LKJ BT model (`U10-B`) rather than v0.1 `unified_manifold.py`; `U10-B` failed convergence (`max_rhat = 1.0509`) and exposed chronological non-stationarity.

Every deviation above is preserved openly here and directly informed the v1.1 contract schema and engine fixes.
