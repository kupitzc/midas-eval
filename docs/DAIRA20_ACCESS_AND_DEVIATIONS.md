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
4. **11:18 AM – 11:30 AM PT (Amendment v1.1 & Synthetic Contract Validation, `db895e3`):**
   - Reclassified Wave 1 (`Q1, U2, U4, U10`) permanently as **`exploratory_pilot_accessed`** (never counted as untouched confirmatory wins).
   - Implemented four backwards-compatible engine/validation fixes in `src/midas_eval/` (`judge_bt_midas.py`, `unified_manifold.py`, `design.py`, `fast_wiener_op.py`, `wiener_fpt.py`) validated strictly on synthetic unit tests (`tests/test_wiener_op_regressions.py`, `tests/test_daira20_contracts.py`).
   - Authored Amendment v1.1 (`docs/DAIRA20_AMENDMENT_V1_1.md`), expanded 9-part registry (`docs/daira20_registry.json`), and contract validator (`scripts/daira20/validate_registry.py`).
5. **1:20 PM – 1:43 PM PT (R01 Pre-Fit Audit & D01–D05 Executable Contract Freeze, `c370ce1`):**
   - Received separate-context AI-assisted R01 pre-fit audit approving the v1.1 architecture and flagging five pre-data contract items (`D01–D05`) prior to `Q2, Q3, Q6, U3` execution.
   - Resolved immutable upstream source commit SHAs / Mendeley v2 file metadata (`Q2, Q3, Q6, U3`) strictly via metadata APIs and README dictionaries—**zero confirmatory CSV/XLSX data rows downloaded, opened, or fitted at commit `c370ce1`**.
   - Built four synthetic-verified pre-data runners (`scripts/daira20/run_q2_verbagg.py`, `run_q3_lichess.py`, `run_q6_cipriani.py`, `run_u3_eurovision.py`) and dispatched `MIDAS-EVAL__DAIRA20__R02` to Mira at `21:43 UTC`.
6. **1:45 PM – 2:58 PM PT (Cannon 2 Run-1 Authorized Execution — based on `c370ce1`, with documented in-session executor/adapter changes):**
   - Under explicit author authorization (*"Fire cannon 2!"*) prior to Mira's R02 return, executed `scripts/daira20/fetch_cannon2.py` (downloading pinned `Q2, Q3, Q6, U3` files into gitignored `data/raw/daira20/` with SHA-256 manifest) and `scripts/daira20/execute_cannon2.py` (`21:50:41 UTC` – `22:58:48 UTC`). Exact pre-commit working-tree launch snapshot is not separately archived (in-session executor, workbook loader, and Q3 duplicate-ID adapter changes were added on top of `c370ce1` prior to launch and subsequently committed in `21eaf37`).
   - Preserved Run-1 outputs verbatim in `docs/daira20_results/cannon2_summary.json` and rendered `docs/figures/fig14_daira20_cannon2_confirmatory.png`.
   - **Real-data hygiene items surfaced on first load (logged before/during Run-1):**
     - `Q3`: `945` duplicate `game_id` rows (`429` exact duplicates + `516` duplicates differing only in numeric timestamp rounding up to ~4.9M ms / ~82 min from upstream scientific-notation export, `0` substantive outcome/player conflicts); Run-1 used `keep="first"`, upgraded in `v1.1.2` to strictly row-order-invariant higher-precision selection with an explicit `<= 1e7` ms bound.
     - `Q6`: Sheet `'DATA'` row 3 headers bound (`StudyID, Drug, No_randomised, Responders`: `794` directly reported + `292` Cipriani-imputed = `1,086` exact integer arms; `108` `*`/missing arms and `5` genuinely fractional back-calculated arms excluded & logged); Run-1's regex left `venlafaxine xr` (1 arm) and `venlafaxine ir` (1 arm) uncollapsed (`24` drugs instead of `22`), which `audit_entity_item_graph()` immediately flagged as a 2-drug disconnected component in 3/15 folds.
     - `U3`: Normalized `"The Netherlands" -> "Netherlands"` (recovering `328` Grand Final votes).
7. **2:05 PM – 3:05 PM PT (Mira R02 Return Received, `v1.1.2` Finite Repairs `R02-F01..F05`, Engine Upgrade #4, Phase 3 Spec & Local Mira-Bouncer Pre-Audit):**
   - Received Mira's R02 audit (`MIDAS-EVAL__DAIRA20__R02__FROM_MIRA__2026-12-07.md`) while `U3` Run-1 was still sampling.
   - Implemented **Engine Upgrade #4** (opt-in `use_binomial_aggregation=False` in `judge_bt_midas.py`) and closed all five finite R02 items (`R02-F01..F05`, plus `Q6` 22-drug formulation regex and pooled per-arm count $\Delta\text{lpd}$), verified strictly on **`42/42` passing synthetic tests** (`ruff` clean, `validate_registry.py` clean at `rev 1.1.2`). **Zero new empirical MCMC fits were executed during this repair cycle.**
   - Audited Run-1 against the repaired `v1.1.2` checks (read-only / baseline-only):
     - **`R02-F03` check:** `0` baseline convergence failures across all `Q2` (3/3 seeds), `Q3` (1/1), `Q6` (15/15 folds), and `U3` (15/15 folds).
     - **`R02-F04` check on real `U3`:** Applying the repaired ballot quarantine rule to the raw `2016–2019` vote table caught **2 unflagged conflicting Belarus→Russia 2019 duplicate ballots** (`0` vs `1` Jury, `0` vs `12` Televote) that Run-1's `keep="first"` had silently resolved by row order.
     - **`R02-F05` check on real `Q6`:** Fixed formulation regex collapses `venlafaxine XR/IR 75-150mg` → `venlafaxine` (`22` canonical drugs = 21 antidepressants + placebo), reducing disconnected folds from 3/15 to 1/15 (only rare 8-arm `levomilnacipran` in one fold). Note Run-1's `Q6` `VALID_CONVERGED` gate evaluated only `(mu_acc, sigma_theta, sigma_task_acc)` (pre-`R02-F02` `theta` restoration).
   - Authored strictly pre-data Phase 3 spec [`docs/DAIRA20_PHASE3_PLAN_V0_2.md`](DAIRA20_PHASE3_PLAN_V0_2.md) (zero Bucket A/B raw data downloaded or opened; GitHub Commits API metadata only for `Q8` and `U9` SHAs) and ran a fresh read-only local Mira-Bouncer pre-audit subagent before packaging R03.
8. **3:35 PM – 4:10 PM PT (Mira R03 Delta Return, Bounded `Q6` Post-Audit Rerun, and `v0.2` Pre-Data Freeze):**
   - Received Mira's R03 delta audit (`MIDAS-EVAL__DAIRA20__R03__FROM_MIRA__2026-12-07.md`), which closed `R02-F01..F04` and Engine Upgrade #4, authorized one bounded post-audit `Q6` rerun after proving arm identity across repeated `(StudyID, Drug)` rows, kept `Q2`/`Q3` Run-1 (`0` train/test `game_id` changes under `v1.1.2` timestamp tie-break) and locked `U3` `CONVERGENCE_FAILED`, and endorsed Phase 3 (`v0.2`) execution with no additional pre-execution micro-gate.
   - **Closed `R02-F05` on real `Cipriani_GRISELDA_2018.xlsx`:** All `64` repeated `(StudyID, canonical_Drug)` groups (`140` source Excel rows) had `0` identical `raw_drug` collisions and `0` differing `Weeks`/`Definition of response` conflicts (100% verified distinct randomized dose/formulation arms; runtime `arm_identity_receipt` + collision quarantine added in `run_q6_cipriani.py`).
   - **Executed bounded post-audit `Q6` rerun (`docs/daira20_results/cannon2_v1_1_2_postaudit.json`, `216.8s` — executed on `21eaf37` + uncommitted `R02-F05` `arm_identity_receipt` patch, `git_dirty=true`, frozen in the `v0.2` commit):** Under exact `22` canonical drugs, full registered `theta` gate (`max_rhat <= 1.02`, `min_ess >= 200`, `0` divergences across all 15 folds), pooled per-arm count $\Delta\text{lpd}$, and spawned hard deadlines: **`VALID_CONVERGED`**, `summary=0.6823`, `arm-based ridge NMA=0.6658`, **`MIDAS=0.6652`** (`INTERMEDIATE` vs summary `+2.51% [+1.98%, +3.06%]`, `NEAR-TIE` vs domain `+0.09% [+0.03%, +0.17%]`, secondary count $\Delta\text{lpd}=+2.22$ vs summary / $+0.40$ vs domain). Run-1 (`cannon2_summary.json`) remains preserved verbatim.
   - **Implemented & synthetically verified `midas-eval v0.2` (`c39ea1d`):** Opt-in `X_cov` binary covariate linear predictor + duration-only `include_accuracy_submodel=False` / `X_dur_cov` / `require_accuracy=False`, shared training-only `covariates.py`, all 6 Phase 3 runners (`Q7, Q8, Q9, U9, U8, U6`), `fetch_cannon3.py`, `execute_cannon3.py`, reconciled `docs/daira20_registry.json` (`rev 1.2.0`), `58/58` passing tests, and a local Mira-Bouncer `0.1.2` pre-audit (which caught and fixed `U6` DST `closed_date` exclusion `C1`, `Q8` `p_acc` 3.64 GB memory blowup `M1`, `RUNTIME_CAPPED` precedence `M2`, and `U8` `:id` pagination tie-breaker `M3`) — frozen cleanly at commit `c39ea1de67bd2a2d7aa0100916dcb379489826de` **before** downloading any Bucket A/B raw data.
9. **4:18 PM – 6:03 PM PT (Phase 3 / Cannon 3 Pre-Data Fetch & Execution on `c39ea1d`):**
   - Executed `scripts/daira20/fetch_cannon3.py` (`00:18:26 UTC – 01:28:29 UTC`), persisting immutable snapshots in `.gitignore`d `data/raw/daira20/` and writing committed SHA-256 receipts (`cannon3_snapshot_receipts.json`, `u8_snapshot_receipt.json`, `u6_snapshot_receipt.json`).
   - Executed `scripts/daira20/execute_cannon3.py` in two clean non-overlapping invocations (`--domains Q7 Q8 Q9 U9 U8`, followed by `--domains U6 --allow-overwrite` after `U6`'s 12-month Socrata stream completed) directly against frozen code commit `c39ea1de67bd2a2d7aa0100916dcb379489826de` (`git_dirty: true` in `cannon3_v02_summary.json` reflects solely the newly written snapshot receipt/summary JSON artifacts in `docs/daira20_results/`; `git diff c39ea1d -- src scripts tests docs/daira20_registry.json` was empty during execution).
   - Rendered and visually inspected `docs/figures/fig15_daira20_cannon3_v02.png` and authored consolidated 20-domain report [`docs/DAIRA20_CONSOLIDATED_RESULTS.md`](DAIRA20_CONSOLIDATED_RESULTS.md).

---

## 2. Cannon 2 Run-1 Raw File Manifest (`data/raw/daira20/`, Gitignored)

| Domain | File | Bytes | SHA-256 | Immutable Pin |
|---|---|---:|---|---|
| **`Q2`** | `Q2_verbagg/VerbAgg.csv` | `353,362` | `4d3c3a0c4497e5a87b873038996a9878136b188ec5bef3b873dcb4858c18b75b` | `git:vincentarelbundock/Rdatasets@cc03c29690889dbe83089f5206e2422db8c3f71f:csv/lme4/VerbAgg.csv` |
| **`Q3`** | `Q3_lichess/chess.csv` | `7,691,620` | `3d2b0f197462074259aca0ba2e9435cf0a74641ff34944c90f34ba476b91e4c7` | `git:rfordatascience/tidytuesday@d54ea404bbf7bfc786c2aada117650a7b86d327b:data/2024/2024-10-01/chess.csv` |
| **`Q6`** | `Q6_cipriani/Cipriani_GRISELDA_2018.xlsx` | `189,027` | `16743cadb138a9fe35561c49c6c32aee382d236a49ae5063cce5385707c00afc` | `doi:10.17632/83rthbp8ys.2/file:8bd604c3-6b8f-4d32-a904-5e191a80b859` |
| **`U3`** | `U3_eurovision/eurovision.csv` | `509,716` | `b78f5b18cc49e49134703e21540259c7b3c7ae183536da5aa29822b392d9e45c` | `git:rfordatascience/tidytuesday@da166df8840a64349af9ddec717bdc0214a502bc:data/2022/2022-05-17/eurovision.csv` |
| **`U3`** | `U3_eurovision/eurovision-votes.csv` | `2,190,402` | `2ecdabeb16cfea11962287edd37e4a3ce4fd5b17c198e175e0b0915d6eed4a0f` | `git:rfordatascience/tidytuesday@da166df8840a64349af9ddec717bdc0214a502bc:data/2022/2022-05-17/eurovision-votes.csv` |

---

## 3. Cannon 2 Run-1 Outcomes Preserved Verbatim (`cannon2_summary.json`) & Bounded `Q6` Post-Audit Rerun (`cannon2_v1_1_2_postaudit.json`)

| Domain | Execution Status (Run-1 based on `c370ce1`) | Summary NLL | Equal-Info Domain NLL | MIDAS NLL | vs Summary Band (95% CI) | vs Domain Band (95% CI) | Key Run-1 / Post-Audit Finding |
|---|---|---:|---:|---:|---|---|---|
| **`Q2`** *(20% primary)* | **`VALID_CONVERGED`** (`146.0s`) | `0.6502` | `0.5637` *(1PL Rasch)* | **`0.5589`** | **`GAIN`** (`+14.05%` `[+12.12%, +16.00%]`) | **`NEAR-TIE`** (`+0.85%` `[+0.33%, +1.38%]`) | 50%-observed secondary diagnostic hit `CONVERGENCE_FAILED` (bands `UNAVAILABLE`). Kept per Mira R03. |
| **`Q3`** *(70/30 chron)* | **`VALID_CONVERGED`** (`180.3s`) | `0.8661` | `0.6912` *(Frozen BT)* | **`0.6997`** | **`GAIN`** (`+19.22%` `[+16.56%, +21.80%]`) | **`NEAR-TIE`** (`-1.23%` `[-2.05%, -0.48%]`) | Deterministic diff confirmed `0` train/test `game_id` changes under `v1.1.2`. Richer-info Glicko ref = `0.6271`. Kept per Mira R03. |
| **`Q6`** *(Run-1, 24-node)* | **`VALID_CONVERGED`** (`128.2s`)* | `0.6823` | `0.6663` *(Ridge NMA)* | **`0.6654`** | **`INTERMEDIATE`** (`+2.47%` `[+1.95%, +3.02%]`) | **`NEAR-TIE`** (`+0.13%` `[+0.08%, +0.19%]`) | *Run-1 pre-`R02-F02` omitted `theta` from gate & left `venlafaxine XR/IR` uncollapsed (`24` drugs); preserved verbatim. |
| **`Q6`** *(Post-audit `v1.1.2`)* | **`VALID_CONVERGED`** (`216.8s`) | `0.6823` | `0.6658` *(Ridge NMA)* | **`0.6652`** | **`INTERMEDIATE`** (`+2.51%` `[+1.98%, +3.06%]`) | **`NEAR-TIE`** (`+0.09%` `[+0.03%, +0.17%]`) | Bounded post-audit rerun (`cannon2_v1_1_2_postaudit.json`): exact `22` drugs, `0` arm collisions across `64` repeated groups, full `theta` gate, pooled count $\Delta\text{lpd}=+2.22/+0.40$. |
| **`U3`** *(5f×3s Euro)* | **`CONVERGENCE_FAILED`** (`3629.8s`) | `0.5505` | `0.5395` *(Unadj BT)* | `0.5364` *(ballot-eq `0.5364`)* | **`UNAVAILABLE`** *(desc `+2.56%`)* | **`UNAVAILABLE`** *(desc `+0.58%`)* | `15/15` folds had `0` divergences but `max_rhat 1.03–1.17` / `ess_bulk 22–181` on `sigma_theta`/`kappa_judge` under global non-centered `ZeroSumNormal` across 4 disconnected yearly contests (root cause not established; locked failed per Mira R03). Also pre-`R02-F04` (`2` Belarus 2019 dup ballots). |

---

## 4. Per-Domain Data & Outcome Access Ledger

| Domain IDs | Raw Table Downloaded Locally? | Any Model Fitted / Held-Out Score Inspected? | Confirmatory Eligibility Under v1.1 / v0.2 | Notes |
|---|---|---|---|---|
| **`Q1, U2, U4, U10`** | **Yes** (`data/raw/daira20/`, 2026-12-07 10:39 AM PT) | **Yes** (`run_wave1.py` + `U2` Ladies sensitivity) | **No — Permanently `exploratory_pilot_accessed`** | Results preserved verbatim in `wave1_summary.json`; never relabeled untouched confirmatory. |
| **`Q2, Q3, Q6, U3`** | **Yes** (`data/raw/daira20/`, 2026-12-07 1:45 PM PT) | **Yes — Run-1 based on `c370ce1` + 1 bounded `Q6` post-audit rerun** | **Run-1 preserved verbatim + `Q6` post-audit rerun separated** | Run-1 in `cannon2_summary.json`; bounded `Q6` post-audit rerun in `cannon2_v1_1_2_postaudit.json`; `U3` locked `CONVERGENCE_FAILED`. |
| **`Q7, Q8, Q9, U6, U8, U9`** *(Phase 3 Bucket A/B)* | **Yes** (`data/raw/daira20/`, 2026-12-08 00:18–01:28 UTC, strictly AFTER `c39ea1d` freeze) | **Yes — Cannon 3 @ `c39ea1d`** (`execute_cannon3.py`, `cannon3_v02_summary.json`) | **Executed strictly pre-data under frozen `v0.2` commit `c39ea1d`** (`accessed_confirmatory`) | Full SHA-256 receipts in `cannon3_snapshot_receipts.json`, `u8_snapshot_receipt.json`, `u6_snapshot_receipt.json`. `Q8, Q9, U8` `VALID_CONVERGED`; `Q7, U9, U6` `CONVERGENCE_FAILED` (locked). |
| **`Q4, Q5, Q10, U1, U5, U7`** *(Bucket C)* | **No** (verified absent from `data/raw/daira20/`) | **No** (zero fits, zero downloads) | **Fixed Blocked Boundary for DAIRA-20** | Retained permanently in the fixed 20-domain denominator (`10` Tier II -> max `4/10` confirmatory eligible). |

---

## 5. Explicit Deviations from v1.0 (`d3508d0`) in Wave 1 Pilot & Cannon 2 Run-1

1. **`Q1` (`cavanagh_theta_nn.csv` — Wave 1 Pilot):** Used direct `WienerUQLogpOp` in a custom script rather than `human_ai_wdm.py` wrapper, included an exploratory trial-level EEG `theta × DBS` fit alongside the UQ-compressed model, and evaluated 1 seed (`101`) 5-fold CV with posterior mean point parameters instead of posterior predictive log-density (`log mean exp`).
2. **`U2` (`figure-skating-scores` + `judges.csv` — Wave 1 Pilot):** Added `judges.csv` to recover judge nationalities, expanded pairwise comparisons across all 4 senior disciplines simultaneously (causing disconnected components and `max_rhat = 1.1261`), and evaluated held-out panel seats rather than segment-level event holdouts.
3. **`U4` (`arabica_data_cleaned.csv` — Wave 1 Pilot):** Dichotomized `Total.Cup.Points >= 83.0` as a binary threshold and fitted a custom PyMC model with `Country + Certifier + Process + Altitude + AltMissing` rather than passing raw continuous scores to v0.1 `agent_midas.py`.
4. **`U10` (`records.csv` — Wave 1 Pilot):** Fitted a custom censored log-duration Normal model (`U10-A`) and a chronological WR-takeover 2D LKJ BT model (`U10-B`) rather than v0.1 `unified_manifold.py`; `U10-B` failed convergence (`max_rhat = 1.0509`) and exposed chronological non-stationarity.
5. **Cannon 2 Run-1 Execution Timing (`Q2, Q3, Q6, U3`):** Executed based on `c370ce1` (with documented in-session executor/adapter changes subsequently committed in `21eaf37`) under direct author authorization while Mira's R02 audit was in progress (before `R02-F01..F05` repairs landed in `v1.1.2`). All Run-1 artifacts (`cannon2_summary.json`), `Q2` 50% secondary `CONVERGENCE_FAILED`, `Q6` `24`-drug pre-`theta`-gate note, and `U3` `CONVERGENCE_FAILED` (`15/15` folds) are preserved verbatim alongside the separate bounded post-audit `Q6` rerun (`cannon2_v1_1_2_postaudit.json`).
