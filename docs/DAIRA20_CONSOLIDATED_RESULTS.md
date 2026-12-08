# DAIRA-20 Consolidated 20-Domain Audit Results

**Date:** December 7, 2026  
**Repository:** `kupitzc/midas-eval`  
**Original Pre-Registration Commit:** [`d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f`](https://github.com/kupitzc/midas-eval/commit/d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f)  
**Pre-Data `v0.2` Freeze Commit (Cannon 3):** `c39ea1de67bd2a2d7aa0100916dcb379489826de`  
**Governing Specs & Provenance:** [`PREREGISTRATION_DAIRA20.md`](PREREGISTRATION_DAIRA20.md), [`DAIRA20_AMENDMENT_V1_1.md`](DAIRA20_AMENDMENT_V1_1.md), [`DAIRA20_PHASE3_PLAN_V0_2.md`](DAIRA20_PHASE3_PLAN_V0_2.md), [`DAIRA20_ACCESS_AND_DEVIATIONS.md`](DAIRA20_ACCESS_AND_DEVIATIONS.md), [`daira20_registry.json`](daira20_registry.json)

---

## 1. Executive Summary & Fixed 20-Domain Denominator Accounting

DAIRA-20 evaluated `midas-eval` across a fixed 20-domain roster (`Q1..Q10` Tier I domain-baseline benchmarks; `U1..U10` Tier II summary-baseline benchmarks) with strict version separation, zero retroactive relabeling, exact paired cluster / original-unit bootstraps (`seed=20261207`, `2,000` reps), and an uncompromising MCMC convergence gate (`max_rhat <= 1.02`, `min_ess_bulk >= 200`, `min_ess_tail >= 200`, `divergences == 0` over ALL required headline parameters, enforced via a finite 2-attempt convergence-only retry schedule with spawned hard wall-clock deadlines).

### Fixed 20-Domain Coverage & Execution Ledger

| Batch / Status Category | Tier I (`Q1..Q10`) | Tier II (`U1..U10`) | Total | Provenance & Eligibility |
|---|---|---|---:|---|
| **Cannon 2 (`v0.1.1` core engine)** — `VALID_CONVERGED` | `Q2, Q3, Q6`* (`3`) | `—` (`0`) | **3** | Run-1 (`cannon2_summary.json`, based on `c370ce1`); bounded `Q6` post-audit rerun (`cannon2_v1_1_2_postaudit.json`) also `VALID_CONVERGED`. |
| **Cannon 2 (`v0.1.1` core engine)** — `CONVERGENCE_FAILED` | `—` (`0`) | `U3` (`1`) | **1** | Locked `CONVERGENCE_FAILED` (bands `UNAVAILABLE / UNAVAILABLE`). |
| **Cannon 3 (`v0.2` opt-in extension)** — `VALID_CONVERGED` | `Q8, Q9` (`2`) | `U8` (`1`) | **3** | Strictly pre-data frozen at `c39ea1d` prior to Bucket A/B fetch (`cannon3_v02_summary.json`). |
| **Cannon 3 (`v0.2` opt-in extension)** — `CONVERGENCE_FAILED` | `Q7` (`1`) | `U9, U6` (`2`) | **3** | Strictly pre-data frozen at `c39ea1d`; locked `CONVERGENCE_FAILED` (bands `UNAVAILABLE / UNAVAILABLE`). |
| **Wave 1 Pilot (Permanently Quarantined)** | `Q1` (`1`) | `U2, U4, U10` (`3`) | **4** | `exploratory_pilot_accessed` (`wave1_summary.json`); permanently excluded from untouched confirmatory counts. |
| **Bucket C Fixed Blocked Boundaries** | `Q4, Q5, Q10` (`3`) | `U1, U5, U7` (`3`) | **6** | Unaccessed; permanently retained in the 20-domain denominator (`daira20_registry.json`). |
| **Total Fixed DAIRA-20 Roster** | **10** | **10** | **20** | **100% of registered domains accounted for.** |

### Mandatory Tier II Aggregate Ruling (Verbatim Disclosure)

> **The original Tier II 6/10 majority claim is not demonstrated; the frozen scope permits at most four eligible confirmations (`U3, U6, U8, U9`), with `U3` locked `CONVERGENCE_FAILED`.**

Across the fixed 10-domain Tier II roster (`U1..U10`):
- **Scope/access non-evidence (reported separately from predictive `LOSS`):** `3` permanently quarantined pilot domains (`U2, U4, U10`) + `3` fixed blocked boundaries (`U1, U5, U7`).
- **Eligible confirmatory Tier II outcomes (`4` domains: `U3, U6, U8, U9`):**
  - **`1 / 4` converged (`U8` NYC DOHMH Restaurant Grading):** `VALID_CONVERGED` -> **`INTERMEDIATE` vs Summary (`+3.71% [+2.40%, +4.97%]`)** and **`NEAR-TIE` vs Sparse L2 (`+0.10% [-0.20%, +0.42%]`)**.
  - **`3 / 4` failed strict MCMC gate (`U3, U9, U6`):** `CONVERGENCE_FAILED` -> **`UNAVAILABLE / UNAVAILABLE`**.
- **Observed confirmatory Tier II `GAIN` vs Summary count:** **`0 / 10`** (fixed denominator) / **`0 / 4`** (eligible-only secondary rate; `1 / 4` `INTERMEDIATE`, `0 / 4` predictive `LOSS`).

---

## 2. Complete 20-Domain Master Scorecard

### 2A. Confirmatory-Eligible Domains Executed Under Frozen Protocols (`10` Domains)

| ID | Tier & Batch | Status | Summary Score | Equal-Info Domain Comparator | Secondary Ref / Comparator | MIDAS Score | vs Summary Band (95% CI) | vs Domain Band (95% CI) | Boundary / Diagnostic Note |
|---|---|---|---:|---:|---:|---:|---|---|---|
| **`Q2`** | Tier I · `v0.1.1` (C2) | **`VALID_CONVERGED`** | `0.6502` | `0.5637` *(1PL Rasch)* | `50% diag: CONV_FAIL` | **`0.5589`** | **`GAIN`** (`+14.05%` `[+12.12%, +16.00%]`) | **`NEAR-TIE`** (`+0.85%` `[+0.33%, +1.38%]`) | 20% sparse matrix primary (`316` persons). |
| **`Q3`** | Tier I · `v0.1.1` (C2) | **`VALID_CONVERGED`** | `0.8661` | `0.6912` *(Frozen BT)* | `0.6271` *(Glicko ref)* | **`0.6997`** | **`GAIN`** (`+19.22%` `[+16.56%, +21.80%]`) | **`NEAR-TIE`** (`-1.23%` `[-2.05%, -0.48%]`) | Chronological 70/30 info-time cutoff; `0` train/test ID diffs in `v1.1.2`. |
| **`Q6`** | Tier I · `v0.1.1` (C2 Run-1) | **`VALID_CONVERGED`*** | `0.6823` | `0.6663` *(Ridge NMA)* | `—` | **`0.6654`** | **`INTERMEDIATE`** (`+2.47%` `[+1.95%, +3.02%]`) | **`NEAR-TIE`** (`+0.13%` `[+0.08%, +0.19%]`) | *Run-1 preserved verbatim (`24`-node pre-`theta`-gate). |
| **`Q6`** | Tier I · `v1.1.2` *(Post-audit)* | **`VALID_CONVERGED`** | `0.6823` | `0.6658` *(Ridge NMA)* | `Δlpd=+2.22 / +0.40` | **`0.6652`** | **`INTERMEDIATE`** (`+2.51%` `[+1.98%, +3.06%]`) | **`NEAR-TIE`** (`+0.09%` `[+0.03%, +0.17%]`) | Bounded post-audit rerun (`22` canonical drugs, `0` collisions, full `theta` gate). |
| **`Q7`** | Tier I · `v0.2` (C3) | **`CONVERGENCE_FAILED`** | `0.1473` | `0.0487` *(HistGBDT)* | `0.0964` *(L2)* | `0.0964` *(desc.)* | **`UNAVAILABLE`** *(desc `+34.60%`)* | **`UNAVAILABLE`** *(desc `-97.98%`)* | Synthetic Matzka 2020; `4/15` folds passed (`M=3` funnel, up to `131` div); UDI seq sens also `CONVERGENCE_FAILED`. |
| **`Q8`** | Tier I · `v0.2` (C3) | **`VALID_CONVERGED`** | `0.5143` | `0.3434` *(HistGBDT)* | `0.3672` *(L2)* | **`0.3672`** | **`GAIN`** (`+28.60%` `[+27.08%, +30.08%]`) | **`LOSS`** (`-6.92%` `[-8.21%, -5.75%]`) | Seen-station chronological `t*-1d` (`109.4k → 32.8k`, `rhat=1.0158, div=0` in `261s`). |
| **`Q9`** | Tier I · `v0.2` (C3) | **`VALID_CONVERGED`** | `0.5122` | `0.4283` *(HistGBDT)* | `0.4548` *(L2)* | **`0.4551`** | **`GAIN`** (`+11.15%` `[+10.35%, +11.96%]`) | **`LOSS`** (`-6.24%` `[-6.91%, -5.62%]`) | Within-cohort 2005 Taiwanese accounts (`15/15` folds passed Attempt 1, `max_rhat=1.0184, div=0`). |
| **`U3`** | Tier II · `v0.1.1` (C2) | **`CONVERGENCE_FAILED`** | `0.5505` | `0.5395` *(Unadj BT)* | `0.5364` *(ballot-eq)* | `0.5364` *(desc.)* | **`UNAVAILABLE`** *(desc `+2.56%`)* | **`UNAVAILABLE`** *(desc `+0.58%`)* | `0/15` folds passed (`max_rhat 1.03–1.17`, `0` div; root cause not established; locked failed). |
| **`U9`** | Tier II · `v0.2` (C3) | **`CONVERGENCE_FAILED`** | `0.6207` | `0.6005` *(Aware L2)* | `0.5998` *(Blind L2)* | `0.5996` *(desc.)* | **`UNAVAILABLE`** *(desc `+3.40%`)* | **`UNAVAILABLE`** *(desc `+0.15%`)* | Predictive calibration audit only; `1/15` folds passed (`M=6` race w/ `n=11, 31` tiny strata, up to `211` div). |
| **`U8`** | Tier II · `v0.2` (C3) | **`VALID_CONVERGED`** | `0.2583` | `0.2490` *(Sparse L2)* | `ECE=0.0066` | **`0.2487`** | **`INTERMEDIATE`** (`+3.71%` `[+2.40%, +4.97%]`) | **`NEAR-TIE`** (`+0.10%` `[-0.20%, +0.42%]`) | Retrospective active-at-snapshot conditional A/B/C (`24,708` insp, `18,038` CAMIS; Attempt 2 `rhat=1.0153, div=0`). |
| **`U6`** | Tier II · `v0.2` (C3) | **`CONVERGENCE_FAILED`** | `-4.3607` *(lpd)* | `-3.7590` *(Cens AFT)* | `0.05 sens: UNAVAIL` | `-3.7442` *(desc.)* | **`UNAVAILABLE`** *(desc `+0.6165` nats)* | **`UNAVAILABLE`** *(desc `+0.0148` nats)* | Admin. closure duration (`29,833 → 6,348`, `877` train re-censored); Attempt 2 `rhat=1.0074, ESS=405`, failed strictly on `2` div (`>0`). |

*(Score units: Binary NLL — lower is better — for all domains except `U6`, which uses exact right-censored LogNormal log predictive density in nats/request — higher is better — with descriptive study convention margins `0.02` primary / `0.05` sensitivity nats.)*

### 2B. Permanently Quarantined Pilot (`4`) & Fixed Blocked Boundaries (`6`)

| ID | Tier | Status | Summary |
|---|---|---|---|
| **`Q1`** | Tier I | `exploratory_pilot_accessed` | Wave 1 pilot (`wave1_summary.json`); Cavanagh EEG/DBS Wiener DDM pilot — permanently non-confirmatory. |
| **`U2`** | Tier II | `exploratory_pilot_accessed` | Wave 1 pilot (`wave1_summary.json`); ISU figure skating pilot exposed pooled multi-discipline convergence ridge (`max_rhat=1.126`). |
| **`U4`** | Tier II | `exploratory_pilot_accessed` | Wave 1 pilot (`wave1_summary.json`); CQI coffee cupping `>=83.0` dichotomization pilot. |
| **`U10`** | Tier II | `exploratory_pilot_accessed` | Wave 1 pilot (`wave1_summary.json`); MK64 world records exposed non-stationary 2D LKJ failure. |
| **`Q4`** | Tier I | `blocked` | Requires 3-context (Hard/Clay/Grass) opponent-pairwise LKJ manifold builder beyond public 2-context `unified_manifold.py`. |
| **`Q5`** | Tier I | `blocked` | Requires Day-3 landmark clinical survival with multivariable AFT + unresolved clinical censored-lpd margin. |
| **`Q10`** | Tier I | `blocked` | Registered v1.0 PMLB URL (`all_summary_stats.tsv`) is metadata-only + requires bounded continuous matrix likelihood. |
| **`U1`** | Tier II | `blocked` | Registered `WestlakeNLP/Review-5K` is gated/login-required; public OpenReview dumps lack persistent reviewer IDs. |
| **`U5`** | Tier II | `blocked` | Native quarter-point ordinal rating (`1.0–4.0`) requires ordinal/continuous likelihood rather than silent dichotomization. |
| **`U7`** | Tier II | `blocked` | Austin shelter length-of-stay involves explicit competing risks outside single-event right-censored LogNormal. |

---

## 3. Visualizations

- **Cannon 2 (`v0.1.1` core engine):** [`docs/figures/fig14_daira20_cannon2_confirmatory.png`](figures/fig14_daira20_cannon2_confirmatory.png)
- **Cannon 3 (`v0.2` opt-in extension):** [`docs/figures/fig15_daira20_cannon3_v02.png`](figures/fig15_daira20_cannon3_v02.png)

---

## 4. Scientific Synthesis: What DAIRA-20 Actually Established

1. **Structured sparse hierarchical / comparison domains (`Q2, Q3, Q6, U8`) — Consistent Match/Edge:**  
   Whenever the prediction problem is dominated by sparse crossed random effects (persons × items in `Q2`, head-to-head opponents × time controls in `Q3`, drugs × randomized trials in `Q6`, `18,038` restaurants × `87` cuisines × borough/stage in `U8`), `midas-eval` converged cleanly (`4/4` `VALID_CONVERGED`), substantially outperformed naive marginal summaries (`+14.05%`, `+19.22%`, `+2.51%`, `+3.71%`), and matched or slightly edged out matched-information bespoke domain models (`+0.85%`, `-1.23%`, `+0.09%`, `+0.10%` — all `NEAR-TIE`).
2. **Dense nonlinear tabular prediction domains (`Q8, Q9`) — Honest Negative Boundary:**  
   When rich continuous feature interactions dominate (`Q8` Australian Rain weather physics across 142k rows; `Q9` Taiwanese credit repayment/utilization patterns across 30k accounts), `midas-eval v0.2` converged reliably (`1/1` on 109k train rows in `261s`, `15/15` folds on Attempt 1 in `Q9`), achieved large `GAIN` over unadjusted summaries (`+28.60%`, `+11.15%`), matched linear L2 logistic to ~`0.0003` NLL (`0.3672` vs `0.3672`; `0.4551` vs `0.4548`), and **lost (`LOSS`: `-6.92%`, `-6.24%`) to nonlinear `HistGradientBoostingClassifier`**. Additive hierarchical logistic models do not replace tree ensembles on interaction-heavy tabular classification, and DAIRA-20 records those losses transparently.
3. **Small-Group Hierarchical Variance Geometry (`Q7, U9, U6`) & Disconnected Graphs (`U3`) — Real Numerical Finding:**  
   Three of the four `CONVERGENCE_FAILED` outcomes (`Q7` `M=3` tiers, `U9` `M=6` race subgroups with tiny `n=11`/`n=31` groups, and `U6` `M=6` NYC boroughs) occurred on low-group-count (`M <= 6`) random-intercept hierarchies under default `HalfNormal(1.5)` scale priors (funnel divergences even under non-centered parameterization, including `U6` Attempt 2 which achieved `max_rhat=1.0074` and `min_ess_bulk=404.9` yet failed strictly on `2` divergences). Tighter empirical diagnostics and small-$M$ scale-prior study (e.g., weakly informative `HalfNormal(0.5)` or fixed-effect treatment when $M \le 6$) are logged strictly as **future `v0.3` R&D**, never retroactively altering DAIRA-20 verdicts.
4. **Verified Real-World Data Hygiene Receipts:**
   - **`Q6` (`R02-F05`):** Verified `64` repeated `(StudyID, canonical_Drug)` groups (`140` Excel rows) had `0` identical `raw_drug` collisions and `0` study-metadata conflicts (100% distinct dose/formulation arms).
   - **`U8` (`43nn-pn8j`):** Deduplicated `158,890` violation rows into `35,484` cycle inspections (`0` grade conflicts, `0` boro/cuisine conflicts), explicitly documenting **`42.2%` pending/ungraded rate on Initial inspections vs `2.1%` on Re-inspections** (`24,708` conditional A/B/C graded inspections).
   - **`U6` (`erm2-nwe9`):** Streamed `3,655,759` 2025 requests into `36,200` (`0.990%`, `0` duplicates) deterministic SHA-256 records; the local Mira-Bouncer `0.1.2` pre-audit catch (`C1`) cleanly excluded **`6` DST-ambiguous `created_date` rows and `8` additional DST-ambiguous `closed_date` rows** (plus `5` negative durations), and strictly re-censored **`877` training requests closed after `T_10 = 2025-11-01`** to prevent future-closure leakage.

---

## 5. Exact Machine-Readable Receipts & SHA-256 Provenance

- **Wave 1 Pilot:** [`docs/daira20_results/wave1_summary.json`](daira20_results/wave1_summary.json)
- **Cannon 2 Run-1 (`v0.1.1`):** [`docs/daira20_results/cannon2_summary.json`](daira20_results/cannon2_summary.json)
- **Bounded `Q6` Post-Audit Rerun (`v1.1.2`):** [`docs/daira20_results/cannon2_v1_1_2_postaudit.json`](daira20_results/cannon2_v1_1_2_postaudit.json)
- **Cannon 3 (`v0.2` @ `c39ea1d`):** [`docs/daira20_results/cannon3_v02_summary.json`](daira20_results/cannon3_v02_summary.json)
- **Cannon 3 Snapshot Receipts:** [`docs/daira20_results/cannon3_snapshot_receipts.json`](daira20_results/cannon3_snapshot_receipts.json), [`docs/daira20_results/u8_snapshot_receipt.json`](daira20_results/u8_snapshot_receipt.json), [`docs/daira20_results/u6_snapshot_receipt.json`](daira20_results/u6_snapshot_receipt.json)
