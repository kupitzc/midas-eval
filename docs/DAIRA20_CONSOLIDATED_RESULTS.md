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
| **Cannon 2 (`v0.1.1` core engine)** — `VALID_CONVERGED` | `Q2, Q3, Q6`* (`3`) | `—` (`0`) | **3** | Run-1 (`cannon2_summary.json`, based on `c370ce1` plus documented adapter/executor changes); bounded `Q6` post-audit rerun (`cannon2_v1_1_2_postaudit.json`) also `VALID_CONVERGED`. |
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
| **`Q3`** | Tier I · `v0.1.1` (C2) | **`VALID_CONVERGED`** | `0.8661` | `0.6912` *(Frozen BT)* | `0.6271` *(Glicko ref)* | **`0.6997`** | **`GAIN`** (`+19.22%` `[+16.56%, +21.80%]`†) | **`NEAR-TIE`** (`-1.23%` `[-2.05%, -0.48%]`†) | Chronological 70/30 info-time cutoff; identical train/test ID sets (`10,347 / 4,435`), but `334` timestamp changes shift `10/4,435` test games across 20-block boundaries (`†` historical Run-1 CIs). |
| **`Q6`** | Tier I · `v0.1.1` (C2 Run-1) | **`VALID_CONVERGED`*** | `0.6823` | `0.6663` *(Ridge NMA)* | `—` | **`0.6654`** | **`INTERMEDIATE`** (`+2.47%` `[+1.95%, +3.02%]`) | **`NEAR-TIE`** (`+0.13%` `[+0.08%, +0.19%]`) | *Run-1 numerical JSON preserved (`24`-node pre-`theta`-gate; based on `c370ce1` + adapter/executor changes). |
| **`Q6`** | Tier I · `v1.1.2` *(Post-audit)* | **`VALID_CONVERGED`** | `0.6823` | `0.6658` *(Ridge NMA)* | `Δlpd=+2.22 / +0.40` | **`0.6652`** | **`INTERMEDIATE`** (`+2.51%` `[+1.98%, +3.06%]`) | **`NEAR-TIE`** (`+0.09%` `[+0.03%, +0.17%]`) | Bounded post-audit rerun (`22` canonical drugs, full `theta` gate; all `140` source rows across `64` repeated groups mapped in `q6_accepted_arm_map.json`). |
| **`Q7`** | Tier I · `v0.2` (C3) | **`CONVERGENCE_FAILED`** | `0.1473` | `0.0487` *(HistGBDT)* | `0.0964` *(L2)* | `0.0964` *(desc.)* | **`UNAVAILABLE`** *(desc `+34.60%`)* | **`UNAVAILABLE`** *(desc `-97.98%`)* | Synthetic Matzka 2020; `4/15` folds passed (`M=3`, up to `131` div; cause not established); UDI seq sens also `CONVERGENCE_FAILED`. |
| **`Q8`** | Tier I · `v0.2` (C3) | **`VALID_CONVERGED`** | `0.5143` | `0.3434` *(HistGBDT)* | `0.3672` *(L2)* | **`0.3672`** | **`GAIN`** (`+28.60%` `[+27.08%, +30.08%]`) | **`LOSS`** (`-6.92%` `[-8.21%, -5.75%]`) | Seen-station chronological `t*-1d` (`109.4k → 32.8k`, `rhat=1.0158, div=0` in `261s`). |
| **`Q9`** | Tier I · `v0.2` (C3) | **`VALID_CONVERGED`** | `0.5122` | `0.4283` *(HistGBDT)* | `0.4548` *(L2)* | **`0.4551`** | **`GAIN`** (`+11.15%` `[+10.35%, +11.96%]`) | **`LOSS`** (`-6.24%` `[-6.91%, -5.62%]`) | Within-cohort 2005 Taiwanese accounts (`15/15` folds passed Attempt 1, `max_rhat=1.0184, div=0`). |
| **`U3`** | Tier II · `v0.1.1` (C2) | **`CONVERGENCE_FAILED`** | `0.5505` | `0.5395` *(Unadj BT)* | `0.5364` *(ballot-eq)* | `0.5364` *(desc.)* | **`UNAVAILABLE`** *(desc `+2.56%`)* | **`UNAVAILABLE`** *(desc `+0.58%`)* | `0/15` folds passed (`max_rhat 1.03–1.17`, `0` div; root cause not established; locked failed). |
| **`U9`** | Tier II · `v0.2` (C3) | **`CONVERGENCE_FAILED`** | `0.6207` | `0.6005` *(Aware L2)* | `0.5998` *(Blind L2)* | `0.5996` *(desc.)* | **`UNAVAILABLE`** *(desc `+3.40%`)* | **`UNAVAILABLE`** *(desc `+0.15%`)* | Predictive calibration audit only; `1/15` folds passed (`M=6` race w/ `n=11, 31` tiny strata, up to `211` div). Stored `subgroup_calibration_slopes` are unvalidated cross-fold mixture quantiles; no subgroup inference. |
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

> **Bounded synthesis (`R04-F04`):** `Q8` and `Q9` converged and lost to the frozen `HistGBDT` comparators while remaining close to L2 logistic. `Q2`, `Q3`, `Q6`, and `U8` produced the recorded `NEAR-TIE` domain comparisons, subject to their provenance and source-identity qualifications. `Q7`, `U9`, `U6`, and `U3` failed the registered convergence gates. Small group counts, prior geometry, and disconnected comparisons motivate separately labelled `v0.3` diagnostic experiments; their causal role is not established here.

1. **Observed Converged Comparisons (`Q2, Q3, Q6, Q8, Q9, U8`):**
   - `Q8` (`+28.60%` vs summary `GAIN`, `-6.92%` vs `HistGBDT` `LOSS`) and `Q9` (`+11.15%` vs summary `GAIN`, `-6.24%` vs `HistGBDT` `LOSS`) converged cleanly and remained close to L2 logistic (`0.3672` vs `0.3672`; `0.4551` vs `0.4548`), establishing transparent negative boundaries against nonlinear tree ensembles on these configurations.
   - `Q2` (`+14.05%` / `+0.85%`), `Q3` (`+19.22%` / `-1.23%`, historical Run-1 intervals), `Q6` post-audit (`+2.51%` / `+0.09%`), and `U8` (`+3.71%` / `+0.10%`, CI `[-0.20%, +0.42%]`, mixing `64.72%` seen and `35.28%` unseen CAMIS) produced the recorded `NEAR-TIE` operational domain comparisons; `NEAR-TIE` is the study's descriptive rubric category, not proof of universal equivalence or superiority.
2. **Locked Convergence Failures & Secondary Inference Boundaries (`Q7, U3, U9, U6`):**
   - `Q7` (`4/15` folds passed; `M=3`, up to `131` divergences), `U3` (`0/15` folds passed; `max_rhat 1.03–1.17`, `0` divergences), `U9` (`1/15` folds passed; `M=6` race subgroups with tiny `n=11`/`n=31` strata, up to `211` divergences), and `U6` (Attempt 2 `max_rhat=1.0074`, `min_ess_bulk=404.9`, failed strictly on `2` divergences `> 0`) remain locked `CONVERGENCE_FAILED` with primary bands `UNAVAILABLE`.
   - **`U9` secondary slopes (`R04-F01`):** `subgroup_calibration_slopes` stored in `cannon3_v02_summary.json` concatenate draws across separate folds/seeds (including unconverged folds with fold-specific score standardization) and are strictly **unvalidated cross-fold mixture quantiles; no subgroup inference** is supported.
   - **`U6` naive contrast qualification:** `U6`'s uncensored summary comparator also differs in covariates and pooling, so that contrast does not isolate censoring bias alone.
3. **Verified Source-Identity, Chronology & Execution-Provenance Receipts (`R04-F02`, `R04-F03`, `R04-F05`):**
   - **`Q6` (`R04-F02 / R02-F05`):** Exported and inspected the complete `140`-row → `64`-group accepted arm map ([`q6_accepted_arm_map.json`](daira20_results/q6_accepted_arm_map.json), `Cipriani_GRISELDA_2018.xlsx` SHA-256 `16743cad...`): `63/64` repeated `(StudyID, canonical_Drug)` groups are distinct randomized dose tiers (e.g., `15mg / 30mg / 45mg`, `50mg / 100mg`) and `1/64` (`Cunningham1997`) is distinct randomized formulation arms (`venlafaxine XR` vs `IR`), with `0` spelling duplicates, `0` endpoint conflicts, and `0` count/eligibility changes.
   - **`Q3` (`R04-F03`):** Deterministic comparison against `v1.1.2` timestamp tie-breaking confirms identical outer train/test ID sets (`10,347 / 4,435`), inner tuning sets (`8,278 / 2,069`), cutoff, exclusions (`0`), and per-game fields, while `334` games changed retained timestamps and **`10 / 4,435` test games shifted across 20-block chronological bootstrap boundaries** (`qupBk9AA`, `VKqQFLrp`, `vc2eo2Sh`, `XuyVUkDi`, `AusrgQtE`, `vSbb2kCI`, `FBDzyVF9`, `Tsaub2Xw`, `99WIHFGT`, `bOQfpyOQ`). Displayed `Q3` CIs are explicitly retained as **historical Run-1 intervals**.
   - **`U8` (`43nn-pn8j`):** Deduplicated `158,890` violation rows into `35,484` cycle inspections (`0` grade conflicts, `0` boro/cuisine conflicts), documenting `42.2%` pending/ungraded rate on Initial inspections vs `2.1%` on Re-inspections (`24,708` conditional A/B/C graded inspections).
   - **`U6` (`erm2-nwe9`):** Streamed `3,655,759` 2025 requests into `36,200` (`0.990%`, `0` duplicates) SHA-256 records (`36,200 − 6` created DST exclusions `− 8` closed DST exclusions `− 5` negative durations `= 36,181 = 29,833` train `+ 6,348` test), with `877` training requests closed after `T_10 = 2025-11-01` re-censored.
   - **Execution provenance limits (`R04-F05`):** Cannon 2 Run-1 was executed **based on `c370ce1` plus documented in-session adapter/executor changes** (exact launch working tree unarchived; Run-1 numerical JSON `cannon2_summary.json` is preserved, while `fig14` annotations were corrected). Cannon 3 ran against frozen `c39ea1d` across two invocations (`Q7/Q8/Q9/U9/U8`, then `U6`), and `execute_cannon3.py` overwrote a single batch `meta` block per invocation (retaining only the final `U6` launch args/timestamp, with input hashes copied from the fetch manifest rather than re-hashed at consumption).
4. **Separately Versioned `v0.3` R&D Boundary:** Subsequent marginalization, sufficient-statistic compression, prior-geometry ablations, and residual-stacking experiments are strictly versioned under `v0.3` and never retroactively alter DAIRA-20 verdicts.

---

## 5. Exact Machine-Readable Receipts & SHA-256 Provenance

- **Wave 1 Pilot:** [`docs/daira20_results/wave1_summary.json`](daira20_results/wave1_summary.json)
- **Cannon 2 Run-1 (`v0.1.1`, based on `c370ce1` + adapter/executor changes):** [`docs/daira20_results/cannon2_summary.json`](daira20_results/cannon2_summary.json)
- **Bounded `Q6` Post-Audit Rerun (`v1.1.2`) & Accepted Arm Map:** [`docs/daira20_results/cannon2_v1_1_2_postaudit.json`](daira20_results/cannon2_v1_1_2_postaudit.json), [`docs/daira20_results/q6_accepted_arm_map.json`](daira20_results/q6_accepted_arm_map.json)
- **Cannon 3 (`v0.2` executed against `c39ea1d`):** [`docs/daira20_results/cannon3_v02_summary.json`](daira20_results/cannon3_v02_summary.json)
- **Cannon 3 Snapshot Receipts:** [`docs/daira20_results/cannon3_snapshot_receipts.json`](daira20_results/cannon3_snapshot_receipts.json), [`docs/daira20_results/u8_snapshot_receipt.json`](daira20_results/u8_snapshot_receipt.json), [`docs/daira20_results/u6_snapshot_receipt.json`](daira20_results/u6_snapshot_receipt.json)
