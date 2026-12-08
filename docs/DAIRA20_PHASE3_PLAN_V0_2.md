# DAIRA-20 Phase 3 Pre-Data Specification (`midas-eval v0.2`)

**Date:** December 7, 2026  
**Status:** `FROZEN_PRE_DATA_SPEC_V0_2` (Mira R03 endorsed; local Mira-Bouncer `0.1.2` pre-audit passed; zero Bucket A/B raw data downloaded, opened, or fitted prior to freeze)  
**Scope:** Remaining eligible DAIRA-20 domains — **Bucket A (`Q7, Q8, Q9, U9`)**, **Bucket B (`U8, U6`)**, and fixed **Bucket C (`Q4, Q5, Q10, U1, U5, U7`)** boundaries  
**Parent Protocol:** [`PREREGISTRATION_DAIRA20.md`](PREREGISTRATION_DAIRA20.md) (`d3508d0`), [`DAIRA20_AMENDMENT_V1_1.md`](DAIRA20_AMENDMENT_V1_1.md), and [`DAIRA20_ACCESS_AND_DEVIATIONS.md`](DAIRA20_ACCESS_AND_DEVIATIONS.md)

---

## 0. Provenance, Versioning, and Pre-Data Boundary

1. **Engine & Result Separation (`v0.2` vs `v0.1.1` vs Pilot):**
   - Wave 1 (`Q1, U2, U4, U10`) remains permanently quarantined as **`exploratory_pilot_accessed`**.
   - Cannon 2 (`Q2, Q3, Q6, U3`) is reported strictly as the **`v0.1.1` core-engine batch** (no new covariate or duration-only engine extensions).
   - Phase 3 (`Q7, Q8, Q9, U9, U8, U6`) is tagged strictly as the **`v0.2` opt-in extension batch** and will be reported in its own version-tagged section alongside the frozen 20-domain denominator.
2. **Chronology & Registry Reconciliation Disclosure:**
   - This specification is authored **after** Wave 1 pilot (`Q1, U2, U4, U10`), **after** Cannon 2 Run-1 (`Q2, Q3, Q6, U3` completed under `c370ce1`; `Q2, Q3, Q6` `VALID_CONVERGED`, `U3` `CONVERGENCE_FAILED`), and **after** receiving Mira's R02 audit.
   - **Data Boundary for Phase 3 (`Q7, Q8, Q9, U6, U8, U9`):** Zero raw CSV/XLS/Socrata data files or outcome rows for any of `Q7, Q8, Q9, U6, U8, U9` have been downloaded, opened, or fitted in this session (`data_access_status == "unaccessed_this_session_prior_unknown"`). Only public GitHub commit metadata APIs (`Q8`, `U9`) and official documentation pages (`UCI`, `NYC Open Data`, `Socrata`) were inspected to pin identifiers.
   - **Registry Placeholder Reconciliation:** Blocked entries for `Q7, Q8, Q9, U6, U8, U9` in `docs/daira20_registry.json` retain v1.1 placeholder metadata until `v0.2` engine implementation and synthetic runner verification promote them to `contract_drafted_pending_signoff`; where a v1.1 blocked placeholder differs from this document, this pre-data specification governs the `v0.2` implementation.
3. **Optional Benchmark Dependencies:**
   - Core `midas-eval` stays lightweight (no new mandatory runtime dependencies). To execute Bucket A's registered nonlinear comparators (`HistGradientBoostingClassifier`) and UCI 350 `.xls` parsing cleanly without weakening baselines, we will declare a pinned `[project.optional-dependencies].benchmarks` extra (`scikit-learn`, `xlrd`) in `pyproject.toml` prior to Bucket A runner implementation.

---

## 1. Bucket A — Single Reusable Opt-In Binary Covariate Extension (`v0.2`)

### 1.1 Engine Specification (`src/midas_eval/models/agent_midas.py` & `design.py`)

Extend `IndexedAgentDesign` (`src/midas_eval/design.py`) and `build_agent_midas_model` (`src/midas_eval/models/agent_midas.py`) with ONE backwards-compatible opt-in covariate linear predictor:

$$\text{logit}(p_i) = \eta_i^{\text{existing}} + X_{\text{cov}, i} \cdot \beta_{\text{cov}}, \qquad \beta_{\text{cov}, k} \sim \mathcal{N}(0, \sigma_{\text{cov}, k}^2)$$

- **API fields:**
  - `IndexedAgentDesign`: add optional `X_cov: np.ndarray | None = None` (shape `(n_obs, n_cov)`, finite `float64`) and `cov_names: tuple[str, ...] = ()`.
  - `AgentMidasConfig`: add `include_covariates: bool = False` and `cov_prior_sd: float | tuple[float, ...] = 1.0` (scalar default `1.0`; optional per-column tuple of length `n_cov` so prespecified contrast terms such as `U9` subgroup-slope contrasts receive explicit shrinkage prior SD `0.5` without adding a new model family).
- **Mandatory Engine Cleanups:**
  - **Binomial-Compression Rail:** Whenever `include_covariates=True` (or `X_cov is not None` and `X_cov.shape[1] > 0`), `build_agent_midas_model` defaults to the **row-level `pm.Bernoulli`** likelihood (`use_binomial_aggregation=None` auto-selects `False` when covariates are active) and **MUST raise `ValueError`** loudly if `use_binomial_aggregation=True` is explicitly requested while covariates vary within any grouped cell.
  - **Duration-Only Horizon-Slope Guard:** On the new duration-only path (`include_accuracy_submodel=False`), gate `kappa_0`, `sigma_kappa`, `z_kappa`, and `kappa_model` strictly inside `if config.include_model_horizon_slopes:` (and guard duration prediction against absent `kappa_model`). Legacy joint/accuracy paths (`include_accuracy_submodel=True`, `include_covariates=False`, `include_dur_covariates=False`) remain unchanged so their PyMC graph and compiled `logp` are **bit-for-bit identical** to `v0.1.1`.

### 1.2 Frozen Training-Only Preprocessing & Held-Out Transform Contract

All Bucket A runners share one deterministic preprocessor (`scripts/daira20/covariates.py`) fit strictly on training rows per fold/split:

1. **Fixed Column Order & Units:** Each domain freezes the exact ordered column list, units, and transform (identity vs `log1p`) before data access.
2. **Missingness Handling (Train-Only):** For every covariate declared potentially missing, emit an explicit binary indicator `miss_<col> in {0.0, 1.0}` BEFORE imputation, then impute missing numeric entries using the **training-fold median** (never test statistics). Binary indicators are NOT z-scored; they remain `{0.0, 1.0}`.
3. **Standardization & Zero-Variance Guard:** Continuous columns are z-scored via `(x - mu_train) / sd_train` computed on training rows only. If `sd_train < 1e-12` (zero variance in a training fold), the transformed column is set deterministically to `0.0` in both train and test (never `NaN`/`Inf`).
4. **Categorical Encoding:** Fixed sorted training category universe with explicit declared reference/other mapping; any unseen test category maps deterministically to the declared `"other"` or zero-coded reference level.
5. **Held-Out Prediction Parity (`predict_agent_midas_draws`):** Held-out probabilities compute $\text{expit}(\eta_i^{(s)} + X_{\text{cov}, i}^{\text{test}} \cdot \beta_{\text{cov}}^{(s)})$ per posterior draw $s$, then marginalize $\bar{p}_i = \frac{1}{S}\sum_s p_i^{(s)}$ BEFORE evaluating binary NLL (`mean_p_across_draws_before_log_score`).

### 1.3 Mandatory Synthetic Verification Gates Before Any Bucket A Fit

1. `X_cov=None` exact compiled `logp` parity vs `v0.1.1` (`atol=1e-12`).
2. Constant-within-cell `X_cov` row-Bernoulli vs Binomial `logp` difference parity (`atol=1e-11`) + `ValueError` guard when `use_binomial_aggregation=True` with varying within-cell `X_cov`.
3. `predict_agent_midas_draws` exact formula parity with `beta_cov` + zero-variance column invariance + unseen-category handling.
4. End-to-end synthetic failure-path checks (`RUNTIME_CAPPED` hard deadline, strict `R02-F02` diagnostics including `beta_cov`, and `INVALID_BASELINE` propagation for failed `HistGBDT` / L2 comparators).

---

### 1.4 Frozen Domain Contracts — Bucket A (`Q7, Q8, Q9, U9`)

All four domains inherit the frozen DAIRA-20 convergence retry schedule (2 attempts max: `4×(1000+1000)` `target_accept=0.90`, `600s` hard wall-clock deadline; Attempt 2 `4×(1500+1000)` `target_accept=0.95`, `900s` hard deadline; gate `max_rhat <= 1.02`, `min_ess_bulk >= 200`, `min_ess_tail >= 200`, `divergences == 0` over ALL required headline vars including `beta_cov`, `RUNTIME_CAPPED` never retries), exact paired cluster bootstrap (`seed=20261207`, `2000` reps), and orthogonal 5-field scorecard.

| Field | `Q7` — UCI AI4I 2020 | `Q8` — Australian Rain | `Q9` — UCI Credit Default | `U9` — ProPublica COMPAS |
|---|---|---|---|---|
| **Immutable / Pinned Source** | UCI ML Repo 00601 (`https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv`; exact SHA-256 recorded at fetch) | `git:tjkyner/australian-rain-prediction@4da78b87fb67d441ecd6e847b68bc768e00c852c:weatherAUS.csv` | UCI Dataset 350 direct archive (`https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip` -> `default of credit card clients.xls`; exact SHA-256 + pinned `xlrd` parser + sheet `'Data'`, row-2 headers recorded at fetch) | `git:propublica/compas-analysis@c062fbb5fa84f6c99d82f432c46b405f3a0ca5ec:compas-scores-two-years.csv` |
| **Explicit Scope Boundary** | **Explicitly labeled synthetic benchmark** (Matzka 2020 random-walk milling simulator). Primary stratified CV measures within-generator interpolation, NOT industrial deployment. | **Seen-station chronological temporal verification** across 49 BoM stations (NOT unseen-station spatial extrapolation). | **Within-cohort held-out account prediction** on the 2005 Taiwanese cohort (NOT future macroeconomic period transport). | **Predictive calibration & subgroup-slope audit** of recorded Broward County `two_year_recid` (NOT a causal or normative fairness/sentencing claim). |
| **Target & Filters** | `Machine failure in {0,1}`. **Strictly exclude** `UDI`, `Product ID`, and all 5 failure subtypes (`TWF, HDF, PWF, OSF, RNF`) from features. | `RainTomorrow in {'No','Yes'} -> {0,1}`. Drop rows with missing `RainTomorrow` (logged). Impute missing `RainToday` to `0.0` alongside explicit `miss_RainToday` indicator. | `default payment next month in {0,1}`, account key `ID`. Map `EDUCATION` `{1:grad, 2:univ, 3:hs, other->other}`, `MARRIAGE` `{1:married, 2:single, other->other}`. Preserve documented integer `PAY_0, PAY_2..PAY_6` codes (`-2,-1,0,1..9`, logging any out-of-range values). | `two_year_recid in {0,1}`. Standard ProPublica filter (`days_b_screening_arrest in [-30,30]`, `is_recid != -1`, `c_charge_degree != 'O'`, `score_text != 'N/A'`; all exclusions logged). |
| **MIDAS `v0.2` Hierarchy + `X_cov`** | Entity (`model`) = `Type` (`L,M,H`); `X_cov` (5 z-scored): `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`. `cov_prior_sd=1.0`. | Entity (`model`) = `Location` (49 stations); Context (`scaffold`) = calendar quarter (`Q1..Q4`); `X_cov` (12 cols): z-scored `Humidity3pm`, `Pressure3pm`, `Sunshine`, `WindGustSpeed`, binary `RainToday` (imputed `0.0` if missing), `sin/cos(2π·Month/12)`, plus 5 explicit `miss_*` indicators. `cov_prior_sd=1.0`. | Entity (`model`) = `EDUCATION × MARRIAGE × train_limit_quartile` (quartile cutpoints fitted on train with outer `[-inf, +inf]` edges); `X_cov` (21 cols): z-scored `log1p(LIMIT_BAL)`, `AGE`, **`PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6`** (explicitly NO `PAY_1`!), `BILL_AMT1..6`, `log1p(max(PAY_AMT1..6, 0))`, binary `SEX==2`. `cov_prior_sd=1.0`. | Entity (`model`) = `race` subgroup; Context (`scaffold`) = `c_charge_degree` (`F/M`); `X_cov`: reference-coded **non-collinear** subgroup slope: `z_decile_score` (reference slope for largest training subgroup `African-American`, `prior_sd=1.0`), z-scored `priors_count` (`1.0`), z-scored `age` (`1.0`), PLUS $G-1$ prespecified contrast columns `1[race==g] * z_decile_score` for non-reference subgroups (`prior_sd=0.5`, NOT an optional toggle!). Subgroup slope estimand: $s_{\text{ref}}=\beta_{\text{score}}$, $s_g=\beta_{\text{score}}+\beta_g$. |
| **Headline Gate Vars** | `mu_acc`, `sigma_theta`, `beta_cov` | `mu_acc`, `sigma_theta`, `beta_acc_scaffold`, `beta_cov` | `mu_acc`, `sigma_theta`, `beta_cov` | `mu_acc`, `theta`, `sigma_theta`, `beta_acc_scaffold`, `beta_cov` |
| **Split & Info-Time Rule** | Primary: stratified 5-fold CV on `(Type, Machine failure)` (`split_seeds=[101, 202, 303]`). **Prespecified sensitivity:** contiguous 5-block sequence split by `UDI` (testing random-walk temporal correlation). | Single global calendar cutoff $t^*$ = 80th percentile of sorted unique `Date`. Forecast issued end of day $t$; because `RainTomorrow` is realized on $t+1$, **Train = `Date <= t* - 1 day`** (so every training label is observable at $t^*$), **Test = `Date >= t*`**. All 49 stations for a date move together (`split_seeds=[101]`). | Stratified 5-fold account CV on `default` (`split_seeds=[101, 202, 303]`). | Stratified 5-fold defendant CV on `(race_strat, two_year_recid)` (`split_seeds=[101, 202, 303]`; any `(race, y)` stratum with `< 5` rows is pooled into `"Other"` strictly for fold-stratification keys while retaining original `race` labels in modeling). |
| **Summary Baseline** | Laplace `(+1,+2)` unpooled `Type` failure rate. | Laplace `(+1,+2)` training-window `Location` climatology rate. | Laplace `(+1,+2)` unpooled `demographic_limit_cohort` default rate. | Laplace `(+1,+2)` unadjusted empirical COMPAS `decile_score` (1..10) recidivism rate (**NO `race`, NO covariates**). |
| **Primary Domain Comparator (Single Frozen Choice)** | **`HistGradientBoostingClassifier`** (`loss="log_loss"`, `max_iter=200`, `early_stopping=False`, `random_state=seed`, fixed inner 3-fold CV over `max_depth in {3,5}`, `learning_rate in {0.05,0.1}`, `l2_regularization in {0.0,1.0}`; non-finite predictions or solver exception -> `INVALID_BASELINE`) on identical features + `Type`. *(Secondary linear diagnostic: L2 logistic on identical features.)* | **`HistGradientBoostingClassifier`** (`loss="log_loss"`, `max_iter=200`, `early_stopping=False`, `random_state=101`, native categorical `Location` + quarter, identical 12 covariates/missingness flags, fixed inner chronological 80/20 training split over the exact same grid `max_depth in {3,5}`, `learning_rate in {0.05,0.1}`, `l2_regularization in {0.0,1.0}`; failure -> `INVALID_BASELINE`). *(Secondary linear diagnostic: L2 logistic on identical features + station/quarter.)* | **`HistGradientBoostingClassifier`** (`loss="log_loss"`, `max_iter=200`, `early_stopping=False`, `random_state=seed`, fixed inner 3-fold CV over `max_depth in {3,5}`, `learning_rate in {0.05,0.1}`, `l2_regularization in {0.0,1.0}`; failure -> `INVALID_BASELINE`) on identical features + cohort categories. *(Secondary linear diagnostic: L2 logistic on identical features.)* | **Group-Aware Matched-Info L2 Logistic** on the **EXACT SAME features as MIDAS** (`decile_score`, `priors_count`, `age`, `c_charge_degree`, `race` indicators, AND reference-coded `race × decile_score` contrasts; inner 3-fold CV `L2 in [0.01,0.1,1.0,10.0]`; failure -> `INVALID_BASELINE`). *(Explicitly reported alongside a **Group-Blind L2 Logistic** without `race` or `race × decile_score`.)* |
| **Primary Score & Bootstrap Unit** | Marginal binary NLL; paired bootstrap over test cycles (`seed=20261207`, `2000` reps). | Marginal binary NLL; paired **all-station contiguous 7-calendar-day date-block bootstrap** (fixed block length $L=7$ days, keeping all 49 stations per day together; `seed=20261207`, `2000` reps). | Marginal binary NLL; paired bootstrap over held-out accounts across all 3 seeds (`seed=20261207`, `2000` reps). | Marginal binary NLL; paired bootstrap over held-out defendants across all 3 seeds (`seed=20261207`, `2000` reps), plus per-subgroup ECE and posterior subgroup calibration slopes. |

---

## 2. Bucket B — Pinned Snapshot & Information-Time Contracts (`U8` First, Then `U6`)

### 2.1 Shared Socrata Snapshot & Provenance Protocol

Because Socrata Open Data tables (`43nn-pn8j`, `erm2-nwe9`) undergo in-place record updates and whole-table replacements (and `:updated_at` does NOT reconstruct prior record states), a query string + timestamp alone cannot guarantee historical reproducibility. Both Bucket B domains therefore enforce:

1. **One Immutable Local Snapshot Archive:** Persist the exact retrieved CSV/JSON file inside gitignored `data/raw/daira20/` and commit a small deterministic snapshot receipt (`docs/daira20_results/<domain>_snapshot_receipt.json`) recording: exact dataset view ID, full API endpoint + SoQL query string, UTC retrieval start and completion timestamps, deterministic sort key, row count, primary-key uniqueness/conflict counts, schema column list, and file SHA-256 digest.
2. **Explicit Epistemic Distinction:** Every report distinguishes **"snapshot captured at $T_{\text{snap}}$"** from **"information historically available at forecasting cutoff $t^*$."**

---

### 2.2 Priority 1 in Bucket B — `U8` (NYC DOHMH Restaurant Grading, `43nn-pn8j`)

- **Explicit Population & Claim Boundary:** Labeled verbatim as a **"retrospective, active-at-snapshot, conditional A/B/C graded-inspection evaluation."** Because `43nn-pn8j` includes only establishments active at extraction (`RECORD DATE`) and reflects post-adjudication grades, results do NOT establish performance over historically closed establishments or pending/ungraded inspections.
- **Snapshot Query & Inspection Identity:**
  - Dataset ID: `43nn-pn8j` (`https://data.cityofnewyork.us/resource/43nn-pn8j.csv`).
  - **Frozen 24-Month Historical Window:** `inspection_date >= '2024-01-01T00:00:00'` and `inspection_date < '2026-01-01T00:00:00'` (ending > 11 months before snapshot date $T_{\text{snap}}$), retrieved via deterministic Socrata pagination (`$limit=50000`, `$offset=...`, `$order=camis,inspection_date,inspection_type,violation_code,:id`).
  - **Retrospective Post-Adjudication Grade Semantics:** Training inspections (`inspection_date <= t*`) use their final adjudicated grades recorded in the snapshot at $T_{\text{snap}}$ (not filtered on `grade_date <= t*`); this is explicitly why the entire evaluation is labeled **"retrospective, active-at-snapshot, conditional A/B/C graded-inspection evaluation"** rather than real-time prospective grading.
  - Exclude placeholder date `1900-01-01` and non-cycle administrative inspections; retain strictly Cycle Inspection Initial (`Cycle Inspection / Initial Inspection`) and Cycle Inspection Re-inspection (`Cycle Inspection / Re-inspection`), logging exact counts of every `inspection_type`.
  - **Violation-Row Deduplication & Consistency Audit:** Deduplicate raw violation rows to 1 inspection record per `(camis, inspection_date, inspection_type)`. Verify that `boro`, `cuisine_description`, and `grade` are unique across all violation rows sharing an inspection key; **quarantine and log any inspection with conflicting non-missing grades** (never take an arbitrary first row).
  - **Conditional Graded Outcome:** Retain `grade in {'A', 'B', 'C'}` with `y = 1[grade == 'A']`; exclude pending/ungraded (`Z`, `P`, `N`, missing) and log the exact pending/ungraded fraction by stage and date window.
- **Strict Leakage Guard & Headline Gate Vars:** **Exclude** `score`, `violation_code`, `violation_description`, `critical_flag`, `action`, `grade_date`, and `record_date` from all model inputs. Allowed prediction-time predictors ONLY: `camis` (restaurant entity `model`), `cuisine_description` (`task_id`), and `boro × inspection_stage` (`scaffold` — 5 boroughs × `{initial, reinspection}`), using `agent_midas` (`include_compute_submodel=False`, `include_scaffold_effects=True`, `include_task_effects=True`, `include_covariates=False`, `use_binomial_aggregation=True`). **Frozen headline diagnostics gate:** `["mu_acc", "sigma_theta", "beta_acc_scaffold", "sigma_task_acc"]`.
- **Split, Comparators & Uncertainty:**
  - Single global chronological cutoff $t^*$ = 80th percentile of sorted unique `inspection_date`s (`train <= t*`, `test > t*`; all inspections on a date stay together; `split_seeds=[101]`).
  - Summary baseline: Laplace `(+1,+2)` training-window `(boro, inspection_stage)` Grade-A rate.
  - Primary domain comparator: Sparse L2-penalized logistic regression on `camis + cuisine_description + boro × inspection_stage` (chronological inner validation over `L2 in [0.01, 0.1, 1.0, 10.0]`, honoring `R02-F03`).
  - Scoring & Uncertainty: Marginal binary NLL (`mean_p_across_draws_before_log_score`), paired **restaurant-clustered (`camis`)** bootstrap (`seed=20261207`, `2000` reps).

---

### 2.3 Priority 2 in Bucket B — `U6` (NYC 311 Administrative-Closure Duration, `erm2-nwe9`)

- **Observable Terminology:** Explicitly named **"administrative closure duration"** (`closed_date - created_date`), never claiming physical/substantive issue resolution.
- **Exact Dataset, Paginated Fetch & Deterministic 1% Subsample Pin:** NYC Open Data **`erm2-nwe9`** (2020–present 311 Service Requests table; backend API names `unique_key`, `created_date`, `closed_date`, `agency`, `complaint_type`, `borough`, `status`). Fixed 12-month calendar window (`2025-01-01T00:00:00` to `2025-12-31T23:59:59` `America/New_York`).
  - **Frozen Paginated Streaming Filter:** Retrieve via paginated month-by-month Socrata API (`$limit=50000`, `$offset=...`, `$order=unique_key`, `$where=created_date >= '2025-01-01T00:00:00' AND created_date < '2026-01-01T00:00:00'`) and apply the deterministic cryptographic 1% subsample `int(sha256(str(unique_key).encode()).hexdigest()[:8], 16) % 100 == 0` chunk-by-chunk while streaming to disk (~`30,000` requests across all agencies/boroughs/complaints, strictly independent of `closed_date` and sequential key ordering).
- **Separate Training Censoring & Test Follow-Up Endpoints:**
  - **Timezone & DST Rule:** Parse local `America/New_York` timestamps to UTC using `ambiguous="NaT", nonexistent="NaT"`; any rows falling in the 1-hour autumn DST fall-back overlap (`2025-11-02 01:00–02:00`, inside the test window) are excluded cleanly and logged verbatim (`n_dst_ambiguous_excluded`) rather than crashing or guessing offset.
  - Training creation window: months 1–10 (`created_date in [T_0, T_10)`, i.e., `2025-01-01` to `2025-10-31 23:59:59` `America/New_York`).
  - **Training Administrative Censoring Endpoint = $T_{10}$ (`2025-11-01T00:00:00` `America/New_York`):** For every training request created at $t < T_{10}$:
    - `event = 1` iff `closed_date` is non-missing AND `closed_date <= T_10`; else `event = 0` (administratively right-censored at $T_{10}$, even if it closed in month 11/12 in the snapshot!).
    - `observed_hours = max((min(closed_date_if_le_T10, T_10) - t) / 3600.0, 1.0 / 60.0)`.
  - Test creation window: months 11–12 (`created_date in [T_10, T_12)`, i.e., `2025-11-01` to `2025-12-31 23:59:59` `America/New_York`).
  - **Separate Test Follow-Up Endpoint = $T_{\text{end}} = \min(T_{12} + 30\text{ days}, T_{\text{snap}})$ (`2026-01-31T00:00:00` `America/New_York`):** For every test request created at $t \in [T_{10}, T_{12})$:
    - `event = 1` iff `closed_date` is non-missing AND `closed_date <= T_end`; else `event = 0` (right-censored at $T_{\text{end}}$).
    - `observed_hours = max((min(closed_date_if_le_T_end, T_end) - t) / 3600.0, 1.0 / 60.0)`.
  - **Hygiene Rules:** Log and exclude duplicate `unique_key`s, missing `created_date`, DST-ambiguous timestamps, and negative durations (`closed_date < created_date`); floor `0 <= duration < 1/60 hr` at `1/60 hr` (1 minute) and log exact floored count; record `status` counts (including `Cancelled`/`Pending`/`Assigned` sensitivity). Neither duration nor event indicator ever enters predictors.
- **Duration-Only `agent_midas` & Schema Extension (`v0.2`):**
  - **`schema.py` & `design.py` prerequisite:** Add opt-in `require_accuracy: bool = True` to `validate_agent_trials_df` and `build_agent_design` so duration-only tables (`include_accuracy_submodel=False`) omit `score_binarized` cleanly without fabricating artificial binary labels.
  - **`agent_midas.py` extension:** Add opt-in `include_accuracy_submodel: bool = True` and `X_dur_cov: np.ndarray | None = None` to `AgentMidasConfig` / `IndexedAgentDesign` (and gate `kappa_0/sigma_kappa/z_kappa/kappa_model` strictly behind `include_model_horizon_slopes=True`). When `include_accuracy_submodel=False` and `include_compute_submodel=True`, `build_agent_midas_model` builds **ONLY** the hierarchical right-censored LogNormal duration likelihood (`pm.logp` for `event==1`, `pm.logccdf` for `event==0`) over `Borough` (`model`), `Agency` (`scaffold`), `Complaint Type` (`task_id`), and `X_dur_cov` (cyclical `sin/cos(2π·created_hour/24)` + 6 `day_of_week` indicators directly inside the duration predictor!) — **omitting the binary accuracy likelihood completely**.
  - **Frozen Headline Diagnostics Gate (exact `agent_midas.py` RV names):** `["mu_tok", "sigma_tok", "sigma_psi", "sigma_task_tok", "beta_tok_scaffold", "beta_dur_cov"]`.
- **Comparators, Scoring & Margin Convention:**
  - Summary baseline: Naive uncensored per-borough LogNormal MLE fit on closed training requests only (`event==1`, dropping censored requests), **evaluated on ALL held-out test requests under the exact same censored log-density function** (directly quantifying censoring bias!).
  - Primary domain comparator: Right-censored L2-penalized LogNormal AFT MLE (`scipy.optimize.minimize` on exact censored LogNormal NLL with `Borough + Agency + Complaint Type + created_hour/DOW`, tuned via chronological inner validation: months 1–8 train with month-8 administrative censoring vs months 9–10 validation with month-10 censoring, `L2 in [0.01, 0.1, 1.0, 10.0]`; failure -> `INVALID_BASELINE`).
  - Primary score: Exact posterior predictive censored log-density (`log_mean_exp_density_across_draws`, nats/request; `split_seeds=[101]`).
  - **Descriptive Margin Convention (Study Convention — Not an External Operational Minimum):**
    - Primary descriptive margin: **`0.02` nats/request** (geometric mean predictive likelihood ratio $\exp(0.02) \approx 1.0202$).
    - Prespecified sensitivity margin: **`0.05` nats/request** ($\exp(0.05) \approx 1.0513$).
    - Retain continuous $\Delta\text{lpd}$ and paired **calendar-day cluster bootstrap** (block length $L=1$ calendar day keeping all requests created on the same day together; `seed=20261207`, `2000` reps); explicitly label `0.02` / `0.05` nats as a study convention without claiming operational decision-loss optimality.

---

## 3. Bucket C — Fixed Blocked Boundaries & Honest `4/10` Tier II Coverage Accounting

The following six domains remain **fixed blocked boundaries for this frozen DAIRA-20 study** (not claims of permanent scientific impossibility; any future source replacement or ordinal/competing-risk/3-context LKJ engine will be declared as a separate study):

| ID | Tier | Fixed DAIRA-20 Block Boundary |
|---|---|---|
| **`Q4`** | Tier I | Requires a 3-context (Hard/Clay/Grass) opponent-pairwise LKJ manifold builder beyond public 2-context `unified_manifold.py`. |
| **`Q5`** | Tier I | Requires Day-3 landmark clinical survival with multivariable AFT + unresolved clinical censored-lpd margin; out of scope for `v0.2` binary extension. |
| **`Q10`** | Tier I | Original registered URL (`all_summary_stats.tsv`) is metadata only (no algorithm × dataset evaluation matrix) + requires bounded continuous likelihood. |
| **`U1`** | Tier II | Registered `WestlakeNLP/Review-5K` is gated/login-required and public OpenReview dumps lack persistent cross-paper reviewer IDs. |
| **`U5`** | Tier II | Native quarter-point ordinal rating (`1.0–4.0`) requires an ordinal/continuous score likelihood rather than silent binary dichotomization. |
| **`U7`** | Tier II | Animal shelter stay involves explicit competing risks (Adoption / Transfer / RTO / Euthanasia-Died) outside single-event right-censored LogNormal. |

### Exact Tier II Denominator & Majority Rule Accounting (Fixed 10-Domain Roster)

| Tier II Status Under Frozen DAIRA-20 Scope | Domains | Count |
|---|---|---:|
| Permanently quarantined exploratory pilot (`exploratory_pilot_accessed`) | `U2, U4, U10` | 3 |
| Fixed blocked boundary (`blocked`) | `U1, U5, U7` | 3 |
| Confirmatory-eligible Tier II (`U3` in `v0.1.1`; `U6, U8, U9` in `v0.2`) | `U3, U6, U8, U9` | 4 |
| **Total Fixed Tier II Denominator** | **`U1..U10`** | **10** |

**Mandatory Reporting Statement (Carried Verbatim into Final DAIRA-20 Report):**
> *"The original Tier II 6/10 majority claim is not demonstrated; the frozen scope permits at most four eligible confirmations (`U3, U6, U8, U9`)."*

Scope/access non-evidence (`3` pilot + `3` blocked) is reported separately from observed predictive `LOSS`, and eligible-only confirmatory performance (`k / 4`) is reported strictly as a secondary rate with its own explicit denominator.

---

## 4. Phase 3 Implementation & Audit Sequence

1. **Now (R03 Bounce):** Submit this pre-data specification (`DAIRA20_PHASE3_PLAN_V0_2.md`) to Mira alongside the closed `R02-F01..F05` repairs, Upgrade #4, and honest Cannon 2 Run-1 receipt.
2. **After Mira R03 Audit Feedback:**
   - Implement `v0.2` opt-in `X_cov` + `include_accuracy_submodel` in `agent_midas.py` and `design.py` with full synthetic parity tests (zero Bucket A/B data opened during engine development).
   - Build Bucket A (`Q7, Q8, Q9, U9`) and Bucket B (`U8, U6`) runners + synthetic failure-path tests, run a local Mira-Bouncer pre-audit, and freeze the pre-data commit before fetching Bucket A/B snapshots.
   - Execute Phase 3 (`v0.2`) cleanly with complete snapshot SHA-256 receipts and version-separated reporting.
