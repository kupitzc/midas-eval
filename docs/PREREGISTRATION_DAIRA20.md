# DAIRA-20: Pre-Registered Domain-Agnostic Inference Robustness Audit (`midas-eval`)

> **Amendment Notice (`v1.1`, December 7, 2026):** This original v1.0 protocol text is preserved verbatim as frozen at Git commit [`d3508d0`](https://github.com/kupitzc/midas-eval/commit/d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f). Following an independent preregistration audit and an initial 4-domain engineering pilot (`Q1, U2, U4, U10`), all governing contracts, rubric bands, readiness statuses, and data-access disclosures are superseded by [**DAIRA-20 Amendment v1.1**](DAIRA20_AMENDMENT_V1_1.md) and [**Access & Deviations Log**](DAIRA20_ACCESS_AND_DEVIATIONS.md).

**Author:** Colin N. Kupitz, Ph.D.  
**Status:** **SUPERSEDED BY AMENDMENT v1.1 (ORIGINAL v1.0 CHECKPOINT `d3508d0` PRESERVED)**  
**Pre-Registration Date:** December 7, 2026  
**Repository & Engine Scope:** Public `midas-eval` v0.1 (`PyMC 6 + Rust nutpie + Numba WienerFPT`, Apache-2.0)  
**Machine-Readable Registry:** [`docs/daira20_registry.json`](daira20_registry.json)

---

## 1. Scientific Motivation & Pre-Committed Epistemology

Good science requires **pre-committing to the test bed, estimands, comparators, and failure boundaries *before* looking at confirmatory outcomes.** This Git commit timestamps our complete 20-domain protocol prior to downloading, fitting, or inspecting held-out results on any of the 20 datasets below.

`midas-eval` was built for frontier AI evaluations—where sparse entity $\times$ task overlap, heterogeneous contexts/scaffolds, right-censored time or compute budgets, rater/judge biases, and speed–accuracy trade-offs regularly break naive leaderboard averages. Those measurement pathologies, however, are **not unique to AI**. They appear wherever complex generative processes get compressed into summary tables.

To stress-test the **domain-agnostic inference robustness** of `midas-eval`'s four public modeling engines—without cherry-picking wins or hiding misses—we partition 20 real, openly accessible, login-free public datasets into two equal tiers:

1. **Tier I — 10 Quantitatively Mature Fields (*The Calibration & Hygiene Bench*, `Q1`–`Q10`):**  
   Fields with decades of specialized statistical, econometric, psychometric, or physical-modeling SOTA.
   - **Pre-committed expectation:** We do **not** expect a generic hierarchical measurement package to systematically outperform bespoke domain SOTA. Tying or landing within a small margin of bespoke SOTA—while maintaining clean MCMC convergence, calibrated predictive intervals, and occasionally flagging modeling-hygiene issues (sparse bipartite overlap, right-censoring truncation, confound leakage)—is a strong robustness win. Where bespoke domain structure (e.g., spatiotemporal dynamics or deep nonlinear feature interactions) clearly beats `midas-eval`, we will **document that boundary explicitly and preserve every miss.**
2. **Tier II — 10 Quantitatively Under-Informed / Summary-Stat-Bound Fields (*The Discovery & Decision-Error Bench*, `U1`–`U10`):**  
   Eclectic, real-world domains where practitioners, judges, policymakers, or communities still overwhelmingly make rankings, pricing, editorial, or resource-allocation decisions from **raw averages, uncalibrated reviewer scores, trimmed means, raw win/pass rates, or uncensored mean durations**—often ignoring the generative process creating the observations.
   - **Pre-committed expectation:** Across a clear majority of Tier II domains, `midas-eval` should meaningfully outperform naive summary baselines on proper out-of-sample scoring rules (`log-loss`, `Brier`, `MAE/RMSE`, `ECE`) and/or expose **decision-relevant rank reversals or structural biases** (rater harshness, national/in-group self-preference, position drift, right-censoring understatement, or selection confounding).

---

## 2. Public `midas-eval` Engines Under Audit

Every domain maps strictly onto one or more of the **existing public Apache-2.0 engines** in `src/midas_eval/` (with zero private extensions and zero raw third-party data bundled in git):

| Code | Public Module (`src/midas_eval/`) | Core Generative Mechanism |
|---|---|---|
| **Engine A** | `design.py` + `models/agent_midas.py` | Pre-fit bipartite connectedness audit + Hierarchical Sparse IRT (entity $\times$ context/scaffold $\times$ family $\times$ item + difficulty slope) + optional **exact right-censored duration/resource submodel (`pm.logccdf`)**. |
| **Engine B** | `models/judge_bt_midas.py` | Hierarchical Pairwise Bradley–Terry / Rater Decomposition separating latent skill ($\theta_A - \theta_B$) from **order/position bias ($\beta_{\text{pos}}$)**, **superficial covariate bias ($\beta_{\text{len}}, \beta_{\text{fmt}}$)**, **in-group/self-preference ($\beta_{\text{self}}$)**, and **rater sharpness ($\kappa_j$)**. |
| **Engine C** | `models/human_ai_wdm.py` + `models/fast_wiener_op.py` | Fused Numba Navarro–Fuss **Hierarchical Wiener First-Passage-Time Diffusion (`WienerFPT`)** decomposing binary choice + continuous latency into **evidence drift ($\delta$)**, **response caution ($\alpha$)**, **starting-point bias ($\beta$)**, and **non-decision time ($\tau$)**. |
| **Engine D** | `models/unified_manifold.py` | Coupled Multi-Context Latent Manifold (`LKJCholeskyCov`) pooling entities sparsely observed across heterogeneous regimes to recover **cross-context transfer correlation ($\rho$)**, **general capability ($g$)**, **context specialization ($\Delta$)**, and **zero-shot cross-context imputation**. |

---

## 3. Tier I — 10 Quantitatively Mature Fields (`Q1`–`Q10`)

| ID | Field | Open Dataset & Direct Public Source | Engine(s) | Generative Process Question & Estimand | Comparators (Naive vs. Domain SOTA) | Holdout / Split Rule |
|---|---|---|---|---|---|---|
| **Q1** | **Cognitive Psychophysics / Decision Neuroscience** | **Cavanagh et al. (2011, *Nat. Neurosci.*) Conflict RT + Choice** (`hddm-devs/hddm`: `cavanagh_theta_nn.csv`) | **Engine C (`WienerFPT`)** | Decompose human conflict-trial accuracy + RT into trial-level boundary separation ($\alpha_{\text{conflict}}$), drift rate ($\delta$), starting bias ($\beta$), and $\tau$. | *Naive:* Mean RT & raw % accuracy by condition. *Domain SOTA:* Published HDDM/EZ-diffusion parameter recovery & 5-fold subject-stratified RT+choice log-likelihood. | 5-fold stratified within-subject trial holdout; seeds `101, 202, 303`. |
| **Q2** | **Educational & Psychological Psychometrics (IRT)** | **Verbal Aggression (`VerbAgg`) Item-Response Matrix** (`Rdatasets/lme4/VerbAgg.csv`, 316 persons $\times$ 24 items = 7,584 responses) | **Engine A + `design.py`** | Recover latent person ability ($\theta_p$) and item/facet difficulty ($\delta_i$) under `20%` and `50%` masked response sparsity. | *Naive:* Unpooled raw person pass rate & item mean. *Domain SOTA:* Standard empirical-Bayes 1PL/Rasch / mixed-effects logistic (`GLMM` / `py-irt`-style baseline). | Random `(person, item)` cell masking at `20%` & `50%` observed; seeds `101, 202, 303`. |
| **Q3** | **Competitive Chess Rating Theory (Elo / Glicko)** | **Lichess Public Decisive Games** (`rfordatascience/tidytuesday`: `2024-10-01/chess.csv`, ~20k games) | **Engine B (`judge_bt_midas`)** | Separate latent player skill from White first-move advantage ($\beta_{\text{pos}}$) and time-control/increment sharpness ($\kappa_{\text{tc}}$). | *Naive:* Raw player win rate. *Domain SOTA:* Pre-game Lichess Glicko-2 rating difference logistic model. | Chronological 70/30 game split (no future leakage). |
| **Q4** | **Multi-Surface Professional Tennis Analytics** | **ATP Tour Matches (2022–2024, Hard / Clay / Grass)** (Sackmann archive: `Kadantte/tennis_atp` / HF `Aneeshers/tennis-sackmann-archive`) | **Engine B + Engine D (`unified_manifold`)** | Jointly estimate Hard $\times$ Clay $\times$ Grass latent player skill via coupled LKJ manifold; test zero-shot Grass prediction for players masked on Grass. | *Naive:* Overall season W/L %. *Domain SOTA:* Surface-specific Elo / ATP ranking logistic baseline. | Chronological 2022–2023 train → 2024 holdout + 20% Grass-player masking test. |
| **Q5** | **Clinical Biostatistics & Hospital Survival Analysis** | **SUPPORT2 Critically Ill Multi-Center Survival** (UCI ID `880` / `sahirbhatnagar/sail`: `support2.csv`, 9,105 patients) | **Engine A (Binary + `pm.logccdf` Right-Censoring)** | Jointly model mortality and exact right-censored survival time (`d.time`) across disease classes adjusting for baseline physiological severity (`sps`/`aps`). | *Naive:* Raw disease-class mortality rate & uncensored mean survival time. *Domain SOTA:* Cox Proportional Hazards + penalized logistic regression. | Stratified 5-fold patient holdout (`80/20`); seeds `101, 202, 303`. |
| **Q6** | **Evidence-Based Medicine — Network Meta-Analysis** | **Cipriani et al. (2018, *The Lancet*) 21-Antidepressant NMA** (Mendeley Data `10.17632/83rthbp8ys.2`, 522 RCTs, 116,477 patients) | **Engine A + `design.py`** | Audit sparse `drug × trial` bipartite connectedness (`design.py`), estimate drug efficacy & dropout logits via indirect bridges, and reproduce published rank hierarchy. | *Naive:* Raw pooled response % per drug (ignoring trial baseline heterogeneity!). *Domain SOTA:* Published frequentist/Bayesian random-effects NMA odds ratios (Cipriani 2018). | 5-fold arm-level holdout + Spearman rank correlation vs. published *Lancet* NMA ORs. |
| **Q7** | **Industrial Reliability & Predictive Maintenance** | **UCI AI4I 2020 Predictive Maintenance** (`archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv`, 10,000 cycles) | **Engine A (Hierarchical Failure + Load/Wear Slope)** | Model binary machine failure across quality tiers (`L/M/H`) with continuous tool-wear & torque/thermal stress covariates. | *Naive:* Raw failure rate by quality tier. *Domain SOTA:* Regularized logistic & Gradient Boosted Trees (GBDT) calibrated probabilities. | Stratified 5-fold holdout; seeds `101, 202, 303`. |
| **Q8** | **Meteorology & Multi-Station Probabilistic Verification** | **Australian Bureau of Meteorology Multi-Station Rain** (`weatherAUS.csv`, 49 stations, chronological split) | **Engine A (Hierarchical Station Calibration)** | Pool rain-tomorrow probability across 49 heterogeneous stations adjusting for humidity/pressure/sunshine covariates; measure Brier & ECE gains. | *Naive:* Station climatology base rate & unpooled per-station logistic regression. *Domain SOTA:* Pooled nonlinear GBDT / Spline-GAM weather verifier. | Strictly chronological split (last 20% of dates held out across all 49 stations). |
| **Q9** | **Quantitative Credit Risk & Consumer Default** | **UCI Default of Credit Card Clients** (UCI ID `350`, 30,000 accounts) | **Engine A (Hierarchical Cohort PD + Repayment Slope)** | Pool default probability across credit-limit/education/age cohorts with continuous recent-delinquency & utilization trajectories. | *Naive:* Unpooled cohort default rate. *Domain SOTA:* L2 Logistic Regression & Gradient Boosted Trees (XGBoost/HistGBDT). | Stratified 5-fold holdout; seeds `101, 202, 303`. |
| **Q10** | **Tabular ML / AutoML Meta-Evaluation** | **OpenML / PMLB Multi-Dataset Classifier Matrix** (`EpistasisLab/pmlb` + OpenML-CC18 public algorithm $\times$ dataset accuracy matrix) | **Engine A + Engine D** | Predict held-out algorithm performance across datasets from `20%` sparse observed cells; measure rank recovery and cross-regime correlation. | *Naive:* Mean observed accuracy across unequal dataset subsets. *Domain SOTA:* Matrix-factorization / standard 2PL IRT baseline. | Repeated random cell masking (`20%`, `50%` observed); seeds `101, 202, 303`. |

---

## 4. Tier II — 10 Summary-Stat-Bound / Under-Quantified Fields (`U1`–`U10`)

| ID | Field | Open Dataset & Direct Public Source | Engine(s) | Broken Summary-Stat Habit | Generative Process Question & Decision-Error Target |
|---|---|---|---|---|---|
| **U1** | **Academic Peer Review Governance (ML Conferences)** | **OpenReview ICLR Peer Reviews** (HF `WestlakeNLP/Review-5K` / `smallari/openreview-iclr-peer-reviews`) | **Engine A + Engine B (`judge_bt_midas`)** | Accepting/rejecting papers via raw unweighted average of 3–4 uncalibrated reviewers (`mean(scores)`). | Audit sparse `reviewer × paper` graph (`design.py`); decompose true paper quality from **reviewer harshness**, **confidence sharpness ($\kappa$)**, and **review/paper length bias**; quantify how many borderline accept/reject decisions flip! |
| **U2** | **Olympic Aesthetic Judged Sports (Figure Skating)** | **ISU Judge-by-Judge Protocol Scores** (`BuzzFeedNews/figure-skating-scores`: `performances.csv`, `judge-scores.csv`) | **Engine B (`judge_bt_midas`)** | Trimmed mean ("drop high & low") assumed to erase nationalistic judging bias and skate-order drift. | Estimate exact **same-country self-preference ($\beta_{\text{self}}$)**, **start-order position bias ($\beta_{\text{pos}}$)**, and **judge sharpness ($\kappa_j$)** on head-to-head skater comparisons within events; quantify medal/podium rank reversals! |
| **U3** | **International Cultural Voting (Eurovision)** | **Eurovision Song Contest Jury & Televote Results** (`TidyTuesday`: `2022-05-17/eurovision.csv`) | **Engine B + Engine D (`unified_manifold`)** | Treating raw summed points as pure song quality while ignoring running order and jury-vs-public splits. | Quantify **running-order "death-slot" bias ($\beta_{\text{pos}}$)** & host/regional effects; fit coupled **Jury $\times$ Televote LKJ manifold** ($\rho_{\text{jury,tele}}$ and Jury-bait vs. Crowd-pleaser $\Delta$)! |
| **U4** | **Specialty Coffee Sensory Cupping (Q-Grading)** | **Coffee Quality Institute (CQI) Arabica Database** (`jldbc/coffee-quality-database`: `arabica_data_cleaned.csv`) | **Engine A + `design.py`** | Auction pricing and "best origin" rankings based on raw 0–100 cupping averages across sparse certifiers. | Run `design.py` on `certifier_body × country_of_origin`; separate latent origin/processing-method quality from **certifier-body leniency** and **altitude confounding**; measure Top-10 origin rank reversals! |
| **U5** | **Artisanal Food / Craft Chocolate Judging** | **Flavors of Cacao Chocolate Bar Ratings** (`TidyTuesday`: `2022-01-18/chocolate.csv`, 2,530 bars) | **Engine A (Hierarchical Maker $\times$ Bean Origin)** | Ranking "best origins" and "best chocolate makers" by raw average star scores across tiny unequal samples. | Separate **chocolate-maker craft ($\theta_m$)** from **bean-origin terroir ($\delta_o$)** and **cocoa-% difficulty/preference curve**; test OOS log-loss & rank shrinkage on low-$n$ flukes! |
| **U6** | **Municipal Civic Operations (311 Service Equity)** | **NYC Open Data 311 Service Requests** (Socrata CSV `erm2-nwe9`, recent fixed 12-month window) | **Engine A (IRT + `pm.logccdf` Right-Censoring)** | Cities report "average days to close" by silently **dropping still-open (right-censored!) tickets** and ignoring complaint-mix difficulty. | Jointly model SLA resolution pass/fail and **exact right-censored duration** across `agency × borough × complaint_type`; quantify how much uncensored averages understate true wait times and distort borough equity rankings! |
| **U7** | **Animal Shelter Operations & Rescue Triage** | **Austin Animal Center Intakes & Outcomes** (Socrata CSVs `pyqf-r2dc` + `gsvs-ypi7`) | **Engine A (Outcome IRT + `pm.logccdf` Stay-Length Censoring)** | Evaluating shelters on raw "Live Release %" and raw average stay length, ignoring intake-severity mix & censored long-stay animals. | Separate live-adoption probability and **right-censored length-of-stay** across `intake_condition × age × species/breed × season`; identify where naive stay averages systematically misread rescue bottlenecks! |
| **U8** | **Municipal Food-Safety & Restaurant Grading** | **NYC DOHMH Restaurant Inspections** (Socrata CSV `43nn-pn8j`) | **Engine A + `design.py`** | Treating binary window grades ("A" vs. "B") as pure kitchen cleanliness without adjusting for cuisine complexity, re-inspection truncation, or borough variance. | Separate latent restaurant compliance from **cuisine-complexity difficulty**, **inspection-stage censoring/re-inspection**, and **borough effects**; quantify OOS Grade-A prediction lift! |
| **U9** | **Criminal Justice Risk-Score Auditing (Pretrial)** | **ProPublica COMPAS Recidivism Data** (`propublica/compas-analysis`: `compas-scores-raw.csv` + outcome tables) | **Engine A + Engine B (Calibration & Bias Decomposition)** | Relying on raw risk deciles or unadjusted group base rates without separating discrimination sharpness ($\kappa$) from intercept/threshold shifts. | Audit calibration (`ECE`), discrimination sharpness ($\kappa$), and subgroup intercept shifts after controlling for prior-record & charge-severity covariates—illustrating why accuracy-only headlines hide process divergence! |
| **U10** | **Competitive Speedrunning & World-Record Dynamics** | **Mario Kart 64 World Record History** (`TidyTuesday`: `2021-05-25/records.csv` + `drivers.csv`) | **Engine A (`pm.logccdf` Active WR Censoring) + Engine D (Shortcut $\times$ Non-Shortcut Manifold)** | Ranking "GOAT players" by raw WR tally, ignoring track competitiveness, PAL/NTSC hardware shifts, shortcut specialization, and **unbroken (right-censored!) active WRs**. | Fit coupled **Shortcut $\times$ Non-Shortcut latent player manifold** ($\rho, g, \Delta$) + **exact right-censored WR survival-duration model**; measure GOAT rank shifts vs. raw WR counts! |

---

## 5. Pre-Committed Evaluation Protocol, Stopping Rules & Failure Criteria

Per reproducible-research standards, every domain `d` in `{Q1..Q10, U1..U10}` executes under the **exact same locked protocol**:

1. **Pre-Fit Audit Gate (`design.py`):** Every dataset first passes through bipartite connectedness, missingness, and right-censoring inspection. Any disconnected component, zero-variance stratum, or upstream data corruption is logged verbatim before fitting.
2. **MCMC Convergence Gate (`nutpie`):** Default `4 chains × 1,000 tune + 1,000 draws` (adjustable only downward/upward with explicit logging if wall-clock exceeds `10 min` per fit). A fit passes convergence iff $\max \hat{R} \le 1.02$, bulk/tail ESS $\ge 200$ on headline estimands, and `divergences == 0` (if non-zero divergences persist after standard non-centered reparameterization, the failure is **preserved and reported**, never hidden!).
3. **Proper Scoring & Decision Metrics (Held-Out Only):**
   - **Primary probabilistic accuracy:** Held-out **Log-Loss** (binary / pairwise / joint RT+choice) and **Brier Score** + **Expected Calibration Error (ECE, 10 bins)** (or censored log-likelihood / C-index / MAE on duration submodels).
   - **Decision / Ranking Impact:** Top-decile (or Podium / Top-10 / Borderline-Accept) **Rank-Reversal Rate** and Spearman $\rho$ between naive summary rankings and `midas-eval` posterior rankings, plus posterior probability $P(\text{reversal} > 0)$ for headline swaps.
4. **Pre-Committed Classification Rubric (Locked Before Seeing Outcomes):**
   - **`STRONG WIN`:** `midas-eval` beats naive baseline by $\ge 5\%$ held-out log-loss (or $\ge 15\%$ MAE/calibration reduction) **and** uncovers a statistically crisp generative/decision shift ($P(\text{effect} > 0) \ge 0.95$, or $\ge 10\%$ top-decile/podium rank reversal).
   - **`CALIBRATION / HYGIENE WIN`:** Matches domain SOTA within $\pm 2\%$ relative log-loss (or beats naive baseline on calibration/uncertainty) while passing convergence and surfacing real design-overlap, censoring, or bias diagnostics.
   - **`TIE / NEUTRAL`:** Within $\pm 2\%$ of naive summary baseline with no material rank shifts or structural bias detected (meaning naive summaries were already sufficient in that domain!).
   - **`MISS / BOUNDARY`:** Lags naive baseline or domain SOTA by $> 5\%$ relative log-loss, OR fails clean MCMC convergence, OR exposes a structural mismatch (e.g., strong nonlinear interactions or spatial autocorrelation outside additive/hierarchical MIDAS). **All misses are kept in the final scorecard and celebrated as honest map-boundary discoveries.**

---

## 6. Phased Execution Plan (Same-Day Rollout)

Raw fetched datasets live strictly inside `.gitignore`d `data/raw/daira20/<id>/` (never committed to git). Scripts live under `scripts/daira20/` and write reproducible metrics summaries to `docs/daira20_results/` once approved.

- **Wave 1 — 4-Engine End-to-End Pilot (Fastest High-Signal Slice):**  
  `Q1` (Cavanagh Psychophysics · **Engine C**), `U2` (Olympic Figure Skating · **Engine B**), `U4` (CQI Specialty Coffee · **Engine A + `design.py`**), `U10` (Mario Kart 64 · **Engine D + Censoring**).  
  *Goal:* Prove all 4 engines, unified scoring harness, and provenance downloader run cleanly end-to-end.
- **Wave 2 — Full Tier II Discovery Sweep (`U1`, `U3`, `U5`, `U6`, `U7`, `U8`, `U9`):**  
  Run the remaining 7 under-quantified domains (OpenReview ICLR, Eurovision, Craft Chocolate, NYC 311, Austin Animal Shelter, NYC Restaurants, COMPAS).
- **Wave 3 — Full Tier I Calibration Sweep (`Q2`–`Q10`):**  
  Run the remaining 9 quantitatively mature benchmarks (`VerbAgg`, Lichess Chess, ATP Tennis, SUPPORT2 Survival, Cipriani *Lancet* NMA, AI4I Maintenance, Australian Rain, UCI Credit Default, PMLB AutoML).
- **Wave 4 — Cross-Domain Synthesis (`docs/POST_04_DAIRA20_ROBUSTNESS_AUDIT.md`):**  
  Compile the complete 20-domain scorecard (wins, ties, hygiene catches, and honest misses/boundaries), generate one unified 20-domain overview figure, and cross-link from `README.md` and `DATA_PROVENANCE.md`.

---

## 7. Upstream Data Licensing Hygiene

Consistent with [`DATA_PROVENANCE.md`](../DATA_PROVENANCE.md), `midas-eval`'s Apache-2.0 license applies strictly to original code, scripts, and documentation. None of the 20 upstream datasets are redistributed inside this repository; each script downloads upstream data on demand into `.gitignore`d `data/raw/daira20/` under its respective upstream license.
