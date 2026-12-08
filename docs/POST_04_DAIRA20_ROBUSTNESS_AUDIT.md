# DAIRA-20: A Pre-Registered 20-Domain Robustness Audit of `midas-eval` — With Separately Versioned `v0.3` Compression, Marginalization, and Residual-Stacking R&D

**Author:** Colin N. Kupitz, Ph.D.  
**Date:** December 8, 2026  
**Repository:** [`kupitzc/midas-eval`](https://github.com/kupitzc/midas-eval) (`Apache-2.0`)  
**Companion Executive Brief (2–3 Pages):** [`docs/DAIRA20_EXECUTIVE_HIGHLIGHTS.md`](DAIRA20_EXECUTIVE_HIGHLIGHTS.md) · [Executive PDF](reports/DAIRA20_Executive_Highlights_Packet.pdf) · [Full Report PDF](reports/DAIRA20_Full_Technical_Report.pdf)  
**Governing Records:** [`PREREGISTRATION_DAIRA20.md`](PREREGISTRATION_DAIRA20.md) (`d3508d0`) · [`DAIRA20_AMENDMENT_V1_1.md`](DAIRA20_AMENDMENT_V1_1.md) · [`DAIRA20_PHASE3_PLAN_V0_2.md`](DAIRA20_PHASE3_PLAN_V0_2.md) · [`DAIRA20_CONSOLIDATED_RESULTS.md`](DAIRA20_CONSOLIDATED_RESULTS.md) · [`DAIRA20_ACCESS_AND_DEVIATIONS.md`](DAIRA20_ACCESS_AND_DEVIATIONS.md) · [`V03_PROTOTYPE_BENCHMARKS.md`](V03_PROTOTYPE_BENCHMARKS.md)

---

> **Strict Version & Epistemic Boundary:**  
> **Part I (Sections 1–6)** reports the locked, closed **DAIRA-20** audit (`v0.1.1` core engine + `v0.2` opt-in extension, frozen and closed under adversarial audit round `R05` at commit [`1c58b6d`](https://github.com/kupitzc/midas-eval/commit/1c58b6d905b59795cf0129bdff7ebc0fa2d16c41)). All fixed denominators, failed-convergence locks, and quarantined pilot designations stand permanently untouched.  
> **Part II (Section 7)** reports the strictly separate, post-DAIRA-20 exploratory **`v0.3` R&D track** (commits [`c1db00f`](https://github.com/kupitzc/midas-eval/commit/c1db00f) → [`327260b`](https://github.com/kupitzc/midas-eval/commit/327260b)). Nothing in Part II reopens, replaces, or retroactively upgrades any DAIRA-20 outcome.

---

## 1. Executive Abstract & Fixed 20-Domain Accounting

Most statistical packages publish only their winning case studies. **DAIRA-20** (*Domain-Agnostic Inference Robustness Audit*) was designed to do the opposite: pre-register **20 diverse, publicly accessible real-world datasets** across two equal tiers—**10 Tier I Domain-Baseline Benchmarks (`Q1–Q10`)** and **10 Tier II Summary-Baseline Benchmarks (`U1–U10`)**—freeze executable contracts before looking at confirmatory test outcomes, enforce an uncompromising MCMC convergence gate (`max_rhat <= 1.02`, `min_ess_bulk >= 200`, `min_ess_tail >= 200`, `divergences == 0` over all required headline parameters), and publish every tie, every honest predictive loss, every convergence failure, and every blocked scope boundary inside an immutable 20-domain denominator.

### 1.1 Fixed 20-Domain Denominator Ledger (100% Roster Preserved)

| Batch / Disposition Category | Tier I (`Q1–Q10`) | Tier II (`U1–U10`) | Total | Provenance & Eligibility Boundary |
|---|---|---|---:|---|
| **Cannon 2 (`v0.1.1` core engine)** — `VALID_CONVERGED` | `Q2, Q3, Q6`* (`3`) | `—` (`0`) | **3** | Run-1 (`cannon2_summary.json`, based on `c370ce1` + documented adapter/executor changes); bounded `Q6` post-audit rerun (`cannon2_v1_1_2_postaudit.json`) also `VALID_CONVERGED`. |
| **Cannon 2 (`v0.1.1` core engine)** — `CONVERGENCE_FAILED` | `—` (`0`) | `U3` (`1`) | **1** | Locked `CONVERGENCE_FAILED` (`0/15` folds passed; bands `UNAVAILABLE / UNAVAILABLE`). |
| **Cannon 3 (`v0.2` opt-in extension)** — `VALID_CONVERGED` | `Q8, Q9` (`2`) | `U8` (`1`) | **3** | Pre-data frozen at `c39ea1d` prior to Bucket A/B fetch (`cannon3_v02_summary.json`). |
| **Cannon 3 (`v0.2` opt-in extension)** — `CONVERGENCE_FAILED` | `Q7` (`1`) | `U9, U6` (`2`) | **3** | Pre-data frozen at `c39ea1d`; locked `CONVERGENCE_FAILED` (bands `UNAVAILABLE / UNAVAILABLE`). |
| **Wave 1 Engineering Pilot (Permanently Quarantined)** | `Q1` (`1`) | `U2, U4, U10` (`3`) | **4** | `exploratory_pilot_accessed` (`wave1_summary.json`); permanently excluded from untouched confirmatory counts. |
| **Bucket C Fixed Blocked Boundaries (Unaccessed)** | `Q4, Q5, Q10` (`3`) | `U1, U5, U7` (`3`) | **6** | Never downloaded or fitted; retained permanently in the 20-domain denominator (`daira20_registry.json`). |
| **Total Fixed DAIRA-20 Roster** | **10** | **10** | **20** | **100% of registered domains accounted for; zero silent drops.** |

![Figure 19: DAIRA-20 Unified 20-Domain Master Overview and Separate v0.3 R&D Summary](figures/fig19_daira20_20domain_master_overview.png)

### 1.2 Mandatory Tier II Aggregate Ruling (Verbatim Disclosure)

> **The original Tier II 6/10 majority claim is not demonstrated; the frozen scope permits at most four eligible confirmations (`U3, U6, U8, U9`), with `U3` locked `CONVERGENCE_FAILED`.**

Across the fixed 10-domain Tier II roster (`U1–U10`):
- **Scope/access non-evidence (reported separately from predictive `LOSS`):** `3` permanently quarantined Wave 1 pilot domains (`U2, U4, U10`) + `3` fixed blocked boundaries (`U1, U5, U7`).
- **Eligible confirmatory Tier II executions (`4` domains: `U3, U6, U8, U9`):**
  - `1 / 4` converged (**`U8` NYC DOHMH Restaurant Grading**): `VALID_CONVERGED` → **`INTERMEDIATE` vs. Summary (`+3.71% [+2.40%, +4.97%]`)** and **`NEAR-TIE` vs. Sparse L2 (`+0.10% [-0.20%, +0.42%]`)**.
  - `3 / 4` failed the strict MCMC gate (**`U3, U9, U6`**): locked `CONVERGENCE_FAILED` → **`UNAVAILABLE / UNAVAILABLE`**.
- **Confirmatory Tier II `GAIN` vs. Summary count:** **`0 / 10`** (fixed denominator) / **`0 / 4`** (eligible-only secondary rate; `1 / 4` `INTERMEDIATE`, `0 / 4` predictive `LOSS`).

### 1.3 Headline Scientific Takeaways Across DAIRA-20 and Separate `v0.3` R&D

1. **Where additive hierarchical measurement holds its own (DAIRA-20 converged `NEAR-TIE`s):** Across sparse psychometric IRT (`Q2`: `+14.05%` vs. summary, `+0.85%` vs. 1PL Rasch), chronological competitive chess (`Q3`: `+19.22%` vs. summary, `-1.23%` vs. equal-info frozen BT†), clinical network meta-analysis (`Q6` post-audit: `+2.51%` vs. summary, `+0.09%` vs. ridge NMA across `111,073` eligible patients), and high-cardinality restaurant grading (`U8`: `+3.71%` vs. summary, `+0.10%` vs. sparse L2 across `18,038` CAMIS), `midas-eval` converged cleanly and matched equal-information domain baselines within `±1.3%` while surfacing real data-hygiene and graph-connectedness issues.
2. **Where linear/additive hierarchy cleanly loses (DAIRA-20 honest `LOSS` boundaries):** On dense nonlinear tabular domains with strong feature interactions—Australian multi-station rain (`Q8`: `-6.92%` vs. `HistGBDT`) and UCI Taiwanese credit default (`Q9`: `-6.24%` vs. `HistGBDT`)—additive `midas-eval v0.2` tracked L2 logistic regression almost identically (`0.3672` vs. `0.3672`; `0.4551` vs. `0.4548`) and lost decisively to gradient-boosted trees.
3. **Where strict MCMC convergence gates matter most (DAIRA-20 locked `CONVERGENCE_FAILED`):** Four of ten confirmatory runs (`Q7`, `U3`, `U9`, `U6`) failed the strict zero-divergence / $\hat{R} \le 1.02$ / ESS $\ge 200$ gate despite low descriptive losses on several runs. Locking them `UNAVAILABLE` prevented unvalidated posteriors—including cross-fold mixture quantiles on `U9` and unconverged panel-sharpness chains on `U3`—from masquerading as confirmed findings.
4. **What separate exploratory `v0.3` R&D established (Part II, post-DAIRA-20):**
   - **Lossless sufficient-statistic compression** (exact Binomial aggregation and exact log-space `(n, mean_z, sse_z)` uncensored LogNormal compression, verified to $\le 10^{-10}$ on both `logp` and `dlogp`) is an unconditional production win: `13.6×` end-to-end ESS/sec on synthetic 46.7k NMA trials, and `28,485 → 13,607` unique cells (`2.09×`) on real `U6` NYC 311 with a valid zero-divergence Attempt-2 fit in `86.7s` (`test_lpd = -3.74415`).
   - **Closed-form Sherman–Morrison Gaussian random-intercept marginalization** delivers `3.1–20.9×` ESS/sec on synthetic uncensored LogNormal hierarchies (`T = 50..4,000`), while **fixed-node Gauss–Hermite quadrature has sharp, testable limits**—excelling on 2-parameter sparse binary residual stacking (`U8`, `|Δlogp(K=31 vs K=63)| = 2.50 × 10⁻⁸` nats) yet failing catastrophically on heavy per-group right-censoring (`U6`, `13.06`-nat error at `K=31`) and losing wall-clock to well-conditioned non-centered `nutpie` on multi-parameter sparse Bernoulli.
   - **Cross-fitted GBDT + hierarchical residual stacking** (`logit(p_i) = logit(p_hat_GBDT) + mu_res + alpha_g`) separates nonlinear feature modeling from sparse entity pooling: in nested date-blocked retrospective demos, it beat `HistGBDT(X)` by `+1.85%` on dense `Q8` (while trailing `HistGBDT(X + Station)` by `-3.84%`) and achieved the lowest recorded NLL (`0.2482`) on sparse high-cardinality `U8`, beating `HistGBDT(X + TargetEnc)` by `+1.22% [+0.10%, +2.37%]` (exploratory; interval vs. Sparse L2 crosses zero at `+0.32% [-0.09%, +0.75%]`).

---

## 2. Protocol Architecture, Amendment v1.1 & Adversarial Self-Auditing

### 2.1 Original Preregistration (`d3508d0`) and Why Amendment v1.1 Was Necessary

On December 7, 2026 (`10:38:56 AM PT`, commit [`d3508d0`](https://github.com/kupitzc/midas-eval/commit/d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f)), we froze the original 20-domain DAIRA-20 roster (`PREREGISTRATION_DAIRA20.md` + `daira20_registry.json`) mapping 20 public domains onto `midas-eval`'s four Apache-2.0 Bayesian engines (`Engine A`: sparse IRT + exact right-censored `pm.logccdf` duration; `Engine B`: hierarchical pairwise judge Bradley–Terry; `Engine C`: fused Numba `WienerFPT` diffusion; `Engine D`: coupled LKJ-Cholesky multi-context manifold).

Immediately after running an initial 4-domain engineering pilot (`Q1, U2, U4, U10`), a separate-context AI-assisted methodological audit exposed eight genuine operational weaknesses in the v1.0 outline: contradictory single-verdict labels, scale-dependent percentage NLL bands on continuous densities, compound endpoints, an unquantified Tier II "clear majority" claim, silent binary integer truncation on ties (`0.5 → 0`), unstated source-level splitting rules, open-ended runtime retries, and unverified upstream dataset boundaries.

Rather than quietly editing v1.0, **Amendment v1.1** (`db895e3`) preserved `d3508d0` verbatim, permanently quarantined Wave 1 (`Q1, U2, U4, U10`) as `exploratory_pilot_accessed`, and locked five hard structural guarantees enforced by [`scripts/daira20/validate_registry.py`](../scripts/daira20/validate_registry.py):

1. **Five Orthogonal Scorecard Columns:** `execution_status`, `vs_summary_band`, `vs_domain_band`, `diagnostics`, and `ranking_sensitivity`—never collapsed into one conflicting verdict label.
2. **Single Proper Primary Scoring Rule & Unit-Invariant Margins:**
   - Binary/discrete proper NLL relative gain $r = (L_0 - L_m)/L_0$: `GAIN` ($r \ge 0.05$), `NEAR-TIE` ($|r| \le 0.02$), `LOSS` ($r < -0.05$), `INTERMEDIATE` (all remaining finite values), always paired with original-unit / cluster bootstrap 95% CIs (`seed=20261207`, `2,000` replicates) and marginal posterior predictive probabilities ($\bar{p}_i = \frac{1}{S}\sum_s p_i^{(s)}$ before taking logarithms).
   - Continuous/censored predictive density: unit-invariant absolute $\Delta\text{lpd}$ in nats/observation via $\text{lpd}_i = \log(\frac{1}{S}\sum_s p(y_i \mid \theta^{(s)}))$ against pre-declared study-convention margins (`0.02` primary / `0.05` sensitivity nats on `U6`).
3. **Finite Convergence-Only Retry Schedule with Spawned Hard Deadlines:**
   - Attempt 1: `4 chains × (1,000 tune + 1,000 draws)`, `target_accept=0.90`, `seed=20261207`, hard wall-clock cap `600s` (compile + sample). If Attempt 1 hits `RUNTIME_CAPPED`, terminate immediately without retry.
   - Attempt 2 (triggered *only* by convergence failure on registered headline parameters, never by held-out score): `4 chains × (1,500 tune + 1,000 draws)`, `target_accept=0.95`, `seed=20261208`, hard wall-clock cap `900s`.
   - Strict gate (`R02-F02`): every registered headline variable must exist and be finite, with $\max \hat{R} \le 1.02$, bulk ESS $\ge 200$, tail ESS $\ge 200$, and `divergences == 0`. Failure on Attempt 2 locks `CONVERGENCE_FAILED` and sets primary bands to `UNAVAILABLE`.
4. **Source-Level Split Integrity & Administrative Censoring:** Original observational units (trials, games, ballots, patients, accounts, dates) are split before any pairwise expansion, imputation, scaling, or threshold fitting; chronological survival training sets administratively re-censor active records at the training cutoff $t^*$.
5. **Backwards-Compatible Engine Upgrades (`src/midas_eval/`):** Post-pilot and pre-Cannon-3 upgrades landed with strict `default=False` / exact `atol=1e-12` backwards-compatibility tests: fail-fast binary/tie guards (`judge_bt_midas.py`, `unified_manifold.py`), opt-in `ZeroSumNormal` judge sharpness (`kappa_identifiability="zero_sum"`), right-censored follow-up cap preservation (`design.py`), Ratcliff–Tuerlinckx uniform lapse mixture with analytical gradients (`fast_wiener_op.py`, `wiener_fpt.py`), opt-in sufficient-Binomial pairwise aggregation (`use_binomial_aggregation=True`, Upgrade #4), and `v0.2` opt-in `X_cov` / duration-only `X_dur_cov` predictors (`agent_midas.py`, `schema.py`).

### 2.2 Review Provenance & Mira Bouncer `0.1.2` Boundary

Throughout DAIRA-20 and `v0.3`, fast exploration was paired with repeated separate-context AI-assisted adversarial reviews (`DAIRA20 R01–R05`, `V03-PROTO R01–R02`) and fresh task-scoped local pre-audits. Per the provenance policy locked in [`DAIRA20_AMENDMENT_V1_1.md`](DAIRA20_AMENDMENT_V1_1.md) §7 (accepted in `R05`):
- The earlier December 7 review of `d3508d0` was a separate-context AI-assisted review workflow—not an installed-plugin invocation of Mira Bouncer and not independent human peer review.
- Reusable plain-text review skills were packaged subsequently as **Mira Bouncer `0.1.1`** (`635,431` B) and **`0.1.2`** (`mira-bouncer-0.1.2.zip`, `637,682` B, SHA-256 `112b713d227219d8a4ce6a2118cc69235c17044b341b9abea7210b7749a1df64`, commit [`fb0657e4`](https://github.com/kupitzc/kupitzc.github.io/commit/fb0657e4e78994cfc73c79b78d6fadd36b4c0dea)) and read locally as plain-text Markdown skills during the Phase 3 pre-data check prior to `c39ea1d`. These documentation pins make no claim of public directory approval, installed-host testing, or measured defect-capture multipliers; scientific validity rests strictly on the repository's code, tests, and data receipts.

---

## 3. Wave 1 Engineering Pilot (`Q1, U2, U4, U10`) — Permanently Quarantined

Wave 1 (`scripts/daira20/run_wave1.py`, receipt [`docs/daira20_results/wave1_summary.json`](daira20_results/wave1_summary.json)) exercised all four public engines on four real datasets prior to Amendment v1.1. Because these runs informed Amendment v1.1 and engine fixes, **all four domains are permanently quarantined as `exploratory_pilot_accessed`** and never counted as confirmatory wins.

![Figure 13: DAIRA-20 Wave 1 Quarantined Engineering Pilot](figures/fig13_daira20_wave1_pilot.png)

| ID | Field & Scale | Engine | Pilot Convergence | Key Exploratory Diagnostic & Engine Lesson Surfaced |
|---|---|---|---|---|
| **`Q1`** | **Cavanagh et al. (2011) Conflict RT + EEG/DBS** (`3,988` trials, `14` subjects) | Engine C (`WienerFPT`) | `PASS` (`R̂=1.0038`, `ESS=571`, `0` div; EEG `R̂=1.0030`) | Recovered directional conflict drift (`b_v = -0.490`, $P(<0)=1.000$) and DBS×EEG theta reversal (`-0.048`, $P(<0)=0.993$), **but pure WienerFPT trailed unpooled LogNormal RT+choice NLL (`1.6689` vs `1.2927`)** due to heavy clinical RT outliers—directly motivating the opt-in Ratcliff–Tuerlinckx uniform lapse mixture in `fast_wiener_op.py`. |
| **`U2`** | **ISU Figure Skating Protocols** (`97,527` pairs, `257` skaters, `9` fed. groups) | Engine B (`judge_bt`) | **`FAIL`** (`R̂=1.1261`, `ESS=25.9`, `0` div; Ladies subset `R̂=1.073`) | Exposed a severe `sigma_theta × kappa_judge` scale ridge across disconnected disciplines (motivating `kappa_identifiability="zero_sum"`). Exploratory estimates flagged strong same-country (`+213.5` Elo) and skate-order (`+217.6` Elo / 10 slots) signals, held strictly non-confirmatory due to unconverged chains and panel-seat holdouts. |
| **`U4`** | **CQI Arabica Coffee Cupping** (`1,309` lots, `36` countries, `26` certifiers) | Engine A + `design.py` | `PASS` (`R̂=1.0054`, `ESS=956`, `0` div) | `design.py` immediately caught `1` corrupt `0.0`-score row and `23` bogus altitudes (`> 4,000m`); exploratory `≥83.0` binary model reduced 5-fold NLL by `-2.68%` (`0.6130 → 0.5965`) with certifier leniency SD `0.668` vs. country SD `1.002` (`40%` top-5 origin turnover). Permanently pilot due to ad-hoc dichotomization. |
| **`U10`** | **Mario Kart 64 World Records** (`2,334` WRs, `56` active censored, `65` drivers) | Engine A + D (`LKJ`) | Surv `PASS` (`R̂=1.0117`); LKJ **`FAIL`** (`R̂=1.0509`, `ESS=66.6`) | Right-censored active-WR survival shifted median log-duration (`3.640 → 3.756`, `+12.3%`) and halved apparent era decay (`-0.294 → -0.130`). Chronological 2D LKJ failed convergence (`R̂=1.0509`), exposing non-stationary era drift where static player manifolds break down. |

---

## 4. Cannon 2 (`v0.1.1` Core Engine: `Q2, Q3, Q6, U3`) + Bounded `Q6` Post-Audit Rerun

Cannon 2 evaluated the unmodified `v0.1.1` core engines on four pre-data frozen contracts (`c370ce1`). Run-1 (`scripts/daira20/execute_cannon2.py`, executed based on `c370ce1` plus documented in-session adapter/executor edits subsequently committed in `21eaf37`) is preserved verbatim in [`docs/daira20_results/cannon2_summary.json`](daira20_results/cannon2_summary.json). Following Mira's R02/R03 audits, `R02-F01..F05` repairs and Engine Upgrade #4 landed in `v1.1.2`, and **one bounded post-audit `Q6` rerun** was authorized and saved separately in [`docs/daira20_results/cannon2_v1_1_2_postaudit.json`](daira20_results/cannon2_v1_1_2_postaudit.json).

![Figure 14: DAIRA-20 Cannon 2 Confirmatory Outcomes (v0.1.1 & Post-Audit Q6)](figures/fig14_daira20_cannon2_confirmatory.png)

### 4.1 Complete Cannon 2 Scorecard

| Domain | Batch / Provenance | Execution Status | Summary NLL | Equal-Info Domain NLL | MIDAS NLL | vs. Summary Band (95% CI) | vs. Domain Band (95% CI) | Hygiene, Convergence & Provenance Notes |
|---|---|---|---:|---:|---:|---|---|---|
| **`Q2`** VerbAgg IRT (`20%` obs) | C2 `v0.1.1` (Run-1) | **`VALID_CONVERGED`** (`146.0s`) | `0.6502` | `0.5637` *(1PL Rasch)* | **`0.5589`** | **`GAIN`** `+14.05%` `[+12.12%, +16.00%]` | **`NEAR-TIE`** `+0.85%` `[+0.33%, +1.38%]` | `316` persons × `24` items (`7,584` cells), 3 seeds (`101/202/303`). Secondary `50%`-obs diagnostic hit `CONVERGENCE_FAILED` (bands `UNAVAILABLE`). |
| **`Q3`** Lichess Chess (`70/30` chron.) | C2 `v0.1.1` (Run-1) | **`VALID_CONVERGED`** (`180.3s`) | `0.8661` | `0.6912` *(Frozen BT)* | **`0.6997`** | **`GAIN`** `+19.22%` `[+16.56%, +21.80%]`† | **`NEAR-TIE`** `-1.23%` `[-2.05%, -0.48%]`† | `14,782` decisive rated games (`10,347 → 4,435`). Richer-info Glicko ref = `0.6271`. `945` dup `game_id`s cleaned; `v1.1.2` tie-break keeps identical train/test IDs but alters `334` timestamps and shifts `10/4,435` test games across 20-block boundaries (`†` historical Run-1 CIs). |
| **`Q6`** Cipriani NMA (Run-1) | C2 `v0.1.1` (Run-1) | **`VALID_CONVERGED`*** (`128.2s`) | `0.6823` | `0.6663` *(Ridge NMA)* | **`0.6654`** | **`INTERMEDIATE`** `+2.47%` `[+1.95%, +3.02%]` | **`NEAR-TIE`** `+0.13%` `[+0.08%, +0.19%]` | *Preserved verbatim; pre-`R02-F02` omitted `theta` from gate and left `venlafaxine XR/IR` uncollapsed (`24` drugs, `3/15` disconnected folds). |
| **`Q6`** Cipriani NMA (Post-Audit) | C2 `v1.1.2` *(Bounded)* | **`VALID_CONVERGED`** (`216.8s`) | `0.6823` | `0.6658` *(Ridge NMA)* | **`0.6652`** | **`INTERMEDIATE`** `+2.51%` `[+1.98%, +3.06%]` | **`NEAR-TIE`** `+0.09%` `[+0.03%, +0.17%]` | Exact `22` canonical drugs, full `theta` gate (`15/15` folds passed; `14/15` Att 1, `1/15` Att 2), `1,007` test arms (`111,073` patients), secondary count $\Delta\text{lpd} = +2.22$ vs. summary / $+0.40$ vs. domain. All `140` source rows across `64` repeated groups audited in `q6_accepted_arm_map.json` (`63` dose tiers + `1` XR/IR pair `Cunningham1997`, `0` spelling aliases, `0` recorded endpoint conflicts). |
| **`U3`** Eurovision (`2016–2019`) | C2 `v0.1.1` (Run-1) | **`CONVERGENCE_FAILED`** (`3,629.8s`) | `0.5505` | `0.5395` *(Unadj BT)* | `0.5364` *(desc.)* | **`UNAVAILABLE`** *(desc. `+2.56%`)* | **`UNAVAILABLE`** *(desc. `+0.58%`)* | `0/15` folds passed (`max_rhat 1.03–1.17`, `ESS 22–181`, `0` div; root cause not established; locked failed). `R02-F04` audit subsequently caught `2` unflagged conflicting Belarus→Russia 2019 duplicate ballots (`0` vs `1` Jury, `0` vs `12` Televote) across the `336` raw ballots. |

### 4.2 Implemented vs. Unrun Secondary Outputs Ledger (Carried from Amendment §9.1)

No post-R05 resampling was performed on locked Cannon 2 runs. For complete transparency, secondary registry fields that remain unrun are explicitly itemized alongside implemented outputs:

| Domain | Implemented & Logged in `v1.1.2` Receipts | Registered Secondary Outputs Explicitly Unrun / Deferred |
|---|---|---|
| **`Q2`** | `brier_score`, `ece_10bin`, `heldout_nll_50pct_observed` (marked `CONVERGENCE_FAILED` / `UNAVAILABLE` in Run-1) | `person_rank_spearman` (unrun; requires separate post-fit latent-rank script) |
| **`Q3`** | `richer_info_glicko_rating_baseline_nll` (`0.6271`), `brier_score` (`0.2527`), `ece_10bin` (`0.0328`), `draw_rate_diagnostic` (`4.42%`) | `seen_both_players_subset_nll` (unrun in runner; `204` both-seen games logged) |
| **`Q6`** | `joint_binomial_count_delta_lpd_nats_per_arm` (`+2.22 / +0.40`), `drug_study_bipartite_components` (`14/15` connected folds), `q6_accepted_arm_map.json` (`64/64` groups) | `spearman_vs_cipriani2018_or_descriptive`, `brier_score` (unrun in runner) |
| **`U3`** | `ballot_equal_weighted_binary_nll` (`0.5364` desc.), `midas_brier_mean`, `midas_ece_mean` | `kappa_jury_vs_televote_ratio`, `top5_ranking_sensitivity` (blocked on locked `CONVERGENCE_FAILED`) |

---

## 5. Cannon 3 (`v0.2` Opt-In Extension: `Q7, Q8, Q9, U9, U8, U6`) & Fixed Bucket C Boundaries

### 5.1 Pre-Data Freeze (`c39ea1d`) & Local Pre-Audit Catches

Before downloading a single row of Bucket A (`Q7, Q8, Q9, U9`) or Bucket B (`U8, U6`) data, we implemented the opt-in `v0.2` linear covariate (`X_cov`) and duration-only (`include_accuracy_submodel=False`, `X_dur_cov`) extensions with exact `atol=1e-12` backwards-compatibility tests (`58/58` tests passing), ran a fresh local Mira-Bouncer `0.1.2` pre-audit subagent—which caught and fixed four real pre-data defects (`C1`: `U6` DST `closed_date` exclusion; `M1`: `Q8` `p_acc` 3.64 GB memory blowup; `M2`: `RUNTIME_CAPPED` retry precedence; `M3`: `U8` `:id` Socrata pagination tie-breaker)—and froze commit `c39ea1d`. Snapshots were then fetched with SHA-256 receipts (`cannon3_snapshot_receipts.json`, `u8_snapshot_receipt.json`, `u6_snapshot_receipt.json`) and executed directly against `c39ea1d` (`cannon3_v02_summary.json`). *(Provenance limitation disclosed under `R04-F05`: `execute_cannon3.py` ran in two invocations—`Q7/Q8/Q9/U9/U8`, then `U6`—and overwrote a single batch `meta` dict per invocation, retaining only the final `U6` launch args/timestamp and copying fetch-manifest hashes rather than re-hashing at load.)*

![Figure 15: DAIRA-20 Cannon 3 Confirmatory Outcomes (v0.2 Opt-In Extension)](figures/fig15_daira20_cannon3_v02.png)

### 5.2 Complete Cannon 3 Scorecard

| Domain | Tier | Execution Status | Summary Score | Equal-Info Domain Comparator | Secondary Ref | MIDAS `v0.2` Score | vs. Summary Band (95% CI) | vs. Domain Band (95% CI) | Key Diagnostic & Scope Boundary |
|---|---|---|---:|---:|---:|---:|---|---|---|
| **`Q7`** AI4I Maint. *(Synthetic)* | I | **`CONVERGENCE_FAILED`** (`2,310.8s`) | `0.1473` | `0.0487` *(HistGBDT)* | `0.0964` *(L2)* | `0.0964` *(desc.)* | **`UNAVAILABLE`** *(desc. `+34.60%`)* | **`UNAVAILABLE`** *(desc. `-97.98%`)* | Explicitly synthetic Matzka (2020) simulator (`10,000` cycles, `3.39%` fail); `4/15` folds passed (`M=3`, up to `131` div; root cause not established); UDI sequence sensitivity also `CONVERGENCE_FAILED`. |
| **`Q8`** Australian Rain | I | **`VALID_CONVERGED`** (`279.9s`) | `0.5143` | `0.3434` *(HistGBDT)* | `0.3672` *(L2)* | **`0.3672`** | **`GAIN`** `+28.60%` `[+27.08%, +30.08%]` | **`LOSS`** `-6.92%` `[-8.21%, -5.75%]` | Seen-station chronological `t*-1d` (`109,350 → 32,843`, `49` stations, `99` 7-day blocks); `R̂=1.0158, div=0`, `ECE=0.0077`. Honest negative boundary vs. nonlinear trees while matching L2 (`0.3672` vs `0.3672`). |
| **`Q9`** UCI Credit Default | I | **`VALID_CONVERGED`** (`1,575.5s`) | `0.5122` | `0.4283` *(HistGBDT)* | `0.4548` *(L2)* | **`0.4551`** | **`GAIN`** `+11.15%` `[+10.35%, +11.96%]` | **`LOSS`** `-6.24%` `[-6.91%, -5.62%]` | Within-cohort 2005 Taiwanese accounts (`30,000` accounts, 5-fold × 3 seeds); `15/15` folds passed Attempt 1 (`max_rhat=1.0184, div=0`). Honest negative boundary vs. `HistGBDT`, tracking L2 (`0.4548`). |
| **`U9`** ProPublica COMPAS | II | **`CONVERGENCE_FAILED`** (`683.2s`) | `0.6207` | `0.6005` *(Aware L2)* | `0.5998` *(Blind L2)* | `0.5996` *(desc.)* | **`UNAVAILABLE`** *(desc. `+3.40%`)* | **`UNAVAILABLE`** *(desc. `+0.15%`)* | Predictive calibration audit only (`6,172` defendants); `1/15` folds passed (`M=6` race strata incl. `n=11, 31`, up to `211` div). Stored `subgroup_calibration_slopes` are unvalidated cross-fold mixture quantiles supporting **no subgroup inference** (`R04-F01`). |
| **`U8`** NYC DOHMH Grading | II | **`VALID_CONVERGED`** (`417.1s`) | `0.2583` | `0.2490` *(Sparse L2)* | `ECE=0.0066` | **`0.2487`** | **`INTERMEDIATE`** `+3.71%` `[+2.40%, +4.97%]` | **`NEAR-TIE`** `+0.10%` `[-0.20%, +0.42%]` | Retrospective active-at-snapshot conditional A/B/C grading (`158,890` raw violations → `24,708` graded inspections: `19,124 → 5,584`, `16,086` train CAMIS, `64.72%` seen / `35.28%` unseen, `5,541` test clusters). Attempt 2 passed (`R̂=1.0153, div=0`). |
| **`U6`** NYC 311 Closure Dur. | II | **`CONVERGENCE_FAILED`** (`309.0s`) | `-4.3607` *(lpd)* | `-3.7590` *(Cens AFT)* | `0.05 sens: UNAVAIL` | `-3.7442` *(desc.)* | **`UNAVAILABLE`** *(desc. `+0.6165` nats)* | **`UNAVAILABLE`** *(desc. `+0.0148` nats)* | Administrative closure duration (`3,655,759` streamed → `36,200` 1% SHA-256 subsample → `29,833 → 6,348`, `877` train re-censored at `T_10`). Attempt 2 reached `R̂=1.0074, ESS=405` but failed strictly on `2` divergences (`>0`). Uncensored summary also differs in covariates/pooling and does not isolate censoring bias alone (`R04-F04`). |

### 5.3 Bucket C — Fixed Blocked DAIRA-20 Boundaries (`6` Unaccessed Domains)

Six domains remained permanently unaccessed under the frozen DAIRA-20 scope and stay in the 20-domain denominator (not claims of permanent scientific impossibility; each requires a separate future study/engine):
- **`Q4` (ATP Multi-Surface Tennis):** Requires a 3-context (`Hard/Clay/Grass`) opponent-pairwise LKJ manifold beyond public 2-context `unified_manifold.py`.
- **`Q5` (SUPPORT2 Clinical Survival):** Requires Day-3 landmark clinical survival with multivariable AFT plus a domain-grounded clinical nats margin.
- **`Q10` (PMLB AutoML Matrix):** Registered v1.0 URL (`all_summary_stats.tsv`) contains dataset metadata only, plus requires a bounded continuous likelihood.
- **`U1` (OpenReview ICLR Peer Reviews):** Registered `WestlakeNLP/Review-5K` is login-gated and public OpenReview dumps lack persistent cross-paper reviewer IDs.
- **`U5` (Flavors of Cacao Craft Chocolate):** Native quarter-point ordinal scores (`1.0–4.0`) require an ordinal/continuous likelihood rather than silent binary dichotomization.
- **`U7` (Austin Animal Shelter):** Shelter stay length involves explicit competing risks (Adoption / Transfer / Return-to-Owner / Euthanasia-Died) outside single-event right-censored LogNormal.

---

## 6. Bounded DAIRA-20 Scientific Synthesis (R04-F04 / R05 Closed)

> **`Q8` and `Q9` converged and lost to the frozen `HistGBDT` comparators while remaining close to L2 logistic. `Q2`, `Q3`, `Q6`, and `U8` produced the recorded `NEAR-TIE` domain comparisons, subject to their provenance and source-identity qualifications. `Q7`, `U9`, `U6`, and `U3` failed the registered convergence gates. Small group counts, prior geometry, and disconnected comparisons motivate separately labelled `v0.3` diagnostic experiments; their causal role is not established here.**

Stepping back across all 20 domains, DAIRA-20 delivered a map of **where additive hierarchical Bayesian measurement works out of the box and where it hits hard walls**:
- **Clean territory:** Sparse bipartite/relational matrices (`Q2`, `Q6`), pairwise competitive rankings (`Q3`), and high-cardinality mixed seen/unseen entity hierarchies (`U8`)—where additive hierarchical shrinkage matches specialized equal-information comparators (`NEAR-TIE`) while providing full posterior predictive uncertainty and pre-fit design/hygiene auditing.
- **Hard modeling wall:** Dense nonlinear feature interactions (`Q8`, `Q9`) where linear additive predictors cannot match gradient-boosted trees (`-6.2%` to `-6.9%` NLL loss).
- **Hard sampling/geometry wall:** Unconstrained NUTS over small-group variance scales (`Q7` `M=3`, `U9` `M=6` with tiny strata, `U6` `M=6` boroughs) and multi-year disconnected panels (`U3`), where even `nutpie` triggers divergences or slow mixing under default priors and row-level graphs.

Those exact three walls directly motivated a **separate, post-DAIRA-20 `v0.3` research agenda**.

---

## 7. Part II — Separately Versioned Exploratory `v0.3` R&D Track (Post-DAIRA-20)

> **Scope Boundary:** All code (`src/midas_eval/models/{marginalization,fast_marginal_op,residual_stacking}.py`), scripts (`scripts/v03/`), and receipts (`docs/v03_results/`) in this section are strictly versioned as **exploratory `v0.3` R&D** (commits [`c1db00f`](https://github.com/kupitzc/midas-eval/commit/c1db00f) → [`327260b`](https://github.com/kupitzc/midas-eval/commit/327260b)). Stage 4 real-data demonstrations are **post-DAIRA-20 exploratory nested date-blocked retrospectives** and never modify locked DAIRA-20 verdicts.

DAIRA-20 posed two crisp engineering and scientific questions for `v0.3`:
1. **Compute & Exact Inference:** Can we exploit algebraic sparsity—lossless sufficient-statistic compression and exact analytical marginalization—to cut MCMC compute cost *without* altering priors or approximating the posterior? And where does numerical Gauss–Hermite quadrature succeed vs. break?
2. **Bridging Trees and Hierarchy:** Instead of forcing additive MIDAS to compete head-to-head with gradient-boosted trees on nonlinear features (`Q8`, `Q9`), what happens when we let a cross-fitted tree model learn nonlinear feature structure $\hat{p}_{i,\text{GBDT}}$ and use a hierarchical Bayesian residual layer to learn sparse entity structure on top?

$$\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}, \qquad \alpha_g \sim \mathcal{N}(0, \sigma_\alpha^2)$$

### 7.1 Stage 1 — Exact Algebraic Identities & Censored Prediction Recovery (`8/8` `v0.3` Tests Passing)

Implemented as opt-in primitives in [`src/midas_eval/models/marginalization.py`](../src/midas_eval/models/marginalization.py) and verified in [`tests/test_v03_marginalization_and_stacking.py`](../tests/test_v03_marginalization_and_stacking.py):
1. **Lossless uncensored Normal/LogNormal sufficient-statistic compression:** Collapses bitwise-identical predictor cells to `(n_c, mean_z_c, sse_z_c, sum_z_c)` in log space while keeping right-censored rows separate via exact `pm.logccdf`. Verified exact `logp` **and** `dlogp` parity **`<= 1e-10`** against row-level `pm.Normal` / `scipy.stats.lognorm` (with and without `X_dur_cov` and right-censoring).
2. **Exact closed-form Sherman–Morrison Gaussian random-intercept marginalization:** Integrates conditionally independent $b_g \sim \mathcal{N}(0, \sigma_b^2)$ analytically (handling varying within-group fixed predictors $\mu_{g,i}$ and composing losslessly with cell compression) alongside exact conjugate conditional posterior recovery (`sample_gaussian_group_intercepts_posterior`). Verified **`<= 1e-10`** `logp` and `dlogp` parity against explicit block-diagonal `pm.MvNormal`.
3. **Censored-group marginalized prediction recovery (`predict_censored_normal_group_marginal_lpd`):** Exact closed form for unseen and purely uncensored groups; survival-weighted conjugate-centered GH for mixed right-censored groups. Verified against explicit NUTS predictive `lpd` in unit tests and independently confirmed within **`1.1 × 10⁻¹⁴` log units** of adaptive numerical integration (`R02` review). On the supplied synthetic `n_u = 100, n_c = 4` fixture, conjugate centering cut error from `4.57` nats to `4.1 × 10⁻⁸` nats at `K = 15` (fixture-specific gain, not a uniform guarantee—as `U6` confirms in §7.4).
4. **Prior-centered Binary/Binomial GH accuracy envelope (`15 / 31 / 63` nodes vs. `scipy.integrate.quad`):** Accurate to `< 1e-8` nats on sparse groups (`n_g <= 5, sigma_b <= 1.0`) at `K = 31`, degrading sharply on dense high-dispersion clusters (`n_g = 200..1000`, up to `51.8` nats at `K = 15, sigma_b = 2.5`). Quadrature node-weight ESS (`gh_ess → 1.0`) acts as an early-warning heuristic (not a formal error bound); real datasets always run explicit `K = 15 / 31 / 63` node refinement.

### 7.2 Stage 2 — Unchanged-Prior Speed & Scaling Benchmarks (`fig16`)

All Stage 2 runs hold priors strictly unchanged and report end-to-end wall clock (`compile + sample`), min bulk ESS/sec, and `max_rhat` (`4 chains × 500 tune + 500 draws` in `nutpie`; [`marginalization_scaling_benchmark.json`](v03_results/marginalization_scaling_benchmark.json)):

![Figure 16: v0.3 Stage 2 Unchanged-Prior Marginalization and Compression Scaling](figures/fig16_v03_marginalization_scaling.png)

| Track / Problem | Explicit Row NUTS | Compressed / Marginalized (Identical Priors) | Observed Mixing & Compute Outcome |
|---|---:|---:|---|
| **Track A (`T=50`, `N=500`)** | `23.2 ESS/s` (`4.17s`, `R̂=1.042`, `div=1`) | Closed-form SM: **`161.7 ESS/s`** (`2.17s`, `R̂=1.013`, `div=0`) | **`7.0×` ESS/s ratio** (`1.9×` wall clock); clean mixing |
| **Track A (`T=250`, `N=2.5k`)** | `25.0 ESS/s` (`2.51s`, `R̂=1.062`, `div=0`) | Closed-form SM: **`78.5 ESS/s`** (`2.54s`, `R̂=1.016`, `div=0`) | **`3.1×` ESS/s ratio**; analytical $b_t$ recovery `r = 0.99998` |
| **Track A (`T=1,000`, `N=10k`)** | `7.1 ESS/s` (`4.17s`, `R̂=1.113`, `div=0`) | Closed-form SM: **`56.7 ESS/s`** (`4.33s`, `R̂=1.026`, `div=0`) | **`8.0×` ESS/s ratio**; substantially improved mixing |
| **Track A (`T=4,000`, `N=40k`)** | `0.3 ESS/s` (`13.23s`, **`R̂=2.978`**, `ESS=4.6`) | Closed-form SM: **`7.3 ESS/s`** (`16.60s`, `R̂=1.038`, `ESS=121`) | **`20.9×` ESS/s ratio** (`16.6s` vs `13.2s` wall clock); strongly improved mixing (note `R̂=1.038 > 1.02` at 500 draws; algebraic parity rests on Stage 1 `<= 1e-10` proofs) |
| **Track B2 (`46.7k` NMA trials)** | Row Bern: `1.1 ESS/s` (`68.37s`, `R̂=1.055`, `ESS=78`) | Lossless Binomial: **`15.0 ESS/s`** (`5.20s`, `R̂=1.055`, `ESS=78`); Binom+GH31: `2.5 ESS/s` (`22.73s`, `R̂=1.071`) | **`13.6×` ESS/s** (`33.3×` sampling, `13.1×` wall clock) from exact Binomial compression; GH-31 slower than explicit Binomial |
| **Track B1 (Sparse Bern `T=100..2k`)** | `T=100: 69.2`, `T=500: 71.9`, `T=2k: 24.3 ESS/s` | GH15: `115.8 / 40.5 / 6.9 ESS/s`; GH31: `58.9 / 25.5 / 2.8 ESS/s` | **Honest negative boundary:** GH-15 wins at `T=100` (`1.67×`), loses wall clock on larger well-conditioned sparse Bernoulli (`K×` softplus FLOPs vs. healthy non-centered `nutpie`) |

### 7.3 Stage 3 — Synthetic Pilot: Cross-Fitted Residual Stacking Across a Sparsity Ladder (`fig17`)

In [`sparsity_ladder_stacking.json`](v03_results/sparsity_ladder_stacking.json), we tested cross-fitted `HistGBDT(X)` + hierarchical $\alpha_g$ against `GBDT(X)`, `GBDT(X + fold-internal TargetEncoded entity ID)`, `MIDAS (Linear X + Entity)`, and a 63-node GH numerical Bayes reference across heterogeneity ($\sigma_\alpha \in \{0.0, 0.5, 1.0, 1.8\}$), feature nonlinearity ($\gamma_{\text{NL}} \in \{0.6, 1.6\}$), and entity support density ($n = 1..64$):

![Figure 17: v0.3 Stage 3 Synthetic Sparsity-Ladder Residual Stacking Pilot](figures/fig17_v03_sparsity_ladder_stacking.png)

- **Zero-heterogeneity safety (`sigma_alpha = 0.0`, 2-seed pilot):** `GBDT+TE` slightly degraded NLL (`+0.003` nats), while `Stacked` shrank $\sigma_\alpha \to 0$ and matched `GBDT(X)` to `0.0001` nats (`0.5469` vs. `0.5468` at $\gamma_{\text{NL}}=1.6$). *(Short-run 500-draw pilot caveat: two cells hit `max_rhat` `1.034–1.046`, so Stage 4 enforces full `R̂ <= 1.02`, bulk/tail `ESS >= 200`, `div == 0` gates.)*
- **Nonzero heterogeneity (`6/6` pilot cells):** `Stacked` achieved the lowest aggregate NLL of all four models. At $\gamma_{\text{NL}} = 1.6, \sigma_\alpha = 1.8$: `GBDT(X) = 0.6047`, `MIDAS = 0.5958`, `GBDT+TE = 0.5439`, **`Stacked = 0.5233`** (numerical Bayes ref `0.4857`), beating `GBDT+TE` by `-0.0486` nats on `sparse (1–5)` while matching `GBDT(X)` on `unseen (0)`.
- **Density-ladder crossover (`1` seed/rung, varying $N$):** At pure `n = 1` per entity (`N = 200`), finite-sample calibration/identification was weak (`0.7597` vs. `GBDT+TE 0.7055`; note $\sigma_\alpha$ remains weakly present through logistic attenuation of varying offsets, so this reflects weak finite-sample identification rather than strict mathematical nonidentifiability). Across `n = 2..32` (peaking at `n = 2–8`), `Stacked` led every comparator (`0.6403` vs. `GBDT+TE 0.7341` at `n = 2`), converging to a near-tie with `GBDT+TE` at `n = 64` (`0.5230` vs. `0.5220`).

### 7.4 Stage 4 — Post-DAIRA-20 Exploratory Retrospective Demos (`Q8`, `U8`, `U6`) (`fig18`)

Stage 4 ([`scripts/v03/run_stage4_retrospective_demos.py`](../scripts/v03/run_stage4_retrospective_demos.py), [`docs/v03_results/stage4_retrospective_demos.json`](v03_results/stage4_retrospective_demos.json)) tested these `v0.3` primitives on the pinned `Q8`, `U8`, and `U6` snapshots under hardened engineering gates (`327260b`):
- **Pinned SHA-256 verification BEFORE parsing** (`verify_pinned_sha256` raises `ValueError` before `pd.read_csv` on any 1-byte mismatch, verified by unit test).
- **Failed-fit headline exclusion** (`gate_headline_score` / `gate_headline_comparison` suppress headline scores and paired CIs whenever a model's final attempt fails `R̂ <= 1.02, bulk/tail ESS >= 200, div == 0`, verified end-to-end by a forced-final-failure unit test).
- **Honest cross-fitting classification:** On `Q8` and `U8`, Stage-1 OOF tree offsets use **nested 5-block date-blocked retrospective cross-fitting inside the pre-cutoff training window** (folds 1–4 train on blocks later in the training window than the held-out block, with strictly fold-local preprocessing on `Q8` and fold-internal HGBDT tuning; outer held-out test sets remain strictly future/separate—explicitly labeled nested date-blocked retrospectives, not forward-time expanding-window cross-fits).

![Figure 18: v0.3 Stage 4 Exploratory Retrospective Demos on Q8, U8, and U6](figures/fig18_v03_stage4_retrospective_demos.png)

1. **`Q8` Australian Rain (Dense Nested Date-Blocked Retrospective; `49` Stations, Median `2,320` Train Days/Station):**
   - `Stacked v0.3` (`centered_groups=True`, fold-local imputer/scaler, Attempt 1 **PASS**: `R̂ = 1.0101`, `ESS = 307.7 / 484.9`, `div = 0`, `144.1s`, $\hat{\sigma}_\alpha = 0.327$) scored **`0.35655`**.
   - Beat `HistGBDT(X only)` (`0.36329`) by **`+1.85% [+1.49%, +2.22%]`** (exact `1.855%`, 7-day block CI) and recovered ~45% of `MIDAS v0.2`'s gap (`0.3672`), while `HistGBDT(X + Station)` (`0.34336`) stayed **`-3.84% [-4.88%, -2.85%]`** ahead. The model comparison is crisp; the exact cause of the remaining ~55% gap (e.g., non-additive station × weather interactions or other nonlinear station structure) remains open.
2. **`U8` NYC DOHMH Restaurants (Sparse High-Cardinality Nested Date-Blocked Retrospective; `16,086` Train CAMIS, `max n = 3`):**
   - 2-parameter GH-31 `Stacked v0.3` passed **Attempt 1** cleanly (**`R̂ = 1.0010`, `ESS = 1,136 / 1,363`, `div = 0`**, `225.5s`, $\hat{\sigma}_\alpha = 1.231$, `min_gh_ess = 4.47`), with real-data node refinement verifying **`|Δlogp(K=31 vs K=63)| = 2.50 × 10⁻⁸` nats** across all `19,124` training rows (`K=15 vs K=63 = 3.94 × 10⁻⁵`).
   - **Exploratory overall NLL (`n = 5,584`, matched pre-grade features only):** `Summary = 0.2583` | `GBDT(X) = 0.2533` | `GBDT(X+TE) = 0.2513` | `Sparse L2 = 0.2490` | `MIDAS v0.2 = 0.2487` | **`Stacked v0.3 = 0.2482`** (lowest recorded NLL):
     - vs. `Summary`: **`+3.92% [+2.45%, +5.37%]`**
     - vs. `GBDT(X)`: **`+2.00% [+1.05%, +3.01%]`** (exact `2.005%`)
     - vs. `GBDT(X+TE)`: **`+1.22% [+0.10%, +2.37%]`** (exploratory; CAMIS-clustered 95% CI above zero)
     - vs. `Sparse L2`: `+0.32% [-0.09%, +0.75%]` (**95% CI crosses zero**—statistical near-tie)
   - **Training-only support buckets:** `unseen (0)` (`n = 1,970`): `Stacked = 0.3410` (no unseen degradation vs. `0.3414 / 0.3423 / 0.3427`); `sparse (1)` (`n = 3,380`, `60.5%` of test): **`Stacked = 0.1937`** beats `GBDT(X) = 0.2011` (`+3.65% [+1.87%, +5.36%]`), edges `GBDT+TE = 0.1982` (`+2.28% [-0.002%, +4.50%]`), and near-ties `Sparse L2 = 0.1942` (`+0.24%`); `sparse (2+)` (`n = 234`): small-sample noise (`0.2539` vs. `TE 0.2507`, CI `[-9.19%, +6.01%]`).
3. **`U6` NYC 311 Admin. Closure (`29,833` Train [`28,485` Uncensored + `1,348` Censored] → `6,348` Test):**
   - **Surviving lossless exact compression (`compressed_exact`, VALID headline fit):** Reduced `28,485 → 13,607` exact unique cells (**`2.09×`**) while keeping all `1,348` censored rows exact. Attempt 2 passed cleanly: **`total = 86.73s` (`sample = 81.09s`), `5.48 ESS/s`, `R̂ = 1.0125`, `ESS = 475 / 613`, `div = 0`, `test_lpd = -3.74415`**.
   - **Failed diagnostics excluded from headline (`explicit_row` & `hybrid_marginal_gh31`):** `explicit_row` ran `134.05s` on Attempt 2 (`R̂ = 1.0124, ESS = 446 / 598`, **`div = 1` → `EXCLUDED_FAILED_CONVERGENCE_GATE`**); comparing Attempt-2 wall clocks yields a `1.55×` runtime ratio, **with no predictive-parity claim made** against a failed reference. `hybrid_marginal_gh31` ran `248.37s` (`1.85×` slower), hit `div = 2` (`EXCLUDED`), and real-data node refinement exposed **`|Δlogp(K=31 vs K=63)| = 13.06` nats** (`72.19` at `K=15`) on heavy-censoring complaint types—confirming why lossless compression, not fixed-node censored GH, is the right production primitive for `U6`. *(The hybrid fixed-mu predictor helper `build_u6_hybrid_fixed_mu_draws` was also aligned bit-for-bit to `predict_agent_duration_draws(..., include_task_effects=False)` so unseen agencies integrate over their prior rather than zero.)*
   - **Separately labeled small-$M$ prior ablation (`sigma_psi ~ HalfNormal(0.5)` for `M=6` boroughs, compressed exact — VALID):** Attempt 2 `90.01s`, `R̂ = 1.0091`, `ESS = 465 / 662`, `div = 0`, `test_lpd = -3.74417`.

---

## 8. Methodological Lessons: The Optimistic Builder & Adversarial Bouncer Loop

Alternating optimistic, high-velocity modeling ("let's build the cool thing and test it right now") with immediate, separate-context adversarial auditing caught concrete defects across every single phase before they could silently corrupt results:

| Audit Round | Real Defect / Boundary Surfaced | Concrete Engineering or Scientific Fix |
|---|---|---|
| **v1.0 → v1.1** | Contradictory single-verdict labels, scale-dependent continuous % NLL, silent tie truncation (`0.5 → 0`), pilot contamination. | 5-column orthogonal scorecard, unit-invariant nats $\Delta\text{lpd}$, fail-fast binary guards, permanent Wave 1 quarantine. |
| **DAIRA-20 R02** | `Q6` omitted `theta` from gate & split `venlafaxine XR/IR` into 24 nodes; `U3` row-order-dependent duplicate ballots; unguarded wall-clock caps. | Spawned hard deadlines (`R02-F01`), strict finite `theta` gate (`R02-F02`), `U3` ballot quarantine (caught 2 real Belarus→Russia 2019 conflicting duplicates!), `22`-drug `Q6` regex + Binomial aggregation (`~15×` panel speedup). |
| **Phase 3 Pre-Audit** | `U6` DST `closed_date` crash (`C1`), `Q8` `p_acc` 3.64 GB memory blowup (`M1`), `RUNTIME_CAPPED` retry bug (`M2`), `U8` `:id` pagination tie (`M3`). | Fixed all four cleanly **before** freezing `c39ea1d` and fetching a single Bucket A/B row. |
| **DAIRA-20 R04/R05** | Unvalidated `U9` cross-fold mixture CIs in `fig15`; missing `Q6` 140-row arm map; `10/4,435` `Q3` block shifts under tie-break; causal synthesis overreach. | Removed `U9` CI bars; exported all `140` rows / `64` groups in `q6_accepted_arm_map.json`; disclosed historical `Q3` CIs; bounded synthesis closed under `R05`. |
| **`v0.3` R01 & R02** | `Q8` full-train imputer before cross-fit split; date-blocked vs. forward-time wording; digest computed without comparison before `read_csv`; failed `U6` fits in headline parity; unseen-agency zero substitution in `U6` hybrid predictor. | Fold-local `Q8` preprocessing rerun; exact nested date-blocked labeling; enforced `verify_pinned_sha256` before parsing; `gate_headline_score/comparison` suppressing failed fits; matched unseen-agency prior draws; 2 dedicated regression tests (`66/66` at `327260b`; `69/69` on `main`). |

---

## 9. Appendix — Commit Lineage, Machine-Readable Receipts & Reproduction

### 9.1 Verified Commit Lineage (`kupitzc/midas-eval` `main`)

| Commit | Milestone |
|---|---|
| `d3508d0` | Original frozen v1.0 DAIRA-20 preregistration (zero DAIRA-20 data downloaded). |
| `db895e3` | Amendment v1.1 (`rev 1.1.0`), Wave 1 permanent pilot quarantine, 4 post-pilot public engine upgrades. |
| `c370ce1` | Pre-data `v1.1.1` D01–D05 executable contracts frozen for `Q2, Q3, Q6, U3`. |
| `21eaf37` | Cannon 2 Run-1 preserved verbatim + `v1.1.2` repairs (`R02-F01..F05`) + Engine Upgrade #4 + Phase 3 spec. |
| `c39ea1d` | Strictly pre-data `v0.2` freeze (`58/58` tests, local `0.1.2` pre-audit passed; zero Bucket A/B data fetched). |
| `782500c` | Cannon 3 `v0.2` executed (`cannon3_v02_summary.json`, SHA-256 snapshot receipts, `fig15`, consolidated report). |
| `4c1028d` / `1c58b6d` | Mira Bouncer `0.1.2` pin + DAIRA-20 R04/R05 closeout (`q6_accepted_arm_map.json`, `R04-F01..F05`). **DAIRA-20 CLOSED.** |
| `c1db00f` → `cb5f480` → `327260b` | Separately versioned `v0.3` R&D (Stages 1–4, `V03-PROTO R01` & `R02` repairs, `66/66` tests passing). |
| `e3411a1` | Added 5-tier `RunTier` workflow ladder, core budgeting, and exception-first convergence triage (`69/69` tests passing on `main`). |

### 9.2 Reproduction Commands

```powershell
# 1. Verify full lint, DAIRA-20 structural registry, and 69-test suite (incl. 8 v0.3 tests)
uv run ruff check src tests scripts
uv run python scripts/daira20/validate_registry.py
uv run pytest -q

# 2. Regenerate the unified 20-domain master overview figure (fig19) from frozen receipts
uv run python scripts/daira20/plot_master_overview.py

# 3. Reproduce v0.3 synthetic scaling, sparsity-ladder stacking, and Stage 4 retrospective demos
uv run python scripts/v03/bench_marginalization_scaling.py
uv run python scripts/v03/run_sparsity_ladder_stacking.py
uv run python scripts/v03/run_stage4_retrospective_demos.py --domains Q8 U8 U6
uv run python scripts/v03/plot_v03_results.py
```
