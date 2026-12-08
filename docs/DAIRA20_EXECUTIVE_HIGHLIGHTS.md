# Stress-Testing a Bayesian Measurement Library Across 20 Real-World Domains — Without Hiding the Misses

**Executive Highlights Packet (`DAIRA-20` + Separate Exploratory `v0.3` R&D)**  
**Colin N. Kupitz, Ph.D.** · December 8, 2026 · [`kupitzc/midas-eval`](https://github.com/kupitzc/midas-eval)  
*Want every equation, bootstrap interval, and SHA-256 hash? Read the [Full Technical Report](POST_04_DAIRA20_ROBUSTNESS_AUDIT.md) ([PDF](reports/DAIRA20_Full_Technical_Report.pdf)).*

---

## The 60-Second Version

Most modeling libraries only show you the three datasets where their method looks brilliant. We tried the opposite with **`midas-eval`** (an open-source PyMC 6 + Rust `nutpie` hierarchical Bayesian toolkit originally built for sparse AI evaluations):

1. **We pre-registered 20 completely different public datasets before looking at confirmatory test scores**—everything from clinical antidepressant trials (*The Lancet*), Lichess chess, and Australian rainfall to NYC restaurant inspections, NYC 311 service wait times, and Eurovision voting.
2. **We refused to cherry-pick the denominator or relax convergence gates.** Every pilot run was quarantined, every blocked dataset stayed in the 20-domain count, and any model that failed strict zero-divergence MCMC diagnostics was locked `FAILED / UNAVAILABLE`—even when its raw accuracy looked tempting.
3. **We paired fast "let's build the cool thing right now" iteration with an immediate, grumpy, separate-context adversarial bouncer** across seven review rounds (`DAIRA-20 R01–R05` + `v0.3 R01–R02`), catching real bugs *before* they became narrative spin.
4. **Then—strictly separately, without rewriting history—we built `v0.3` to attack the exact walls DAIRA-20 exposed:** exact lossless compression (`13.6×` faster sampling on synthetic NMA; `2.09×` cell reduction on NYC 311) and **cross-fitted tree + hierarchical residual stacking**, showing cleanly *when* a Bayesian hierarchy beats gradient-boosted trees on top of their own predictions—and when it doesn't.

![DAIRA-20 Master Overview: 20-Domain Audit & Separate v0.3 R&D](figures/fig19_daira20_20domain_master_overview.png)

---

## 1. The Honest DAIRA-20 Scorecard (All 20 Domains Accounted For)

Out of **20 pre-registered domains**, **4** were permanently quarantined as an early engineering pilot (`Q1, U2, U4, U10`), **6** remained fixed blocked scope/access boundaries (`Q4, Q5, Q10, U1, U5, U7`), and **10** ran under frozen confirmatory protocols (`6` passed the strict MCMC gate; `4` locked `CONVERGENCE_FAILED`).

- **The Big Hypothesis Check (No Moving Goalposts):** Our original Tier II expectation—a `6/10` majority of large predictive `GAIN`s (`≥ 5%`) over simple summary averages—was **not demonstrated** (`0/10` fixed denominator; `0/4` eligible confirmatory `GAIN`, with `1/4` `INTERMEDIATE` on NYC restaurants and `3/4` locked `CONVERGENCE_FAILED`). Keeping that ruling front and center is the entire point of preregistration.
- **Where `midas-eval` Held Its Own (`4` Clean `NEAR-TIE`s vs. Specialized Domain Baselines):**
  - **Psychometric IRT (`Q2` VerbAgg, 20% sparse matrix):** **`+14.05%`** better than naive rates; edged 1PL Rasch (`+0.85%`).
  - **Competitive Chess (`Q3` Lichess, chronological split):** **`+19.22%`** better than raw win rates; within `-1.23%` of equal-info Bradley–Terry (historical Run-1 CIs).
  - **Clinical Network Meta-Analysis (`Q6` Cipriani *Lancet*, 111k patients):** **`+2.51%`** better than raw drug averages; matched ridge NMA (`+0.09%`) while automatically flagging drug-formulation graph splits (`venlafaxine XR/IR`) and auditing all `140` repeated-arm source rows.
  - **NYC Restaurant Inspections (`U8`, 16,086 training kitchens):** **`+3.71%`** better than borough-by-stage averages; tied sparse L2 (`+0.10%`, CI `[-0.20%, +0.42%]`) across a realistic mix of `65%` seen and `35%` brand-new restaurants.
- **Where Additive Hierarchy Cleanly Lost (`2` Honest `LOSS` Boundaries):**
  - **Australian Rain (`Q8`, 142k station-days)** and **UCI Credit Default (`Q9`, 30k accounts):** Converged cleanly and beat naive averages by `+28.6%` and `+11.2%`, **but lost decisively (`-6.92%` and `-6.24%`) to gradient-boosted trees (`HistGBDT`)**, landing right on top of standard L2 logistic regression. Lesson: when dense nonlinear feature interactions dominate, a linear additive model won't magically out-predict trees.
- **Where Strict MCMC Gates Saved Us From Fooling Ourselves (`4` Locked `CONVERGENCE_FAILED`):**
  - **Eurovision (`U3`), AI4I Maintenance (`Q7`), COMPAS (`U9`), and NYC 311 (`U6`):** All four failed strict zero-divergence / $\hat{R} \le 1.02$ / ESS $\ge 200$ checks (`U6` missed by literally `2` divergences out of `4,000` draws). Locking them `UNAVAILABLE` kept unvalidated posteriors—including cross-fold COMPAS subgroup curves—out of the headlines.

---

## 2. The Coolest Part of the Process: Optimistic Builder + Adversarial Bouncer

The single highest-leverage workflow habit from this sprint wasn't a fancier sampler—it was refusing to let optimistic builder momentum run unchallenged. Every time we shipped a batch, we immediately attacked our own commit from a fresh, adversarial context. Real bugs caught *before* they could corrupt a claim:

- **Predicted real-world data corruption before opening the file:** A purely synthetic pre-data audit showed row-order duplicate handling on Eurovision (`U3`) could flip outcomes; applying the fix to the real 2016–2019 table immediately caught **two unflagged conflicting Belarus → Russia 2019 duplicate ballots** (`0` vs. `1` Jury; `0` vs. `12` Televote).
- **Caught a 3.64 GB memory bomb & DST crash pre-fetch:** A 3-minute local pre-audit before Cannon 3 caught an autumn Daylight Saving Time crash on NYC 311 closure timestamps and a `3.64 GB` posterior tensor blowup on Australian Rain before a single row was downloaded.
- **Caught our own subtle `v0.3` leaks:** Even after DAIRA-20 closed, adversarial review of our `v0.3` retrospective runner caught a pre-split imputer on `Q8`, a SHA-256 hash that was logged instead of asserted before parsing, a failed-fit score leaking into a headline table, and an unseen NYC agency getting `0.0` instead of a prior draw—all patched and locked behind regression tests (`69/69` passing on `main`).

---

## 3. Separate Post-DAIRA-20 `v0.3` R&D: Two Ideas That Actually Moved the Needle

Instead of sulking about losing to trees on `Q8`/`Q9` or burning minutes on redundant row-level MCMC, we opened a **strictly separate exploratory `v0.3` track** (zero changes to locked DAIRA-20 verdicts) testing two sharp ideas:

### Idea A — Exact Algebraic Speedups (Zero Approximation, Zero Prior Hacks)
Before reaching for approximate inference, ask what the likelihood already lets you collapse **losslessly** (verified to $\le 10^{-10}$ on both log-density and gradients):
- **Lossless sufficient-statistic compression works everywhere it applies:** Grouping repeated observations cuts synthetic 46.7k-trial NMA sampling by **`13.6×` end-to-end ESS/sec** (`33.3×` sampling). On real **NYC 311 (`U6`)**, compressing identical uncensored predictor profiles shrank `28,485 → 13,607` exact cells (`2.09×`) and delivered a **valid, zero-divergence Attempt-2 fit in `86.7s`** (`test_lpd = -3.7442`; the uncompressed row run failed with `1` divergence in `134.1s`, so we make no predictive-parity claim against a failed reference).
- **Closed-form Sherman–Morrison Gaussian marginalization** delivered **`3.1–20.9×` ESS/sec** on synthetic uncensored hierarchies (`T = 50..4,000`), while **fixed-node Gauss–Hermite quadrature taught an honest boundary**: pinpoint accurate (`2.5 × 10⁻⁸` nats) on sparse 2-parameter binary stacking (`U8`), yet **`13.1` nats wrong and `1.85×` slower** on heavy per-group right-censoring (`U6`)—caught automatically by real-data node refinement.

### Idea B — Don't Fight Gradient-Boosted Trees; Stack a Sparse Bayesian Hierarchy on Top
When nonlinear features *and* sparse high-cardinality entities both matter, let a cross-fitted tree model learn the nonlinear feature surface $\hat{p}_{i,\text{GBDT}}$ and let a hierarchical Bayesian residual layer learn the entity-level signal the tree missed:

$$\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}$$

In our synthetic sparsity ladder and nested date-blocked retrospective demos (`Q8`, `U8`):
- **When entities are sparse (`n = 1–8` rows/entity) and heterogeneous:** Target-encoded trees (`GBDT + TE`) overfit noisy sparse IDs, while **Residual Stacking (`v0.3`) cleanly dominates**. On real **NYC Restaurants (`U8`, `16,086` kitchens, max `3` inspections each, `35%` unseen at test)**, a 2-parameter GH-31 stacked model converged cleanly on Attempt 1 (`R̂ = 1.0010`, `0` div) and posted the **lowest overall NLL (`0.2482`)**—beating `GBDT(X)` by **`+2.00%`** and exploratory `GBDT + TargetEnc` by **`+1.22% [+0.10%, +2.37%]`** (zero unseen degradation; near-tie vs. Sparse L2 at `+0.32% [-0.09%, +0.75%]`, CI crosses zero).
- **When entities are dense (`Q8` Rain, median `2,320` days/station):** Additive station stacking beat `GBDT(X only)` by **`+1.85% [+1.49%, +2.22%]`** and closed ~45% of `MIDAS v0.2`'s gap, while `GBDT(X + Station)` remained **`-3.84%`** ahead—a clean empirical reminder that dense entity × feature interactions still belong to trees, whereas sparse high-cardinality partial pooling is where hierarchical Bayes earns its keep.

![Separate Exploratory v0.3 Stage 4 Retrospective Demos on Q8, U8, and U6](figures/fig18_v03_stage4_retrospective_demos.png)

---

## Bottom Line

A rigorous open-source audit isn't a victory lap—it's a **field map**. Across 20 pre-registered domains and a separate `v0.3` R&D track, we now know with receipt-backed certainty where `midas-eval` shines (sparse relational matrices, clinical NMA, high-cardinality seen/unseen entity hierarchies, lossless compression, and sparse-entity residual stacking on top of trees) and exactly where its boundaries sit (dense nonlinear tabular interactions, unregularized tiny-group variance geometries, and heavy-censoring fixed-node quadrature). Everything is public, Apache-2.0, `69/69` tests green, and reproducible from pinned upstream hashes at [`github.com/kupitzc/midas-eval`](https://github.com/kupitzc/midas-eval).
