# Stress-Testing a Bayesian Measurement Library Across All 20 Real-World Domains — Without Quitting on Divergences or Hiding the Misses

**Executive Highlights Packet (`DAIRA-20` Complete 20/20 Audit + Separate `v0.3` R&D)**  
**Colin N. Kupitz, Ph.D.** · December 8, 2026 · [`kupitzc/midas-eval`](https://github.com/kupitzc/midas-eval)  
*Want every equation, 20-domain CI table, locked first-pass ledger, and SHA-256 hash? Read the [Full Technical Report](POST_04_DAIRA20_ROBUSTNESS_AUDIT.md) ([PDF](reports/DAIRA20_Full_Technical_Report.pdf)).*

---

## The 60-Second Version

Most statistical packages publish only their three best benchmarks. With **`midas-eval`** (an open-source PyMC 6 + Rust `nutpie` hierarchical Bayesian toolkit originally built for sparse AI evaluations), we ran the hardest possible stress test:

1. **We pre-registered 20 wildly different public datasets before looking at confirmatory test scores**—clinical trials (*The Lancet*), ICU survival, ATP tennis, chess, Eurovision, Olympic figure skating, OpenReview ICLR peer reviews, craft chocolate, specialty coffee, NYC 311 queues, animal shelters, and tabular ML—under a zero-compromise MCMC gate ($\max \hat{R} \le 1.02$, bulk/tail ESS $\ge 200$, **`0` divergences**).
2. **We preserved our locked first-pass record untouched—and then refused to abandon ship after one divergence.** In the frozen first pass (`R05`, `1c58b6d`), `6/10` confirmatory runs converged, `4` failed (`Q7, U3, U9, U6`), `4` were quarantined early pilots, and `6` Bucket C domains stayed blocked (so the original first-pass Tier II `6/10` claim was **not demonstrated**). Rather than disguising quit-after-one-try failures as rigor, **Wave 5 diagnosed *why* every single failure broke, shipped general engine-level geometry and likelihood upgrades in `src/midas_eval/models/`, and ran all 20/20 domains to clean convergence (`0` divergences!)** under the exact same strict MCMC gate.
3. **Across all 20 converged domains, the field map snapped into crystal focus:** **`midas-eval` beat naive summaries on `20/20` domains (`14 GAIN, 6 INTERMEDIATE, 0 LOSS`)**, and against equal-information domain specialists posted **`3 GAIN`, `3 INTERMEDIATE`, `10 NEAR-TIE`, and `4` completely honest Tier I `LOSS` boundaries** (`0` losses across all 10 Tier II domains).
4. **Separately, `v0.3` R&D attacked the exact walls DAIRA-20 exposed:** exact lossless compression (`13.6×` faster NMA; `2.09×` cell reduction on NYC 311) and **cross-fitted `HistGBDT` + hierarchical Bayesian residual stacking**—showing exactly when stacking beats gradient-boosted trees on top of their own predictions, and when dense interactions still belong to trees.

![DAIRA-20 Complete 20-Domain Audit: First-Pass Prereg vs. Engine-Complete 20/20 Sweep](figures/fig19_daira20_20domain_master_overview.png)

---

## 1. Real Bayesian Modeling: Diagnose the Geometry, Upgrade the Engine, Converge All 20

Every single first-pass divergence or blocked scope boundary had a clean, textbook mathematical root cause—zero black-box hacking, zero relaxed convergence gates, and `73/73` passing regression tests:

| What Broke or Blocked First Pass | Diagnosed Mathematical Root Cause | General Engine Upgrade (`src/midas_eval/models/`) | Result (`0` Div!) |
|---|---|---|---|
| **AI4I (`Q7`), COMPAS (`U9`), NYC 311 (`U6`)** | Unconstrained `z_theta / z_psi` plus global intercept `mu` created an additive location ridge on small group counts (`M = 3, 6`). | Opt-in `zero_sum_non_centered` + weakly-informative small-$M$ scale priors (`agent_midas.py`). | `131 / 211 / 2` div → **`0` div** (`U6` `87s`!) |
| **Eurovision (`U3`), Figure Skating (`U2`)** | `4` disconnected contest years / skating disciplines shared one global `ZeroSumNormal` (3D nullspace!) + dense non-centered funnel. | `component_zero_sum=True` (per-component `ZeroSumNormal`) + `centered` + Binomial (`judge_bt_midas.py`). | `U3`: **`14.5×` faster** (`3,630s → 251s`), `R̂<=1.008` |
| **Mario Kart (`U10`), ATP Tennis (`Q4`)** | Pairwise $K$-context LKJ lacked per-context zero-sum identifiability (2D shift nullspace) and only supported $K=2$. | General **$K$-Context `ZeroSumNormal` LKJ-Cholesky Manifold** (`unified_manifold.py`). | `U10`: `R̂=1.010`; `Q4` 3-surface **`VALID`** |
| **SUPPORT2 (`Q5`), PMLB AutoML (`Q10`)** | High per-group / per-dataset SNR triggered strong-data non-centered slow mixing (`R̂ = 1.02–1.09`). | `zero_sum_centered` (`agent_midas.py`) + `item_parameterization="centered"` (`continuous_ordinal_midas.py`). | `Q5`: `R̂<=1.003`; `Q10`: `R̂<=1.012` |
| **Cavanagh EEG/DBS (`Q1`)** | Clinical RT outliers crushed pure Wiener first-passage density (`1.6689` vs `1.2869` unpooled LogNormal). | Enabled analytical-gradient Ratcliff–Tuerlinckx `5%` uniform lapse mixture (`fast_wiener_op.py`). | Joint NLL `1.6689` → **`1.3534`** (`82%` closed) |
| **PMLB (`Q10`), Coffee (`U4`), Cacao (`U5`), ICLR (`U1`), Shelter (`U7`)** | Needed native continuous/logit-bounded Student-t, cumulative `OrderedLogistic`, and competing-risks multinomial engines. | New `continuous_ordinal_midas.py` (`ContinuousBoundedMidas`, `OrdinalMidas`, 4-class competing cause). | All `5` domains **`VALID_CONVERGED`** |

## 2. Standout Findings Across All 20 Real-World Domains

- **Where Hierarchical Bayes Clearly Beats Domain Baselines (`3 GAIN` + `3 INTERMEDIATE`):**
  - **Olympic-Era Figure Skating (`U2`, `97.5k` pairs):** Converged full-panel model (**`+10.52%` `GAIN`** vs. Unadjusted BT; **`-28.0%`** NLL on same-country pairs) confirmed **`+210.0` Elo** nationalistic bias, **`+219.3` Elo / 10 slots** skate-order inflation, and **`+633.1` Elo** technical base-value halo.
  - **PMLB AutoML Matrix (`Q10`, `20%` observed) & Specialty Coffee (`U4`, `1,309` lots):** Heavy-tailed Student-t hierarchical pooling beat Gaussian Ridge decisively (**`+0.5135` nats `GAIN`** on `Q10`, RMSE `0.1057 → 0.0950`; **`+0.1749` nats `GAIN`** on native continuous `U4`).
  - **OpenReview ICLR 2024 (`U1`), NYC 311 (`U6`), Mario Kart 64 (`U10`):** Native 6-level `OrdinalMidas` beat L2 Multinomial by **`+4.05%` `INTERMEDIATE`** on `2→1` review triage (`sigma_paper = 1.603` vs. `sigma_topic = 0.174`; per-paper reviewer anonymization disclosed); compressed `U6` edged Censored AFT (`+0.0148` nats in `87.4s`); 2D LKJ `U10` beat Static BT by `+2.41%` ($\rho = 0.362$).
- **Where It Matches Domain Specialists (`10 NEAR-TIE`s) While Surfacing Real Science & Data Bugs:**
  - **Eurovision (`U3`):** Valid full posterior proves **Televote is ~`2×` sharper than Jury** ($\kappa_J / \kappa_T = 0.517$ `[0.494, 0.540]`, $P = 1.000$)—and pre-data auditing caught **2 real conflicting Belarus → Russia 2019 duplicate ballots**.
  - **Craft Chocolate (`U5`, `2,530` bars):** Native 8-level ordinal model reveals **chocolate maker variance is `11.4×` larger than cacao origin variance** ($\sigma_{\text{maker}} = 1.107$ vs. $\sigma_{\text{origin}} = 0.097$).
  - **ATP 3-Surface Tennis (`Q4`) & Austin Animal Shelter (`U7`):** `Q4` recovers intuitive surface skill correlations (`Grass↔Hard = 0.879`, `Clay↔Hard = 0.779`, `Clay↔Grass = 0.730`); `U7` matches cause-specific adoption survival (`+0.0052` nats) while slashing 4-class outcome NLL by **`+16.95%` `GAIN`** (`0.9931 → 0.8248`).
  - **Clinical & Civic Reliability (`Q2, Q3, Q5, Q6, U8, U9`):** Matches 1PL Rasch (`Q2`), Frozen BT (`Q3`), SUPPORT2 ICU Censored AFT (`Q5`, exact `0.0000` tie across `9,105` patients), *Lancet* NMA (`Q6`, `111k` patients, auto-flagged `venlafaxine XR/IR`), NYC Restaurants (`U8`), and COMPAS (`U9`, valid full-posterior subgroup calibration slopes: `AA 0.468`, `Cauc 0.466`, `Hisp 0.232`).
- **Where Additive / Mechanistic Hierarchy Honestly Loses (`4` Tier I `LOSS` Boundaries):**
  - **Nonlinear tabular interactions (`Q7` synth `-98.1%`, `Q8` Rain `-6.92%`, `Q9` Credit `-6.24%`):** Linear additive `midas-eval` tracks L2 logistic to ~4 decimals and loses cleanly to `HistGBDT` whenever nonlinear feature interactions dominate.
  - **Cognitive RT mechanism (`Q1`, `-0.0665` nats):** Even after `5%` lapse contamination closes `82%` of the gap, mechanistic Wiener diffusion trades a modest raw-`lpd` tax vs. unpooled LogNormal for interpretable drift/boundary/DBS parameters.

---

## 3. Separate Post-DAIRA-20 `v0.3` R&D: Exact Speedups & Stacking Bayes on Top of Trees

Instead of fighting `HistGBDT` on nonlinear tabular features or wasting minutes on redundant row-level graphs, we built a **strictly separate exploratory `v0.3` track** (leaving locked DAIRA-20 receipts untouched) around two high-leverage ideas:

- **Exact Algebraic Speedups (Zero Approximation, Verified $\le 10^{-10}$ on `logp` & `dlogp`):** Lossless Binomial and log-space `(n, mean, sse)` sufficient-statistic compression cut synthetic 46.7k-trial NMA sampling **`13.6×` ESS/sec** (`33.3×` sampling) and shrank real **NYC 311 (`U6`)** from `28,485 → 13,607` exact cells (`2.09×`, valid zero-divergence fit in `86.7s`). Closed-form Sherman–Morrison marginalization delivered **`3.1–20.9×` ESS/sec** on synthetic hierarchies—while real-data node refinement honestly exposed fixed-node GH breaking on heavy censoring (`13.1`-nat error on `U6`) yet hitting `2.5 × 10⁻⁸`-nat precision on sparse binary stacking (`U8`).
- **Cross-Fitted Tree + Hierarchical Residual Stacking:** Let a cross-fitted tree learn nonlinear feature structure $\hat{p}_{i,\text{GBDT}}$ and let a Bayesian hierarchy pool sparse residual entity effects on top:

$$\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}$$

In nested date-blocked retrospective demos (`Q8`, `U8`): on sparse **NYC Restaurants (`U8`, `16,086` kitchens, max `3` inspections, `35%` unseen)**, 2-parameter GH-31 `Stacked v0.3` converged on Attempt 1 (`R̂ = 1.0010, 0` div) with the **lowest recorded NLL (`0.2482`)**—beating `GBDT(X)` by **`+2.00%`** and exploratory `GBDT + TargetEnc` by **`+1.22% [+0.10%, +2.37%]`** (near-tie vs. Sparse L2 at `+0.32% [-0.09%, +0.75%]`). On dense **Australian Rain (`Q8`, median `2,320` days/station)**, stacking beat `GBDT(X)` by **`+1.85% [+1.49%, +2.22%]`** (closing `~45%` of `MIDAS v0.2`'s gap), while `GBDT(X + Station)` remained `-3.84%` ahead—confirming that **sparse high-cardinality partial pooling is where hierarchical Bayes beats trees, while dense entity × feature interactions still belong to trees**.

![Separate Exploratory v0.3 Stage 4 Retrospective Demos on Q8, U8, and U6](figures/fig18_v03_stage4_retrospective_demos.png)

## Bottom Line

Paired with seven rounds of separate-context adversarial bouncer reviews (catching pre-fetch DST/memory bugs, real Eurovision duplicate ballots, and subtle `v0.3` imputer/gating leaks), this 20-domain audit is both a **completed stress test (`20/20 VALID_CONVERGED, 0` div)** and an **honest engineering field map**: every win, every near-tie, every first-pass failure, and every nonlinear-tree loss is public, Apache-2.0, **`73/73` tests green**, and reproducible from SHA-256-pinned sources at [`github.com/kupitzc/midas-eval`](https://github.com/kupitzc/midas-eval).
