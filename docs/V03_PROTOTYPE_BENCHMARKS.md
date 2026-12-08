# MIDAS-Eval `v0.3` R&D — Compression, Marginalization Regimes & Cross-Fitted Residual Stacking

**Date:** December 7, 2026  
**Scope Boundary:** Strictly separately versioned **`v0.3` R&D** (`src/midas_eval/models/{marginalization,fast_marginal_op,residual_stacking}.py`, `scripts/v03/`, `docs/v03_results/`, `tests/test_v03_marginalization_and_stacking.py`). Makes **zero** changes to locked DAIRA-20 (`R05` closed) contracts, numerical records, or verdicts. All Stage 4 real-data runs are explicitly labeled **post-DAIRA-20 exploratory retrospective demonstrations**.

---

## Stage 1 — Exact Algebraic Identities, Censored Recovery & GH Accuracy Envelope

Implemented strictly opt-in primitives in [`src/midas_eval/models/marginalization.py`](../src/midas_eval/models/marginalization.py) (default-`False` flags in `AgentMidasConfig`) and verified in [`tests/test_v03_marginalization_and_stacking.py`](../tests/test_v03_marginalization_and_stacking.py) (`8/8` tests passing, including Stage 4 pinned-SHA-256, forced-final-failure gate, and unseen-agency prior checks):

1. **Lossless uncensored Normal/LogNormal sufficient-statistic compression:** Compresses bitwise-identical predictor cells to `(n_c, mean_z_c, sse_z_c, sum_z_c)` in log space while keeping right-censored rows separate via exact `pm.logccdf`. Verified exact `logp` and `dlogp` parity **`<= 1e-10`** against row-level `pm.Normal` / `scipy.stats.lognorm` (both uncensored and mixed right-censored with `X_dur_cov`).
2. **Exact closed-form Sherman–Morrison Gaussian random-intercept marginalization:** Integrates conditionally independent `b_g ~ Normal(0, sigma_b)` analytically (handling varying within-group fixed predictors $\mu_{g,i}$ and composing losslessly with cell compression), plus exact conjugate conditional posterior recovery (`sample_gaussian_group_intercepts_posterior`). Verified exact `logp` and `dlogp` parity **`<= 1e-10`** against explicit block-diagonal `pm.MvNormal`.
3. **Conjugate-centered GH + survival-weighted marginalized prediction recovery (`predict_censored_normal_group_marginal_lpd`):** Factors the exact uncensored Gaussian conjugate posterior $\mathcal{N}(b_g \mid \hat{b}_{g,u}, v_{g,u})$ before integrating survival factors via GH quadrature (verified against explicit NUTS predictive `lpd` on synthetic mixed/unseen groups). On the supplied synthetic `n_uncens = 100, n_cens = 4` fixture, error vs `scipy.integrate.quad` dropped from `4.57` nats (prior-centered) to `4.1 × 10⁻⁸` nats at `K = 15`. This is a fixture-specific improvement, not a uniform accuracy guarantee — as Stage 4 `U6` confirms below, heavy per-group right-censoring still degrades fixed-node GH and requires real-data node-refinement checks.
4. **Prior-centered Binary/Binomial GH accuracy envelope (`15 / 31 / 63` nodes vs `scipy.integrate.quad`):**
   - Accurate to `< 1e-8` nats on sparse groups (`n_g <= 5, sigma_b <= 1.0`) at `K = 31`.
   - Degrades sharply on dense high-dispersion clusters (`n_g = 200..1000`, up to `51.8` nats at `K = 15, sigma_b = 2.5`). Quadrature node-weight ESS (`gh_ess -> 1.0`) acts as an early warning statistic (not a formal error bound); real datasets should always run explicit `K=15 / 31 / 63` node refinement.
   - Strictly scoped to conditionally independent scalar random intercepts.

---

## Stage 2 — Synthetic Unchanged-Prior Speed & Scaling ([`fig16`](figures/fig16_v03_marginalization_scaling.png))

All benchmarks run `nutpie` (`4` chains × `500` tune + `500` draws) with **identical priors**, reporting end-to-end wall-clock (`compile + sample`), minimum bulk ESS/sec, and `max_rhat` ([`marginalization_scaling_benchmark.json`](v03_results/marginalization_scaling_benchmark.json)):

| Track / Problem | Explicit Row NUTS | Compressed / Marginalized (Unchanged Priors) | Observed Mixing & Compute Result |
|---|---:|---:|---|
| **Track A (`T=50`, `N=500`)** | `23.2 ESS/s` (`4.17s`, `R̂=1.042`, `div=1`) | Closed-form SM: **`161.7 ESS/s`** (`2.17s`, `R̂=1.013`, `div=0`) | **`7.0×` ESS/s ratio** (`1.9×` wall-clock); clean mixing |
| **Track A (`T=250`, `N=2.5k`)** | `25.0 ESS/s` (`2.51s`, `R̂=1.062`, `div=0`) | Closed-form SM: **`78.5 ESS/s`** (`2.54s`, `R̂=1.016`, `div=0`) | **`3.1×` ESS/s ratio**; analytical `b_t` recovery `r = 0.99998` |
| **Track A (`T=1,000`, `N=10k`)** | `7.1 ESS/s` (`4.17s`, `R̂=1.113`, `div=0`) | Closed-form SM: **`56.7 ESS/s`** (`4.33s`, `R̂=1.026`, `div=0`) | **`8.0×` ESS/s ratio**; substantially improved mixing |
| **Track A (`T=4,000`, `N=40k`)** | `0.3 ESS/s` (`13.23s`, **`R̂=2.978`**, `ESS=4.6`) | Closed-form SM: **`7.3 ESS/s`** (`16.60s`, `R̂=1.038`, `ESS=121`) | **`20.9×` reported ESS/s ratio** (`16.6s` vs `13.2s` wall clock); strongly improved mixing (note `R̂=1.038` still > `1.02` at 500 draws; explicit references had `R̂ > 1.04`, so algebraic equivalence rests on Stage 1 `<= 1e-10` `logp/dlogp` proofs, not finite-chain MCSE checks alone) |
| **Track B2 (`46.7k` NMA trials)** | Row Bern: `1.1 ESS/s` (`68.37s`, `R̂=1.055`, `ESS=78`) | Lossless Binomial: **`15.0 ESS/s`** (`5.20s`, `R̂=1.055`, `ESS=78`); Binom+GH31: `2.5 ESS/s` (`22.73s`, `R̂=1.071`) | **`13.6×` ESS/s** (`33.3×` sampling, `13.1×` total wall-clock) from exact Binomial compression; GH-31 slower than explicit Binomial |
| **Track B1 (Sparse Bern `T=100..2k`)** | `T=100: 69.2`, `T=500: 71.9`, `T=2k: 24.3 ESS/s` | GH15: `115.8 / 40.5 / 6.9 ESS/s`; GH31: `58.9 / 25.5 / 2.8 ESS/s` | **Honest negative boundary:** GH-15 wins at `T=100` (`1.67×`), loses on larger well-conditioned sparse Bernoulli (`K×` softplus FLOPs vs healthy non-centered `nutpie`) |

---

## Stage 3 — Synthetic Pilot: Cross-Fitted GBDT + Hierarchical Residual Stacking ([`fig17`](figures/fig17_v03_sparsity_ladder_stacking.png))

Model: $\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{GroupKFold-OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}$ with $\alpha_g \sim \mathcal{N}(0, \sigma_\alpha^2)$ ([`residual_stacking.py`](../src/midas_eval/models/residual_stacking.py), [`sparsity_ladder_stacking.json`](v03_results/sparsity_ladder_stacking.json)). Compared against `GBDT(X)`, `GBDT(X + fold-internal TargetEncoded entity ID)`, `MIDAS (Linear X + Entity)`, and a 63-node GH **numerical Bayes reference**:

- **Zero-heterogeneity pilot (`sigma_alpha = 0.0`, 2 seeds/cell):** `GBDT+TE` degraded NLL (`+0.003` nats), while `Stacked` shrank $\sigma_\alpha \to 0$ and matched `GBDT(X)` to `0.0001` nats (`0.5469` vs `0.5468` at $\gamma_{\text{NL}} = 1.6$; note pilot chains at 500 draws included `max_rhat` up to `1.034–1.046` on two cells, so Stage 4 enforces full `R̂ <= 1.02, bulk/tail ESS >= 200, div == 0` gates).
- **Nonzero heterogeneity pilot (`6/6` cells across $\sigma_\alpha \in \{0.5, 1.0, 1.8\} \times \gamma_{\text{NL}} \in \{0.6, 1.6\}$):** `Stacked` achieved the lowest recorded aggregate NLL of all four models. At $\gamma_{\text{NL}} = 1.6, \sigma_\alpha = 1.8$: `GBDT(X) = 0.6047`, `MIDAS = 0.5958`, `GBDT+TE = 0.5439`, **`Stacked = 0.5233`** (numerical Bayes ref `0.4857`), outperforming `GBDT+TE` by `-0.0486` nats on `sparse (1–5)` while matching `GBDT(X)` on `unseen (0)`.
- **Pilot density-ladder curve (`1` seed per rung, varying total $N$):** At pure `n = 1` per entity (`N = 200`), the one-row-per-entity pilot performed poorly (`0.7597` vs `GBDT+TE 0.7055`; note $\sigma_\alpha$ is still weakly present in the likelihood through logistic attenuation of varying logit offsets, so this reflects poor finite-sample calibration/identification rather than strict mathematical nonidentifiability). On `n = 2..32` (peaking at `n = 2–8`), `Stacked` led every comparator (`0.6403` vs `GBDT+TE 0.7341` at `n = 2`), and near-tied `GBDT+TE` at `n = 64` (`0.5230` vs `0.5220`).

---

## Stage 4 — Post-DAIRA-20 Exploratory Retrospective Demonstrations (`Q8`, `U8`, `U6`) ([`fig18`](figures/fig18_v03_stage4_retrospective_demos.png))

All three demos reuse the exact frozen DAIRA-20 outer splits, matched leak-free features, and paired cluster bootstraps (`seed=20261207`, `2,000` reps). Input files are verified against pinned SHA-256 digests **before** parsing (`verify_pinned_sha256`), and any final MCMC attempt that fails the declared strict convergence gate (`max_rhat <= 1.02`, `min_ess_bulk >= 200`, `min_ess_tail >= 200`, `divergences == 0`) is excluded from headline scores and paired intervals (`headline_status = EXCLUDED_FAILED_CONVERGENCE_GATE`) while preserving its diagnostic receipt. On `Q8` and `U8`, Stage-1 OOF tree offsets use **nested 5-block date-blocked retrospective cross-fitting inside the pre-cutoff training window** (folds 1–4 train on blocks later in the training window than the held-out block, with strictly fold-local preprocessing on `Q8` and inner-partition HGBDT tuning; outer held-out test sets remain strictly future/separate — these are nested date-blocked retrospectives, not expanding-window forward-time cross-fit evaluations). Full receipts: [`docs/v03_results/stage4_retrospective_demos.json`](v03_results/stage4_retrospective_demos.json).

### 4A. `Q8` Australian Rain — Dense Seen-Station Nested Date-Blocked Retrospective (`49` Stations, Median `2,320` Train Days/Station)
- **Convergence:** `Stacked v0.3` (`centered_groups=True`, 51 dims, fold-local preprocessing) passed **Attempt 1**: `R̂ = 1.0101`, `ESS = 307.7 / 484.9`, `div = 0`, `validity_pass = True` (`144.1s`, $\hat{\sigma}_\alpha = 0.327$).
- **Model comparison against `MIDAS v0.2` (`0.3672`) and `HistGBDT` variants:**
  - `MIDAS v0.2` (linear `X` + station, DAIRA-20 ref): `0.3672`
  - `HistGBDT(X only)` (12 weather features + quarter, no station): `0.3633`
  - **`Stacked v0.3` (`HistGBDT(X)` + additive station residual):** **`0.35655`** — beats `HistGBDT(X only)` cleanly (**`+1.85% [+1.49%, +2.22%]`**, exact `1.855%`, 7-day all-station block CI) and recovers ~45% of `MIDAS v0.2`'s gap.
  - **`HistGBDT(X + Station)`:** **`0.3434`** — remains **`-3.84% [-4.88%, -2.85%]`** ahead of additive-intercept `Stacked`. This supports the model comparison; the exact mechanism behind the remaining ~55% gap (e.g., non-additive station × feature interactions or other nonlinear station-specific structure) remains open.

### 4B. `U8` NYC DOHMH Restaurants — Sparse High-Cardinality Nested Date-Blocked Retrospective (`16,086` Train CAMIS, `max n = 3`)
- **Convergence & Real-Data GH Node Refinement:** 2-parameter GH-31 marginalized `Stacked v0.3` passed **Attempt 1** cleanly: **`R̂ = 1.0010`, `ESS = 1,136 / 1,363`, `div = 0`, `validity_pass = True`** (`225.5s`, $\hat{\sigma}_\alpha = 1.231$, `min_gh_ess = 4.47`). Real-data node refinement at posterior mean verified **`|Δlogp(K=31 vs K=63)| = 2.50 × 10⁻⁸` nats** across all `19,124` training inspections (`K=15 vs K=63 = 3.94 × 10⁻⁵`).
- **Exploratory Held-Out NLL & CAMIS-Clustered 95% CIs (Matched Pre-Grade Features Only):**
  - **Overall (`n = 5,584`):** `Summary = 0.2583` | `GBDT(X) = 0.2533` | `GBDT(X+TE) = 0.2513` | `Sparse L2 = 0.2490` | `MIDAS v0.2 = 0.2487` | **`Stacked v0.3 = 0.2482`** (lowest recorded NLL in this exploratory comparison):
    - vs `Summary`: **`+3.92% [+2.45%, +5.37%]`**
    - vs `GBDT(X)`: **`+2.00% [+1.05%, +3.01%]`** (exact `2.005%`)
    - vs `GBDT(X+TE)`: **`+1.22% [+0.10%, +2.37%]`** (exploratory; CAMIS-clustered 95% CI above zero)
    - vs `Sparse L2`: `+0.32% [-0.09%, +0.75%]` (**95% CI crosses zero** — statistical near-tie)
  - **Training-only support buckets:**
    - `unseen (0)` (`n = 1,970`): `Stacked = 0.3410` vs `GBDT(X) = 0.3414`, `GBDT+TE = 0.3423`, `Sparse L2 = 0.3427` (no unseen degradation).
    - `sparse (1)` (`n = 3,380`, 60.5% of test): **`Stacked = 0.1937`** beats `GBDT(X) = 0.2011` (`+3.65% [+1.87%, +5.36%]`), edges `GBDT+TE = 0.1982` (`+2.28% [-0.002%, +4.50%]`), and near-ties `Sparse L2 = 0.1942` (`+0.24% [-0.34%, +0.80%]`).
    - `sparse (2+)` (`n = 234`): noisy small-sample slice (`GBDT+TE = 0.2507`, `L2 = 0.2522`, `Stacked = 0.2539`, vs TE `-1.28% [-9.19%, +6.01%]`).

### 4C. `U6` NYC 311 Administrative-Closure Duration (`29,833` Train [`28,485` Uncensored + `1,348` Right-Censored] → `6,348` Test)
- **Unchanged Priors (exact DAIRA-20 `U6` model):**
  - **`compressed_exact` (VALID headline fit):** Lossless compression reduced uncensored rows **`28,485 → 13,607` unique cells (`2.09×`)** while keeping all `1,348` right-censored rows exact (algebraic likelihood identity verified to `<= 1e-10` in Stage 1 and reproduced independently on `U6`). Attempt 2 passed cleanly: **`total = 86.73s` (`sample = 81.09s`), `ESS/s = 5.48`, `R̂ = 1.0125`, `ESS = 475 / 613`, `div = 0` (`validity_pass = True`), `test_lpd = -3.74415`**.
  - **`explicit_row` (FAILED gate — diagnostic receipt only, excluded from headline scores/parity CIs):** Attempt 2 ran `total = 134.05s` (`sample = 125.41s`), `3.32 ESS/s`, `R̂ = 1.0124`, `ESS = 446 / 598`, **`div = 1` (`validity_pass = False`)**. Comparing Attempt-2 wall clocks gives a **`1.55×`** final-attempt runtime ratio (`134.05s / 86.73s`), but because `explicit_row` failed the zero-divergence gate, **no `U6` predictive-parity claim is made** until a valid explicit reference fit is obtained.
  - **`hybrid_marginal_gh31` (FAILED gate — diagnostic negative boundary, excluded from headline):** Attempt 2 ran `total = 248.37s` (`1.85×` slower than `explicit_row`), `R̂ = 1.0091`, `ESS = 547 / 839`, **`div = 2` (`validity_pass = False`)**. Real-data node refinement directly exposed **`|Δlogp(K=31 vs K=63)| = 13.06` nats** (`K=15 vs K=63 = 72.19` nats) on heavy-censoring complaint types — demonstrating why lossless sufficient-statistic compression (`compressed_exact`) is the right production primitive for `U6`, not fixed-node censored GH. *(Note: the runner's hybrid predictor helper `build_u6_hybrid_fixed_mu_draws` was also aligned to `predict_agent_duration_draws(..., include_task_effects=False)` so unseen agencies integrate over their prior identically to the explicit predictor, verified by unit test.)*
- **Separately Labeled Small-$M$ Prior Ablation (`sigma_psi ~ HalfNormal(0.5)` for `M = 6` boroughs, compressed exact likelihood — VALID headline fit):** Attempt 2 `total = 90.01s`, `R̂ = 1.0091`, `ESS = 465 / 662`, `div = 0` (`validity_pass = True`), `test_lpd = -3.74417` (Attempt 1 still hit `div = 2` vs `12` under `HN(1.5)`).
