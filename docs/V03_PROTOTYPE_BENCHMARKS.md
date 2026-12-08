# MIDAS-Eval `v0.3` R&D Prototype — Exact Compression, Marginalization Regimes & Residual Stacking

**Date:** December 7, 2026  
**Scope Boundary:** Strictly versioned **synthetic `v0.3` R&D** (`src/midas_eval/models/{marginalization,fast_marginal_op,residual_stacking}.py`, `scripts/v03/`, `docs/v03_results/`, `tests/test_v03_marginalization_and_stacking.py`). Makes **zero** changes to locked DAIRA-20 contracts, data, or outcomes, and keeps all priors unchanged in every computational benchmark.

---

## Stage 1 — Exact Algebraic Identities & Gauss–Hermite Accuracy Envelope

Implemented strictly opt-in primitives in [`src/midas_eval/models/marginalization.py`](../src/midas_eval/models/marginalization.py) (wired via default-`False` flags in `AgentMidasConfig`) and verified in [`tests/test_v03_marginalization_and_stacking.py`](../tests/test_v03_marginalization_and_stacking.py):

1. **Lossless uncensored Normal/LogNormal sufficient-statistic compression:** Compresses bitwise-identical predictor cells to `(n_c, mean_z_c, sse_z_c, sum_z_c)` in log space while keeping right-censored rows separate via exact `pm.logccdf`. Verified exact `logp` and `dlogp` parity **`<= 1e-10`** against row-level `pm.Normal` / `scipy.stats.lognorm` (both uncensored and mixed right-censored with `X_dur_cov`).
2. **Exact closed-form Sherman–Morrison Gaussian random-intercept marginalization:** Integrates conditionally independent `b_g ~ Normal(0, sigma_b)` analytically (handling both constant and varying within-group fixed predictors $\mu_{g,i}$ and composing losslessly with cell compression), plus exact conjugate conditional posterior recovery (`sample_gaussian_group_intercepts_posterior`). Verified exact `logp` and `dlogp` parity **`<= 1e-10`** against explicit block-diagonal `pm.MvNormal`.
3. **Conjugate-centered Gauss–Hermite for mixed uncensored + right-censored Normal groups:** Factors the exact Gaussian conjugate posterior $\mathcal{N}(b_g \mid \hat{b}_{g,u}, v_{g,u})$ of all uncensored rows in group $g$ *before* applying 1D GH quadrature to the bounded survival factors $\prod_j \Phi((\mu_j + b_g - c_j)/\sigma_\epsilon)$. On a dense mixed group (`n_uncens = 100, n_cens = 4, sigma_b = 0.85, sigma_eps = 0.50`), error vs `scipy.integrate.quad` drops **`~10^8×`**: **`4.57 nats` → `4.1 × 10⁻⁸ nats`** at just `K = 15` nodes.
4. **Prior-centered Binary/Binomial GH accuracy envelope (`15 / 31 / 63` nodes vs `scipy.integrate.quad`):**
   - Accurate to `< 1e-8` nats on sparse groups (`n_g <= 5, sigma_b <= 1.0`) at `K = 31`.
   - Degrades sharply on dense high-dispersion clusters (`n_g = 200..1000`, up to `51.8` nats error at `K = 15, sigma_b = 2.5`), reliably flagged by our quadrature effective-sample-size diagnostic `gh_ess -> 1.0`.
   - Strictly scoped to conditionally independent scalar random intercepts (correlated vector random effects or simultaneously marginalized crossed effects are out of scope).

---

## Stage 2 — Unchanged-Prior Speed, Scaling & MCSE Parity ([`fig16`](figures/fig16_v03_marginalization_scaling.png))

All benchmarks run `nutpie` (`4` chains × `500` tune + `500` draws) with **identical priors**, reporting end-to-end wall-clock (`compile + sample`), minimum bulk ESS/sec, and posterior parity in Monte Carlo standard error (`MCSE`) units ([`marginalization_scaling_benchmark.json`](v03_results/marginalization_scaling_benchmark.json)):

| Track / Problem | Explicit Row NUTS | Compressed / Marginalized (Same Priors) | Speedup & Convergence Outcome | Parity Receipt |
|---|---:|---:|---|---|
| **Track A (`T=50`, `N=500`)** | `23.2 ESS/s` (`R̂=1.042`) | Closed-form SM: **`161.7 ESS/s`** (`R̂=1.013, 0 div`) | **`7.0×` ESS/s**; eliminates divergence | `max MCSE |z| = 1.71` |
| **Track A (`T=250`, `N=2.5k`)** | `25.0 ESS/s` (`R̂=1.062`) | Closed-form SM: **`78.5 ESS/s`** (`R̂=1.016, 0 div`) | **`3.1×` ESS/s**; clean convergence | `max MCSE |z| = 2.41`; `b_t` recovery `r = 0.99998` |
| **Track A (`T=1,000`, `N=10k`)** | `7.1 ESS/s` (`R̂=1.113`) | Closed-form SM: **`56.7 ESS/s`** (`R̂=1.026, 0 div`) | **`8.0×` ESS/s**; rescues mixing | `max MCSE |z| = 1.15` |
| **Track A (`T=4,000`, `N=40k`)** | `0.3 ESS/s` (**`R̂=2.978` collapse!**) | Closed-form SM: **`7.3 ESS/s`** (`R̂=1.038, 0 div`) | **`20.9×` ESS/s**; rescues geometric collapse | `max MCSE |z| = 1.57` |
| **Track B2 (`46.7k` NMA trials)** | Row Bern: `1.1 ESS/s` (`68.4s`) | Lossless Binomial: **`15.0 ESS/s`** (`5.2s`); Binom+GH31: `2.5 ESS/s` (`22.7s`) | **`13.6×` ESS/s** (`33.3×` sampling) from lossless Binomial; GH31 slower than explicit Binomial | Exact bitwise posterior (Binom); GH31 `max |z| = 2.45` |
| **Track B1 (Sparse Bern `T=100..2k`)** | `T=100: 69.2`, `T=500: 71.9`, `T=2k: 24.3 ESS/s` | GH15: `115.8 / 40.5 / 6.9 ESS/s`; GH31: `58.9 / 25.5 / 2.8 ESS/s` | **Honest negative boundary:** GH15 wins at `T=100` (`1.67×`), loses on larger well-conditioned sparse Bernoulli (`K×` softplus FLOPs vs healthy non-centered `nutpie`) | `max MCSE |z| <= 1.75`; mean `|Δp| = 0.0024` |

**Takeaway:** Lossless sufficient-statistic compression (`Binomial` / LogNormal `(n, mean_z, sse_z)`) and closed-form Sherman–Morrison Gaussian marginalization (+ conjugate-centered mixed-censoring GH) are clear, zero-downside wins (`3–21×` ESS/s + funnel rescue). Prior-centered binary GH is **not** a universal speedup over well-conditioned non-centered `nutpie` on large sparse row-level Bernoulli tables; its compute trade-off favors low-`N` / funnel-prone regimes, not dense `N × K` softplus loops.

---

## Stage 3 — Cross-Fitted GBDT + Hierarchical Residual Stacking Across a Sparsity Ladder ([`fig17`](figures/fig17_v03_sparsity_ladder_stacking.png))

Model: $\operatorname{logit}(p_i) = \operatorname{logit}(\hat{p}_{i,\text{GBDT}}^{\text{GroupKFold-OOF}}) + \mu_{\text{res}} + \alpha_{g[i]}$ with $\alpha_g \sim \mathcal{N}(0, \sigma_\alpha^2)$ ([`residual_stacking.py`](../src/midas_eval/models/residual_stacking.py), [`sparsity_ladder_stacking.json`](v03_results/sparsity_ladder_stacking.json)). Compared on identical train/test splits against `GBDT (X only)`, `GBDT (X + empirical-Bayes TargetEncoded entity ID)` (since sklearn native categorical features cap at 255 cardinality), `MIDAS (Linear X + Entity)`, and the finite-sample Bayes Oracle:

1. **Zero-heterogeneity safety (`sigma_alpha = 0.0`):** `TargetEncoded GBDT` degrades held-out NLL by `+0.003` nats on pure nonlinear tabular data, while `Stacked` shrinks $\sigma_\alpha \to 0$ and matches `GBDT(X)` to `0.0001` nats (`0.5469` vs `0.5468` at $\gamma_{\text{NL}} = 1.6$).
2. **Every nonzero heterogeneity cell (`6/6` cells across $\sigma_\alpha \in \{0.5, 1.0, 1.8\} \times \gamma_{\text{NL}} \in \{0.6, 1.6\}$):** `Stacked` achieves the **lowest overall held-out NLL** of all four models. At $\gamma_{\text{NL}} = 1.6, \sigma_\alpha = 1.8$: `GBDT(X) = 0.6047`, `MIDAS Linear = 0.5958`, `GBDT+TE = 0.5439`, **`Stacked = 0.5233`** (oracle `0.4857`), with **`-0.0486` nats advantage over `GBDT+TE` on sparse known entities (`n = 1–5`: `0.5529` vs `0.6015`)** while matching `GBDT(X)` on **unseen entities (`0.6103` vs `0.6095`)**.
3. **Three-regime sparsity crossover curve ($\gamma_{\text{NL}} = 1.4, \sigma_\alpha = 1.1$, `n = 1..64` per entity):**
   - **Pure `n = 1` (zero multi-observation entities):** Binary $\sigma_\alpha$ is mathematically unidentifiable from single Bernoulli outcomes per group alone (`Stacked = 0.7597` vs `GBDT+TE = 0.7055`) — establishing a concrete identifiability floor.
   - **Sparse-to-moderate known entities (`n = 2..32`, peaking at `n = 2–8`):** `GBDT+TE` severely overfits sparse entity IDs (`0.7341` at `n = 2`, worse than `GBDT(X) = 0.6871`!), while **`Stacked` dominates every comparator** (`0.6403` at `n = 2`: **`-0.0938` nats** over `GBDT+TE`, `-0.0468` over `GBDT(X)`).
   - **Dense asymptote (`n = 64`):** `GBDT+TE` converges to the same asymptote as `Stacked` (`0.5220` vs `0.5230`).
