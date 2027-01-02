# Goldwave-Inspired Performance & Compression Upgrade Plan (`midas-eval`)

**Status:** **Pins 1 & 2 implemented and benchmarked (2027-01-02); Pin 3 remains on hold until `N > 100k` continuous-covariate workloads.**  
**Structured receipt:** [`docs/v03_results/goldwave_upgrade_benchmark.json`](v03_results/goldwave_upgrade_benchmark.json) (reproducible via `uv run python scripts/bench_goldwave_upgrade.py`; unit tests in [`tests/test_goldwave_upgrades.py`](../tests/test_goldwave_upgrades.py)).

---

## Already Aligned (Do Not Over-Engineer)

- `src/midas_eval/models/fast_marginal_op.py` already fuses Gauss-Hermite & Sherman-Morrison marginalization into zero-allocation `nogil=True` L1-cache Numba kernels with contiguous group slices.
- `src/midas_eval/models/marginalization.py` already compresses uncensored Normal/LogNormal cells into exact lossless sufficient statistics `(n, mean_z, sse_z, sum_z)`.
- **Auto-tier boundary:** At DAIRA-20 scale (`N < 50k`), CPU L1/L3 `nutpie` + Numba already beats GPU by avoiding PCIe launch latency. Do **not** blindly port small/medium `midas-eval` fits to CUDA.

---

## Upgrade Pin Status & Measured Verification

### 1. Marginalize `swe_issue` & `metr_task` in `unified_manifold.py` — **IMPLEMENTED & AUDITED**
- **Implementation:** `build_unified_manifold_model` (`src/midas_eval/models/unified_manifold.py`) defaults to `marginalize_task_issue_intercepts=False` so existing well-conditioned callers (e.g., `scripts/run_unified_frontier_manifold.py`) retain fast explicit non-centered NUTS wall-clock, while opt-in `marginalize_task_issue_intercepts=True` (`gh_n_nodes=63, gh_adaptive=True`) routes conditionally independent `metr_task` and `swe_issue` scalar random intercepts through write-time contiguous `gh_binary_intercept_marginal_logp_pytensor(..., use_fast_numba=True, already_sorted=True, adaptive=True)` with identical priors. `summarize_unified_manifold` and `recover_swe_issue_intercept_draws` automatically recover conditional posterior draws of `v_swe_issue` via `sample_aghq_binary_group_intercepts_posterior`. Only the low-cardinality coupled LKJ `(theta_metr, theta_swe)` manifold and scaffold/suite/family/repo parameters remain in HMC geometry (free dimensions drop `230 -> 70` on the synthetic benchmark and `865 -> 137` on the real 37,733-trial METR × SWE-bench dataset).
- **Known-risk prior-centered GH audit & AGHQ resolution:** Auditing prior-centered GH against `scipy.integrate.quad` on the real 37,733-trial dataset confirmed severe peak collapse on dense/high-dispersion groups (`Real METR` 228 tasks / 76–122 trials per task: prior-centered `K=31` missed by **`3.09` nats** at `sigma=1.5`, **`11.69` nats** at `sigma=2.0`, and **`99.09` nats** at `sigma=3.0` with `minESS = 1.00`; `Real SWE-bench` 500 issues / 29 trials per issue: prior-centered `K=31` missed by **`1.79` nats** at `sigma=2.5` and **`29.31` nats** at `sigma=3.5` with `minESS = 1.00`). Replacing prior-centered nodes with mode-centered **Adaptive Gauss-Hermite Quadrature (AGHQ)** in standardized $u$-space (safeguarded 1D Newton-Bisection + exact Implicit-Function-Theorem analytical gradients) eliminated peak collapse:
  - **Real 37,733-trial METR × SWE-bench full-model parity vs `scipy.integrate.quad` (`K=63`, `sigma_mt=1.36, sigma_sj=3.08`):** **`|Δlogp| = 2.51e-07` nats** (`<= 1e-6`), **`max|Δdlogp vs FD| = 5.50e-07`**.
  - **Real dataset quadrature sweep (`K=63` vs `quad`):** Real METR `4.67e-10` (`sigma=1.5`), `3.01e-08` (`sigma=2.0`), `7.03e-06` (`sigma=3.0`, `minESS=6.01`); Real SWE-bench `5.46e-12` (`sigma=2.0`), `1.80e-10` (`sigma=2.5`), `1.29e-07` (`sigma=3.5`, `minESS=6.37`).
  - **Extreme-`sigma` (`sigma=5.0`) single-group edge cases:** Balanced dense `500/1000` dropped from `2.87` nats (prior `K=31`) to **`5.68e-13` nats** (AGHQ `K=63`); completely separated one-sided-cliff groups (`0/29` and `0/1000` at `sigma=5.0`) retain measurable finite-node tail error at `K=31` (`5.09e-05` and `2.55e-05` nats) that tightens to **`8.87e-08`** and **`3.41e-07` nats** at `K=63`.
- **Real `nutpie` BEFORE vs AFTER benchmark (`Synthetic Unified Manifold`, 12 models, 60 METR tasks, 100 SWE issues, 5,000 trials, 4 chains × 500 tune + 500 draws, identical priors):**
  - Exact logp parity vs `quad`: **`8.095e-11` nats** (`dlogp vs FD = 6.756e-08`).
  - **BEFORE (`explicit`, `230` dims):** `compile = 5.75s`, `sample = 7.69s`, `total = 13.45s`, `minESS_bulk = 116.8`, `minESS_tail = 171.2`, **`max R-hat = 1.0378`**, `ESS/s(tot) = 8.69`, `ESS/s(samp) = 15.18`, `div = 0`.
  - **AFTER (`marginalized + contiguous AGHQ-63`, `70` dims):** `compile = 9.51s`, `sample = 164.30s`, `total = 173.81s`, **`minESS_bulk = 377.8` (`3.23×` higher per draw)**, **`minESS_tail = 616.9` (`3.60×` higher)**, **`max R-hat = 1.0097`**, `ESS/s(tot) = 2.17`, `ESS/s(samp) = 2.30`, `div = 0`.
  - **Posterior parity:** `corr(theta_metr) = 0.9990`, `corr(theta_swe) = 0.9999`, `max|Δbeta_scaffold| = 0.0031`, `max|ΔSWE%| = 2.35 pp`, `max MCSE-z = 1.65`.
  - **Honest compute-vs-geometry boundary:** Marginalizing `swe_issue` and `metr_task` substantially improves HMC mixing (`R-hat: 1.0378 -> 1.0097`, `3.23×` bulk ESS/draw), but because binary/binomial logistic-normal integration lacks a closed-form Sherman-Morrison formula and requires `K=63` AGHQ evaluations per row per leapfrog step to maintain `<= 1e-6` accuracy across completely separated issues, wall-clock runtime is slower than well-conditioned explicit non-centered NUTS (`0.08×` total wall-clock, `0.25×` total ESS/s) — matching the honest Track B1/B2 boundary in `docs/V03_PROTOTYPE_BENCHMARKS.md`. Accordingly, `build_unified_manifold_model` keeps `marginalize_task_issue_intercepts=False` by default for fast well-conditioned wall-clock budgets, with opt-in `marginalize_task_issue_intercepts=True` when funnel mixing / `R-hat` / divergences limit explicit NUTS.

### 2. Write-Time Contiguous `eta` Reordering in `fast_marginal_op.py` — **IMPLEMENTED & VERIFIED (`2.25×–2.37×` SPEEDUP)**
- **Implementation:** Added zero-indirection contiguous `nogil=True, fastmath=False` Numba kernels and single-pass fused `(logp, g_eta, g_sigma)` PyTensor Ops (`GaussHermiteBinaryMarginalContiguousOp`, `AdaptiveGHBinaryMarginalContiguousOp`, `ShermanMorrisonGaussianMarginalContiguousOp`) with fail-closed `prepare_contiguous_group_ptr` / `is_group_sorted` helpers and automatic dispatch for pre-sorted `group_idx` while keeping full backward compatibility with legacy permuted callers (`force_permuted=True` preserved for parity testing). Eliminates both inner-loop `perm[p]` gather/scatter AND redundant forward/gradient kernel recomputation per NUTS leapfrog step.
- **Measured parity (`N = 40,000, G = 2,000`):**
  - GH-31 bitwise kernel diff vs legacy permuted: **`|Δlogp| = 0.0e+00`**, **`max|Δg_eta| = 0.0e+00`**, **`|Δg_sigma| = 0.0e+00`**.
  - Sherman-Morrison bitwise kernel diff vs legacy permuted: **`|Δlogp| = 0.0e+00`**, **`max|Δg_mu| = 0.0e+00`**, **`max|Δg_sigma| = 0.0e+00`**.
  - Full PyMC graph parity (`N = 12,000, G = 4,000`): **`|Δlogp| = 0.0e+00`**, **`max|Δdlogp| = 2.56e-13`** (`<< 1e-12`).
- **Measured speedup:**
  - Warmed leapfrog kernel microbenchmark (`N = 40,000, G = 2,000`): GH-31 **`71.65 ms -> 30.28 ms` (`2.37×`)**; Sherman-Morrison **`0.388 ms -> 0.171 ms` (`2.27×`)**.
  - Real `nutpie` sampling (`GH-31`, `N = 12,000, G = 4,000`, 4 chains × 400 tune + 400 draws, identical trajectory): `compile = 5.07s -> 2.28s`, **`sample = 97.21s -> 43.17s` (`2.25×` wall-clock speedup)**, **`total = 102.29s -> 45.45s` (`2.25×`)**, **`ESS/s(sample) = 18.7 -> 42.1` (`2.25×`)**, identical `minESS_bulk = 1,818.0` and `max R-hat = 1.0071`.

### 3. Certified Continuous-Covariate Supercells in `marginalization.py` — **HOLD UNTIL `N > 100k`**
- **Current boundary:** `compress_uncensored_lognormal_cells` requires bitwise-identical `x_cov`, collapsing to `~1×` compression whenever continuous covariates (e.g., `oof_logit_offset` in `residual_stacking.py` or continuous difficulty/time features) are present.
- **Upgrade:** Group rows via spherical / covariate-space k-means++ into supercells storing exact per-cell `(x_min, x_max)` bounding boxes to certify `|Δ log p|` analytically, with optional 1-pass exact importance-sampling reweighting of posterior draws against row-level `logp` after NUTS finishes.
- **Trigger:** Implement only when fitting `N > 100k` continuous-covariate evaluation logs where exact row-level `nutpie` exceeds interactive latency.
