# Goldwave-Inspired Performance & Compression Upgrade Plan (`midas-eval`)

**Status:** Planned future roadmap note (no code changes executed yet; drafted 2026-12-16 by Neon under Colin N. Kupitz's direction).  
**Estimated Neon execution budget:** ~10 min wall time (~3–5% alloc) for Items 1–2; Item 3 gated on `N > 100k` continuous-covariate workloads.

---

## Already Aligned (Do Not Over-Engineer)

- `src/midas_eval/models/fast_marginal_op.py` already fuses Gauss-Hermite & Sherman-Morrison marginalization into zero-allocation `nogil=True` L1-cache Numba kernels with contiguous group slices.
- `src/midas_eval/models/marginalization.py` already compresses uncensored Normal/LogNormal cells into exact lossless sufficient statistics `(n, mean_z, sse_z, sum_z)`.
- **Auto-tier boundary:** At DAIRA-20 scale (`N < 50k`), CPU L1/L3 `nutpie` + Numba already beats GPU by avoiding PCIe launch latency. Do **not** blindly port small/medium `midas-eval` fits to CUDA.

---

## Planned Upgrade Pins

### 1. Marginalize `swe_issue` & `metr_task` in `unified_manifold.py` (Highest Immediate ROI)
- **Current bottleneck:** `src/midas_eval/models/unified_manifold.py` aggregates METR trials into Binomial cells, but still instantiates explicit per-issue (`swe_issue`) and per-task (`metr_task`) random intercepts inside NUTS.
- **Upgrade:** Route conditionally independent `swe_issue` and `metr_task` scalar intercepts through `gh_binary_intercept_marginal_logp_pytensor` (`fast_marginal_op.py`), leaving only the low-cardinality coupled LKJ `(theta_metr, theta_swe)` manifold and scaffold/family parameters in HMC geometry.
- **Verification gate:** Exact log-posterior parity check (`<= 1e-6`) + synthetic recovery + `uv run ruff check src tests scripts && uv run pytest -v`.

### 2. Write-Time Contiguous `eta` Reordering in `fast_marginal_op.py`
- **Current bottleneck:** `y_sorted` and `n_sorted` are stored contiguously by active group, while `eta[perm[p]]` still performs random gather loads and `g_eta[perm[p]]` random scatter writes on every NUTS leapfrog step.
- **Upgrade:** Reorder design rows into active-group contiguous order once at model-build time (eliminating `perm[p]` indirection inside the inner Numba loop while keeping `fastmath=False` exactness).
- **Verification gate:** Bitwise/machine-epsilon parity against existing `fast_marginal_op` unit tests + benchmark comparison on `nutpie` wall-clock.

### 3. Certified Continuous-Covariate Supercells in `marginalization.py` (Hold Until `N > 100k`)
- **Current boundary:** `compress_uncensored_lognormal_cells` requires bitwise-identical `x_cov`, collapsing to `~1×` compression whenever continuous covariates (e.g., `oof_logit_offset` in `residual_stacking.py` or continuous difficulty/time features) are present.
- **Upgrade:** Group rows via spherical / covariate-space k-means++ into supercells storing exact per-cell `(x_min, x_max)` bounding boxes to certify `|Δ log p|` analytically, with optional 1-pass exact importance-sampling reweighting of posterior draws against row-level `logp` after NUTS finishes.
- **Trigger:** Implement only when fitting `N > 100k` continuous-covariate evaluation logs where exact row-level `nutpie` exceeds interactive latency.
