# Fast Hierarchical Wiener Diffusion Modeling in PyMC 6 + `nutpie`

Cognitive science, neuroscience, and human–AI interaction modeling benefit from fast, differentiable **Wiener First-Passage-Time (`WienerFPT`)** likelihoods in modern PyMC 6. Alongside existing Python ecosystems such as Brown CCV's [`HSSM`](https://github.com/lnccbrown/HSSM) (which provides analytical Navarro–Fuss likelihoods in PyTensor/JAX and PyMC-compatible `DDM`/`DDM_SDV` distributions), `midas-eval` includes a compact, standalone **low-allocation fused Numba Navarro–Fuss PyTensor `Op`** (`WienerUQLogpOp` and `add_wiener_fpt_likelihood`).

This prototype attaches a scalar summed log-likelihood via `pm.Potential` (rather than a complete `RandomVariable` / predictive `Distribution` API) and compiles directly into Rust **`nutpie`** NUTS with **analytical derivatives of the implemented Navarro–Fuss series**.

---

## Why It Is Fast (Two Complementary Ideas)

1. **`UQmat` / `UQindex` Unique Design-Cell Compression (`compress_wiener_design`):**
   Rather than expanding linear predictors across all $`N_{\text{total}}`$ trials (e.g., `67,567`), `compress_wiener_design` collapses the design table to the `NUQ` unique `(participant, condition, stimulus, ...)` combinations (`2,356` cells — a `28.7×` reduction) and records the exact per-cell minimum RT floor (`min_rt_uq`).
2. **Low-Allocation Fused Numba Kernel (`WienerUQLogpOp`):**
   Standard broadcasted PyTensor series allocate large `(N_total, K)` trial-by-series intermediate tensors and evaluate *both* small-time and large-time Navarro & Fuss (2009) expansions on every trial. `WienerUQLogpOp` executes a single scalar Numba loop over all trials, evaluates **only** the active branch (`tt < 0.25` small-time vs. `tt >= 0.25` large-time) in the shifted log domain to prevent float64 tail underflow, and accumulates analytical partial derivatives $(\partial\ell/\partial\alpha, \partial\ell/\partial\beta, \partial\ell/\partial\tau, \partial\ell/\partial\delta)$ into four length-`NUQ` arrays.

### Numerical Contract & Tested Benchmarks
- **Tested Environment:** Windows 11, Python `3.12.0`, PyMC `6.4.0`, PyTensor `3.3.8`, Numba `0.68.0`, `nutpie` `0.16.11` (other OS/compiler configurations have not yet been independently tested).
- **Numerical Domain & Support Handling:** Requires finite parameters with $\alpha > 10^{-9}$, $10^{-9} < \beta < 1 - 10^{-9}$, decision time $t = RT - \tau > 10^{-12}$, and scaled time $tt = t/\alpha^2 > 10^{-150}$. Any out-of-support or non-finite trial returns `(-inf, zeros)` strictly independent of trial ordering. Both small-time and large-time branches apply exact leading-term log-domain shifting (`k=0` small-time, `k=1` large-time) so valid tails remain finite (e.g., $\alpha=1, \beta=0.5, \tau=0.2, \delta=0, RT=0.20001 \mapsto -12484.3427$).
- **Interior Accuracy Checks:** On the 8-trial, 2-cell interior test fixture (`tests/test_midas_eval.py`), summed log-density matches adaptive scalar Navarro–Fuss within `1e-12`, and analytical derivatives of the implemented series match central finite differences within `1.0e-9`–`2.4e-9` across all four parameters.
- **Single-Call Kernel Microbenchmark vs. Full Graph Evaluation:** A single warmed call to `_wiener_uq_logp_and_grads_numba` across `67,567` historical human trials (`2,356` unique cells) runs in **`8.77 ms`** on CPU. Note that in ordinary PyTensor graph execution, requesting both log-likelihood and gradients invokes the likelihood Op and gradient Op separately (two kernel evaluations); end-to-end sampling speed depends on compiler lowering and graph structure.
- **Offline Historical 17-Experiment Benchmark (Private Archive):** End-to-end 4-chain `nutpie` NUTS on `67,567` historical human trials (`17` experiments, `291` participants) ran in `819s` (`~9×` faster than 2019 8-core cluster JAGS `7,200s`) with `0` divergences (`max R-hat = 1.0784` at `300` draws/chain; for the public reproducible synthetic parameter-recovery benchmark, see [`scripts/run_track_b_wdm_recovery.py`](../scripts/run_track_b_wdm_recovery.py)).

---

## Minimal PyMC 6 + `nutpie` Prototype Usage

```python
import pymc as pm
import pytensor.tensor as pt
from midas_eval.models.wiener_fpt import add_wiener_fpt_likelihood, compress_wiener_design

# 1. Compress trial-level DataFrame (columns: participant, condition, stimulus_sign, rt, response_upper)
uq = compress_wiener_design(df, ["participant", "condition", "stimulus_sign"])
p_idx = uq.uq_table["participant"].to_numpy()
stim = uq.uq_table["stimulus_sign"].to_numpy()

# 2. Specify hierarchical DDM over only `uq.n_uq` cells and sample with Rust `nutpie`
with pm.Model():
    mu_a = pm.Normal("mu_a", 0.2, 0.5)
    mu_d = pm.Normal("mu_d", 1.0, 0.8)
    mu_t = pm.Normal("mu_t", 0.0, 1.0)
    mu_b = pm.Normal("mu_b", 0.0, 0.5)

    alpha_uq = pt.exp(pt.full(uq.n_uq, mu_a))
    beta_uq = pm.math.sigmoid(pt.full(uq.n_uq, mu_b))
    # Smooth logistic ceiling guarantees tau_uq < 0.97 * min_rt_uq with vanishing boundary gradient
    tau_uq = 0.04 + (0.97 * uq.min_rt_uq - 0.04) * pm.math.sigmoid(pt.full(uq.n_uq, mu_t))
    delta_uq = stim * mu_d

    add_wiener_fpt_likelihood(
        "wiener_lik",
        alpha_uq=alpha_uq,
        beta_uq=beta_uq,
        tau_uq=tau_uq,
        delta_uq=delta_uq,
        design=uq,
    )
    idata = pm.sample(draws=500, tune=500, chains=4, nuts_sampler="nutpie")
```

---

## Three Modeling Lessons for Clean NUTS Geometry in Large Hierarchical DDMs

1. **Eliminate ghost parameters:** Never allocate experiment- or group-level random effects for design cells that were never observed in that experiment—audit design overlap first (`midas_eval.design.audit_design_overlap`).
2. **Center strictly nested random effects:** When participants are nested inside experiments, zero-center participant offsets within each experiment to remove exact collinearity ridges against experiment baselines.
3. **Use smooth per-cell logistic bounds on $\tau$:** Mapping unconstrained $`\eta_\tau \mapsto \tau_{\min} + (0.97 \min_i RT_{\text{cell}} - \tau_{\min})\,\sigma(\eta_\tau)`$ eliminates $1/(RT - \tau)^2$ gradient cliffs near the reaction-time floor while preserving zero divergences in NUTS.
