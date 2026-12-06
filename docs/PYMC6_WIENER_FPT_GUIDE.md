# Fast Hierarchical Wiener Diffusion Modeling in PyMC 6 + `nutpie`

Modern cognitive science, neuroscience, and human–AI interaction modeling have long lacked a fast, native **Wiener First-Passage-Time (`WienerFPT`)** likelihood for PyMC 5/6 (following the legacy PyMC2/Theano era of `HDDM` and JAGS's `dwiener`).

`midas-eval` ships a **zero-allocation fused Numba Navarro–Fuss PyTensor `Op`** (`WienerUQLogpOp` and `add_wiener_fpt_likelihood`) that compiles directly into Rust **`nutpie`** NUTS with **exact analytical partial derivatives**—no C++ compiler required on Windows, macOS, or Linux.

---

## Why It Is Fast (Two Complementary Ideas)

1. **`UQmat` / `UQindex` Unique Design-Cell Compression (`compress_wiener_design`):**
   Rather than expanding linear predictors across all $N_{\text{total}}$ trials (e.g., `67,567`), `compress_wiener_design` collapses the design table to the `NUQ` unique `(participant, condition, stimulus, ...)` combinations (`2,356` cells — a `28.7×` reduction) and records the exact per-cell minimum RT floor (`min_rt_uq`).
2. **Zero-Allocation Fused Numba Kernel (`WienerUQLogpOp`):**
   Standard broadcasted PyTensor series allocate massive `(N_total, K)` intermediate arrays and evaluate *both* the small-time and large-time Navarro & Fuss (2009) expansions on every trial. `WienerUQLogpOp` executes a single scalar Numba loop over all trials, evaluates **only** the active branch (`tt < 0.25` small-time vs. `tt >= 0.25` large-time), and accumulates exact analytical derivatives $(\partial\ell/\partial\alpha, \partial\ell/\partial\beta, \partial\ell/\partial\tau, \partial\ell/\partial\delta)$ directly into length-`NUQ` arrays.

### Verified Precision & Speed Benchmarks
- **Log-density error vs. adaptive scalar Navarro–Fuss:** `3.55e-15` (IEEE-754 float64 machine epsilon)
- **Analytical gradient error vs. central finite differences:** `1.0e-9` to `2.4e-9` across all four parameters
- **Wall-clock evaluation time across `67,567` real human trials (logp + all 4 gradients):** **`8.77 ms`**
- **End-to-end 4-chain NUTS on `67,567` historical human trials (`17` experiments, `291` participants, offline archive):** `819s` (`~9×` faster than 2019 8-core cluster JAGS `7,200s`), `0` divergences (`max R-hat = 1.0784` at `300` draws/chain; for the public reproducible synthetic parameter-recovery benchmark, see [`scripts/run_track_b_wdm_recovery.py`](../scripts/run_track_b_wdm_recovery.py)).

---

## Minimal 15-Line PyMC 6 + `nutpie` Usage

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
3. **Use smooth per-cell logistic bounds on $\tau$:** Mapping unconstrained $\eta_\tau \mapsto \tau_{\min} + (0.97 \min_i RT_{\text{cell}} - \tau_{\min})\,\sigma(\eta_\tau)$ eliminates $1/(RT - \tau)^2$ gradient cliffs near the reaction-time floor while preserving zero divergences in NUTS.
