# Cross-Benchmark Pooling, Scaffold Contrasts, Judge Bias, and Fast PyMC 6 Diffusion Modeling in `midas-eval`

*Colin N. Kupitz, Ph.D.*  
*Reproducible PyMC 6 + `nutpie` scripts:* `run_metr_sparse_benchmark_curve.py`, `run_swebench_cross_scaffold_midas.py`, `run_unified_frontier_manifold.py`, `run_judge_bias_midas.py`, `run_2019_cma_midas_nutpie.py`

---

## Positioning & Scope

Hierarchical Bayesian evaluation is already an active research area with strong neighboring work:

- **HiBayES** (Luettgau, Coppock, Dubois, Summerfield, & Ududec, UK AISI, 2025, `arXiv:2505.05602`) established a general hierarchical Bayesian GLM framework tightly integrated with `Inspect AI` logs.
- **tinyBenchmarks** (Maia Polo et al., ICML 2024, PMLR v235) established anchor-subset IRT approximations for evaluating LLMs with fewer examples.
- **Krumdick, Wiemerslage, Ebner, Lovering, & Tanner (2026, `arXiv:2604.01418`, COLM)** (*Cost-Efficient Estimation of General Abilities Across Benchmarks*) combined multidimensional IRT with cost-aware adaptive experimental design for cross-task prediction on the WILD dataset.
- **Dubois, Coppock, Giulianelli, Jorgensen, & Flesch (2026, PMLR v306)** introduced Bayesian GLMs (in HiBayES) for quantifying LLM-as-a-Judge length, self-preference, position, and severity biases.

Accordingly, `midas-eval` does not claim hierarchical Bayes for AI evaluation as novel territory. Its specific contributions are methodological and applied: (1) **pre-fit bipartite identifiability auditing** before pooling heterogeneous designs, (2) **joint accuracy and right-censored compute modeling (`pm.logccdf`)**, (3) **coupled METR × SWE-bench LKJ pooling** with explicit model-specific divergence diagnostics, (4) **judge-specific inverse-temperature scaling** on paired human vs. LLM judgments, and (5) a **low-allocation fused Numba `WienerFPT` kernel (`8.77 ms` warmed single-call CPU microbenchmark across `67,567` trials)** for PyMC 6 + `nutpie`.

The headline predictive evidence—a `40%–48%` held-out log-loss reduction across `12` repeated sparse-evaluation splits on METR (`10%–70%` observed) alongside the unseen-family boundary where that gain fades—is detailed in [POST_01_METR_MIDAS.md](POST_01_METR_MIDAS.md). Below are the complementary cross-benchmark, scaffold, judge-bias, and diffusion-modeling studies built on the same engine.

---

## 1. Coupled METR × SWE-bench Capability Manifold ($N = 37{,}733$ Real Trials)

Pooling **23,233 METR `time-horizon-1-1` trials** (`20` models, `228` tasks across `HCAST`, `RE-Bench`, `SWAA`) with **14,500 SWE-bench Verified trials** (`29` clean submissions across `16` models, `7` bipartite-connected scaffolds, and `500` verified GitHub issues) links **25 frontier AI models** through **11 cross-benchmark bridge models** spanning `GPT-4o` (2024) through `Claude Opus 4.6` (2026).

Using a coupled LKJ Cholesky prior $`(\theta^{\text{METR}}_m, \theta^{\text{SWE}}_m) \sim \mathcal{N}_2(\mathbf{0}, \Sigma_{\text{manifold}})`$ with simultaneous additive scaffold terms (`7` scaffolds) and task/issue random effects (`728` tasks), a 4-chain × 800-draw `nutpie` fit converges cleanly ($\max \hat{R} = 1.0045$, $`\min \text{ESS}_{\text{bulk}} = 996.3`$, **`0` divergences**):

![Figure 7: Coupled METR x SWE-bench Capability Manifold](figures/fig7_unified_frontier_manifold.png)

- **METR estimand & bivariate Gaussian correlation ($\rho = 0.843$, 90% CI `[0.576, 0.964]`):** Carrying forward Post 1’s identifiability boundary, $`\theta^{\text{METR}}_m`$ represents the **METR agent-system intercept (model + default harness)** at the chosen reference task duration ($\bar{h}$), because `react` and `triframe` do not overlap across model families on METR. We estimate a correlation of `0.843` between METR agent-system intercepts at $\bar{h}$ and scaffold-adjusted SWE-bench capability. Under the fitted bivariate Gaussian model, approximately `29%` ($1 - \rho^2$) of standardized variance remains conditionally unexplained when predicting one benchmark effect from the other, evaluated at that correlation estimate. Whether similar correlation holds outside autonomous coding/agency domains remains an open empirical question.
- **Benchmark-specialization residuals across the 11 bridges (Panel B):** Standardized divergence $`\Delta_m = z(\theta_{\text{SWE}}) - z(\theta_{\text{METR}})`$ shows systematic differences: `o3` ($\Delta = -0.64$), `GPT-4o` ($-0.59$), `GPT-5.2` ($-0.32$), and `GPT-5` ($-0.30$) score higher on METR agent-system intercepts relative to scaffold-adjusted SWE-bench capability, whereas `Claude 4 Opus` ($+0.42$) and `Claude Opus 4.5` ($+0.21$) score higher on SWE-bench relative to METR (`Gemini 3 Pro` sits balanced at $+0.03$).
- **Initial held-out cross-benchmark prediction check (Panel C, fully refitted without target SWE-bench trials):** Masking 100% of SWE-bench trials for four bridge models (`Claude Opus 4.6`, `GPT-5.2`, `o3`, `Claude 3.5 Sonnet (New)`—chosen to preserve full 7-scaffold connectedness) and **refitting the entire coupled model from scratch** ($\rho$, $`\mu_{\text{SWE}}`$, scaffold offsets, repo/issue random effects, and model coordinates; $\max \hat{R} = 1.0136$, `0` divergences), we evaluate the resulting zero-shot predictions against two strictly METR-free targets:
  1. *Standalone SWE-bench-only scaffold-standardized reference (zero METR data in target):* Fitting an independent SWE-bench-only cross-scaffold IRT model yields reference standardized rates within `< 0.9 pp` of the full joint fit, and the masked refit achieves **`MAE = 4.18` pp** with **`4/4` inside 90% predictive intervals** (`Claude 3.5 Sonnet (New)`: `49.57%` ref vs. `51.41%` pred `[31.9%, 73.6%]`; `GPT-5.2`: `74.43%` vs. `76.83%` `[59.9%, 87.5%]`; `Claude Opus 4.6`: `75.76%` vs. `71.81%` `[52.7%, 83.8%]`; `o3`: `63.77%` vs. `72.32%` `[49.2%, 84.5%]`; evaluating against the full joint fit gives nearly identical `4.20 pp` MAE, `4/4`).
  2. *Strictly observable raw submission resolve rates (`k / 500`, zero modeled target):* Predicting each held-out model’s actual observed SWE-bench submission(s) on its observed scaffold (`Anthropic Tools`, `mini-v1`, `mini-v2`, propagating finite-sample Binomial draws over the 500 issues) yields **`MAE = 4.12` pp** with **`5/5` observed submissions inside 90% predictive intervals** (`Claude 3.5 Sonnet (New)` / `Anthropic Tools`: `49.00%` obs vs. `51.77%` pred; `Claude Opus 4.6` / `mini-v2`: `75.60%` vs. `71.82%`; `GPT-5.2` / `mini-v1`: `71.80%` vs. `72.66%`; `GPT-5.2` / `mini-v2`: `72.80%` vs. `76.85%`; `o3` / `mini-v1`: `58.40%` vs. `67.55%`).
  Four held-out models (five submissions) are an encouraging initial check rather than proof of long-run calibration; broader leave-one-model-out testing across additional benchmarks is needed to establish general calibration.

---

## 2. Additive Scaffold Contrasts on `SWE-bench Verified`

Unlike METR (where `react` vs. `triframe` is disconnected across lab families), the 5-scaffold `SWE-bench/experiments` panel yields a **bipartite-connected `model × scaffold` matrix** of **`21` observed model–scaffold combinations** (of `50` possible) spanning `10` models and `5` scaffolds, each evaluated on the same `500` issues (`10,500` outcomes; automated hygiene checks also caught an upstream corrupted `0/500` resolved file for `20260226_mini-v2.0.0_gemini-3-pro-high`).

![Figure 6: Cross-Scaffold SWE-bench Verified MIDAS Decomposition](figures/fig6_swebench_cross_scaffold_midas.png)

- **Estimated additive scaffold contrasts (common shift on the logit scale, holding model and 500 issue difficulties constant under the additive IRT model):** `OpenHands` (`+2.19 pp` in the 7-scaffold pool; `+1.96 pp` in the 5-scaffold frontier panel), `Sonar Foundation` (`+1.54 pp`), `Live-SWE-agent` (`+0.96 pp`), `Anthropic Tools` (`+0.19 pp`), `mini-SWE-agent v2` (`-0.46 pp`), `SWE-agent` (`-1.02 pp`), and `mini-SWE-agent v1` (`-3.99 pp`)—a `~6.1–6.2 pp` spread between `OpenHands` and `mini-v1` ($`P(\beta_{\text{OpenHands}} > \beta_{\text{mini-v1}}) = 1.000`$). The 5-scaffold percentage points are evaluated at reference model `Claude Opus 4.5` from a common logit-scale scaffold term. **A connected graph alone is not evidence of a common effect**, and observed raw gains differ substantially across models (see caveats below).
- **Model ordering with explicit posterior probabilities:** Under additive standardization across all 500 issues, `GPT-5.2` (`74.6%`, $\theta = +0.29$) edges ahead of `Claude Sonnet 4.5` (`73.2%`, $\theta = +0.10$; raw `74.8%` on Sonar) with **posterior ordering probability $`P(\theta_{\text{GPT-5.2}} > \theta_{\text{Sonnet 4.5}}) = 0.893`$**—moderate-to-strong evidence under the additive model, not certainty. Similarly, $P(\text{Opus 4.5} > \text{Opus 4.6}) = 0.872$ (Opus 4.6 has only 1 scaffold submission), $P(\text{Opus 4.6} > \text{GPT-5.2}) = 0.816$, and `Opus 4.5` vs. `Gemini 3 Pro` is nearly tied ($P = 0.591$).
- **Explicit assumptions & caveats:** Bipartite connectedness identifies additive contrasts under the specified model; it does *not* eliminate potential **model × scaffold interactions**. Moving from `mini-v1` to `OpenHands`, the raw gain was `+14.2 pp` for `Qwen3-Coder-480B`, `+6.8 pp` for `GPT-5`, and `+3.2 pp` for `Claude Opus 4.5`. For Opus 4.5, the modeled gain (`+6.1 pp`, 90% interval `4.9` to `7.4`) is above the raw one, so do not read it as any single model's gain. The `mini-v1` release also changed between these submissions. Other unmodeled differences include API/step budgets across scaffolds and submission selection effects.
- **Correction (2026-12-10):** The 5-scaffold model was rerun with more draws ($\max \hat{R} = 1.0053$, ESS `791`; previously `1.0214` and `203`). Estimates barely changed. An earlier version also gave the `Claude Opus 4.5` raw gain as `+4.8 pp`, which is its gap to the best scaffold; its `OpenHands` gain is `+3.2 pp`.

---

## 3. Observational Style & Judge-Bias Associations on Chatbot Arena 55k + MT-Bench

Building alongside LMSYS Chatbot Arena Style Control (Chiang et al., 2024) and Dubois et al. (2026) inside the same PyMC 6 + `nutpie` backend (`src/midas_eval/models/judge_bt_midas.py`, 4 chains, **`0` divergences**, $\max \hat{R} \le 1.005$):

![Figure 8: Hierarchical Bradley-Terry MIDAS on Chatbot Arena and MT-Bench](figures/fig8_judge_bias_bt_midas.png)

- **Chatbot Arena 55k (`14,463` decisive battles, top 16 models):** In an observational Bradley–Terry model adjusting for response length, markdown formatting, and slot position, a 2× longer response is associated with **`+45.4` Elo** (`+0.377` logits per $e\times$, 90% CI `[+0.340, +0.414]`), and markdown formatting with **`+32.5` Elo** per log-unit. Adjusting for these observational covariates shifts concise `gpt-3.5-turbo-1106` (`544` median chars) by **`+56.7` Elo (`+3` ranks)**, verbose `llama-2-70b-chat` (`1,608` chars) by **`-30.8` Elo (`-3` ranks)**, and `gpt-4-1106-preview` (`2,001` chars) by **`-40.2` Elo**. *Causal caveat:* Because longer, better-formatted answers can also contain genuinely more substantive content in observational battle logs, these estimates measure **observational length- and style-associated Elo shifts** rather than purely causal "free Elo"; isolating pure presentation effects requires content-preserving rewrite controls.
- **MT-Bench Human vs. GPT-4-as-a-Judge (`4,375` paired judgments):** Auditing raw slot counts revealed that `gpt4_pair` systematically placed stronger models in slot B. Introducing a **judge-specific inverse-temperature scale** ($`\kappa_{\text{GPT4}} = 1.34\times`$ human, 90% CI `[1.07, 1.61]`) prevents steeper judge discrimination from leaking into spurious position intercepts and estimates **`+144` Elo of GPT-4 self-preference** (`+0.831` logits, 90% CI `[+0.427, +1.241]`) alongside a **`4.3×` stronger observational length association** (`+59.5` vs. `+13.8` Elo per 2× length for expert humans).

---

## 4. Ecosystem Utilities: `Inspect AI` Adapter & Fast PyMC 6 `WienerFPT`

- **`Inspect AI` `.eval` Adapter (`midas_eval.adapters.inspect_log`):** Parses `.eval` ZIP containers (`header.json` + `samples/*.json`) and JSON logs directly into the canonical MIDAS schema (extracting solver chains, `model_usage` tokens, `working_time`, explicit `limit` right-censoring, and separate runtime `error`s), complementing `HiBayES` with pre-fit bipartite auditing and joint right-censored compute modeling.
- **Fused Numba `WienerFPT` for PyMC 6 + `nutpie` (`midas_eval.models.wiener_fpt`):** Complementing Brown CCV’s broader `HSSM` (`lnccbrown/HSSM`) suite, `midas-eval` ships a lightweight low-allocation fused Numba Navarro–Fuss PyTensor `Op` with exact analytical gradients (`3.55e-15` log-likelihood agreement, `~1e-9` interior finite-difference gradient agreement, `8.77 ms` warmed single-call CPU kernel microbenchmark across `67,567` trials via `UQmat` cell compression—not full inference runtime) compiling directly into Rust `nutpie` with no JAX or C++ compiler toolchain required—validated on Track B synthetic human–AI parameter recovery (`7/8` 90% CI, `0` divergences; synthetic recovery benchmark, not an empirical human–AI teaming study). See [PYMC6_WIENER_FPT_GUIDE.md](PYMC6_WIENER_FPT_GUIDE.md).

![Figure 4: Track B Synthetic Human-AI Parameter Recovery via Fused Numba WienerFPT](figures/fig4_track_b_wdm_recovery.png)
