# Mathematical Specification: MIDAS-Eval

This document specifies the hierarchical Bayesian measurement models in `midas-eval`, translating the **Model-based Integrative Data Analysis (MIDAS)** framework from Kupitz (2020, Ch. 3–4) into two modern domains:

- **Track A:** Joint Hierarchical IRT + Right-Censored Compute MIDAS for AI Agent Benchmarks.
- **Track B:** Hierarchical Wiener Diffusion MIDAS for Human–AI Decision-Making and Automation Bias.

---

## 1. The MIDAS Principle

In behavioral science (Kupitz, 2020, Ch. 4), pooling 15 heterogeneous spatial-congruency experiments via summary statistics obscured which cognitive mechanism drove an observed effect. MIDAS replaced post-hoc aggregation with:

1. **A trial-level likelihood** linking observed behavior (accuracy, latency, or resource usage) to latent parameters.
2. **An integrative design matrix** indexing shared and study-specific factors across partially overlapping designs.
3. **Hierarchical partial pooling** so sparse conditions borrow strength without erasing real heterogeneity.
4. **Explicit identifiability constraints, parameter recovery, and conditional posterior predictive checks.**

Critically, a cognitive likelihood must match the actual data-generating process. For AI agent coding and reasoning benchmarks, a literal two-alternative forced-choice Wiener diffusion likelihood is misspecified; accordingly, **Track A** retains the MIDAS architecture while adopting a joint binary-outcome and right-censored compute likelihood. **Track B** applies the hierarchical Wiener diffusion likelihood directly to human–AI choice and reaction-time experiments where continuous evidence accumulation is substantively warranted.

---

## 2. Track A: Agent Benchmark MIDAS

### 2.1 Indexing and Canonical Trial Observation

Each trial $`i \in \{1, \dots, N\}`$ is indexed by:

- Model / agent: $`m[i] \in \{1, \dots, M\}`$
- Harness / scaffold: $`s[i] \in \{1, \dots, S\}`$
- Benchmark suite (e.g., HCAST, RE-Bench, SWAA): $`e[i] \in \{1, \dots, E\}`$
- Task family: $`f[i] \in \{1, \dots, F\}`$
- Individual task: $`j[i] \in \{1, \dots, J\}`$ (nested within $f[i]$ and $e[i]$)

The primary task-horizon covariate is centered log-base-2 human baseline duration:

```math
h_j = \log_2(\text{human minutes}_j) - \bar{h}
```

where $\bar{h}$ is the sample mean of $`\log_2(\text{human minutes}_j)`$ over unique tasks. Each trial yields:

- Binary task outcome $`y_i \in \{0, 1\}`$ (`score_binarized`)
- Positive compute measure $`T_i > 0`$ (e.g., `tokens_count` or wall-clock `elapsed_seconds`)
- Right-censoring indicator $`c_i \in \{0, 1\}`$, where $`c_i = 1`$ denotes truncation at a known cap $`C_i`$ (e.g., `time_limit` or token budget ceiling), so the unobserved uncensored demand satisfies $`T_i^* \ge C_i`$.
- Infrastructure-failure flag (`fatal_error_from`), which is excluded from primary capability likelihoods and logged separately in audit tables rather than silently coded as agent failure.

### 2.2 Coupled Hierarchical Latent Structure

To capture the relationship between agent capability and compute expenditure (separating efficient solvers from brute-force token burners), model-level intercepts are drawn jointly from a bivariate normal prior with LKJ correlation structure:

```math
\begin{pmatrix} \theta_m \\ \psi_m \end{pmatrix} \sim \mathcal{N}_2\!\left(\mathbf{0}, \Sigma_{\text{model}}\right), \qquad \Sigma_{\text{model}} = \text{diag}(\sigma_\theta, \sigma_\psi) \, R_{\text{model}} \, \text{diag}(\sigma_\theta, \sigma_\psi)
```

where $`R_{\text{model}} \sim \text{LKJ}(\eta = 2)`$ captures the cross-model correlation $`\rho_{\text{model}}`$ between latent capability ($`\theta_m`$) and baseline log-compute ($`\psi_m`$). In implementation, non-centered Cholesky parameterization ($`\mathbf{z}_m \sim \mathcal{N}_2(\mathbf{0}, I_2)`$, $`(\theta_m, \psi_m)^\top = L_{\text{model}} \mathbf{z}_m`$) is used to prevent funnel geometry during HMC/NUTS sampling.

Task-level difficulty and compute-demand residuals can similarly be modeled either jointly via $`\Sigma_{\text{task}}`$ or hierarchically nested under task families ($`u_f \sim \mathcal{N}(0, \sigma_f^2)`$, $`v_j \sim \mathcal{N}(0, \sigma_j^2)`$).

### 2.3 Success Submodel (Hierarchical Time-Horizon IRT)

Conditional on latent parameters, binary task success follows a hierarchical logistic (Rasch / slope-varying IRT) likelihood:

```math
\eta^{\text{acc}}_i = \mu_{\text{acc}} + \theta_{m[i]} - \exp(\lambda_0 + \gamma_{m[i]}) \, h_{j[i]} + \beta^{\text{acc}}_{s[i]} + \alpha^{\text{acc}}_{e[i]} + u^{\text{acc}}_{f[i]} + v^{\text{acc}}_{j[i]}
```

```math
y_i \sim \text{Bernoulli}\!\left(\text{logit}^{-1}(\eta^{\text{acc}}_i)\right)
```

Here:
- $`\theta_m`$: latent capability of model $m$ at the reference task horizon $\bar{h}$, reference scaffold, and average suite difficulty.
- $`\omega_m = \exp(\lambda_0 + \gamma_m) > 0`$: strictly positive horizon-decay slope for model $m$ (how steeply success declines per doubling of human task length). Enforcing positivity ensures monotonic horizon curves and clean posterior transforms.
- $`\beta^{\text{acc}}_s`$: scaffold / harness offset (identifiability constraint: $`\beta^{\text{acc}}_0 = 0`$ for the reference scaffold or zero-sum contrast across scaffolds).
- $`\alpha^{\text{acc}}_e`$: benchmark-suite offset beyond `human_minutes` ($`\sum_e \alpha^{\text{acc}}_e = 0`$ or reference coding).
- $`u^{\text{acc}}_f, v^{\text{acc}}_j`$: partially pooled task-family and task-level difficulty residuals (positive $`v^{\text{acc}}_j`$ indicates an easier-than-expected task given its `human_minutes`).

**Derived Estimand — Posterior 50% Time Horizon:**
For any target scaffold $s$ and suite $e$ (or marginalized over suites), model $m$'s latent 50% success horizon in minutes is:

```math
H_{50, m}(s, e) = 2^{\,\bar{h} + \frac{\mu_{\text{acc}} + \theta_m + \beta^{\text{acc}}_s + \alpha^{\text{acc}}_e}{\exp(\lambda_0 + \gamma_m)}}
```

Unlike isolated per-model logistic regressions, $`H_{50, m}`$ pools item and task-family residuals across models, controls for unbalanced suite/scaffold coverage, and propagates full parameter uncertainty into credible intervals.

### 2.4 Right-Censored Compute Submodel

Observed log-compute $`\tilde{t}_i = \log T_i`$ is modeled as a right-censored normal variable:

```math
\mu^{\text{tok}}_i = \mu_{\text{tok}} + \psi_{m[i]} + \kappa_{m[i]} h_{j[i]} + \beta^{\text{tok}}_{s[i]} + \alpha^{\text{tok}}_{e[i]} + u^{\text{tok}}_{f[i]} + v^{\text{tok}}_{j[i]} + \phi_{\text{out}} y_i
```

```math
p(\tilde{t}_i \mid c_i, C_i) = \begin{cases} \mathcal{N}(\tilde{t}_i \mid \mu^{\text{tok}}_i, \sigma_{\text{tok}}^2) & \text{if } c_i = 0 \text{ (uncensored)} \\ 1 - \Phi\!\left(\dfrac{\log C_i - \mu^{\text{tok}}_i}{\sigma_{\text{tok}}}\right) & \text{if } c_i = 1 \text{ (right-censored at } C_i\text{)} \end{cases}
```

Notes on specification:
- In the baseline joint model (`couple_outcome_to_compute=False`), $`\phi_{\text{out}} = 0`$, and capability–compute coupling operates purely through the hierarchical covariance $`\Sigma_{\text{model}}`$ (and optionally $`\Sigma_{\text{task}}`$), avoiding collider bias on $`y_i`$.
- In diagnostic extensions (`couple_outcome_to_compute=True`), comparing uncensored compute on successes vs. failures reveals whether an agent fails quickly (early surrender/error) or burns to budget cap.

### 2.5 Identifiability & Pre-Fit Design Checks

Before sampling, `midas_eval.design.audit_design_overlap()` verifies:
1. **Connectedness of the model–suite–scaffold bipartite graph:** If a model is tested exclusively on a scaffold or suite shared by no other model, its main effect $`\theta_m`$ is confounded with $`\beta_s`$ or $`\alpha_e`$. The audit flags disconnected components explicitly rather than silently letting pooling assumptions and priors decide the split.
2. **Reference/zero-sum constraints:** Scaffold and suite effects use explicit sum-to-zero or reference-level parameterization documented in posterior metadata.
3. **Censoring and fatal-error audit:** Reports exact counts and proportions of right-censored trials and `fatal_error_from` rows by model and suite.

---

## 3. Track B: Human–AI Automation Bias WDM MIDAS (Phase 2)

For human–AI binary decision experiments recording choice $`R_i \in \{0, 1\}`$, reaction time $`RT_i > 0`$, ground-truth stimulus $`S_i \in \{-1, +1\}`$, and AI recommendation condition $`A_i \in \{\text{none}, \text{congruent}, \text{incongruent}\}`$ (or signed advice $`a_i \in \{-1, 0, +1\}`$):

```math
(RT_i, R_i) \sim \text{Wiener}(\alpha_{p[i], c[i]}, \; \beta_{p[i], c[i], a[i]}, \; \tau_{p[i], c[i]}, \; \delta_{p[i], c[i], s[i], a[i]})
```

Direct structural mapping from Kupitz (2020, Ch. 4) to human–AI interaction:

| WDM Parameter | Cognitive Interpretation (Ch. 4) | Human–AI Teaming Interpretation (Track B) |
|---|---|---|
| $`\delta_{\text{signal}}`$ | Stimulus identity discriminability | True human–AI augmentation (does AI help extract signal?) |
| $`\lambda^\delta_{\text{advice}}`$ | Spatial-congruency drift shift | Evidence-accumulation bias toward AI advice (even when wrong) |
| $`\beta_{\text{advice}}`$ | Starting-point bias | Pre-stimulus **automation bias** (jumping toward AI prior to evidence) |
| $\alpha$ | Boundary separation (caution) | Complacency / lowered caution when AI assistance is present |
| $\tau$ | Non-decision time | Cognitive & perceptual overhead of reading AI advice / explanations |

Parameter support is enforced via unconstrained link functions: $`\alpha = \exp(\eta_\alpha)`$, $`\beta = \text{logit}^{-1}(\eta_\beta)`$, $`\tau = \text{logit}^{-1}(\eta_\tau) \cdot \min_i(RT_{p[i]}) \cdot 0.95`$ (participant-bounded non-decision time preventing invalid density evaluations during sampling).

---

## 4. Validation, Assumptions, and Related Work

### 4.1 Relation to Neighboring Frameworks
`midas-eval` complements four closely related methodological frameworks:
- **HiBayES** (Luettgau, Coppock, Dubois, Summerfield, & Ududec, UK AISI, 2025, `arXiv:2505.05602`): hierarchical Bayesian GLMs for AI evaluations designed around `Inspect AI` logs.
- **tinyBenchmarks** (Maia Polo et al., ICML 2024, PMLR v235): low-cost benchmark approximation via IRT-informed anchor subsets.
- **Cost-Efficient Estimation of General Abilities Across Benchmarks** (Krumdick, Wiemerslage, Ebner, Lovering, & Tanner, 2026, `arXiv:2604.01418`, COLM): cross-task prediction on WILD via multidimensional IRT and cost-aware adaptive experimental design.
- **Quantifying Biases in LLM-as-a-Judge Evaluations** (Dubois et al., 2026, PMLR v306): Bayesian GLMs for autograder bias estimation and counterfactual simulation.

`midas-eval` specifically emphasizes (i) pre-fit bipartite connectedness auditing, (ii) joint accuracy and exact right-censored compute likelihoods, (iii) coupled cross-benchmark LKJ capability manifolds with explicit divergence diagnostics, (iv) judge-specific inverse-temperature scaling on paired human/LLM judgments, and (v) a fused Numba `WienerFPT` Op for PyMC 6 + `nutpie`.

### 4.2 Validation and Model Criticism Protocol

Every empirical claim produced by `midas-eval` requires:

1. **Parameter recovery:** Fit the exact inference pipeline to simulated data from `midas_eval.simulate` with known ground truth; verify rank correlation, posterior bias, and nominal 90% credible interval coverage.
2. **MCMC convergence diagnostics:** Report $\hat{R} < 1.01$, bulk and tail ESS, and zero (or explicitly investigated) divergences.
3. **Conditional posterior predictive checks (PPCs):** Check observed vs. posterior-predicted success rates across binned $`\log_2(\text{human minutes})`$, task-family residuals, and observed vs. predicted compute quantiles and censored tail proportions.
4. **Explicit boundary & assumption disclosure:** Distinguish observational covariate adjustments from causal effects, report pairwise posterior ordering probabilities alongside point ranks, state additive model restrictions (e.g., omitted `model × scaffold` interactions), and test both where hierarchical pooling improves prediction (repeated sparse shared-pool splits) and where it fades (unseen task families).
