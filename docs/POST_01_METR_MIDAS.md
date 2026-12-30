# Beyond Single-Number Time Horizons: Hierarchical Bayesian Measurement and Censored Compute on METR’s Frontier Agent Logs

*Colin N. Kupitz, Ph.D.*  
*Reproducible PyMC 6 + `nutpie` implementation:* `midas-eval` (`scripts/run_metr_sparse_benchmark_curve.py`, `scripts/run_metr_publication_suite.py`, `scripts/run_metr_cv_benchmark.py`)

---

## Executive Summary

METR’s time-horizon evaluation framework (*Measuring AI Ability to Complete Long Tasks*; `METR/eval-analysis-public`, `time-horizon-1-1`) is one of the strongest public empirical benchmarks of autonomous AI agents. Its standard analysis summarizes each model with an independent logistic curve over $`\log_2(\text{human minutes})`$, paired with hierarchical bootstrap confidence intervals.

In this note, I apply **Model-based Integrative Data Analysis (MIDAS)**—a hierarchical Bayesian measurement framework originally developed to pool heterogeneous trial-level behavioral experiments (Kupitz, 2020)—directly to all **23,233 clean AI trials** in METR’s public `runs.jsonl` (`20` frontier AI models across `HCAST`, `RE-Bench`, and `SWAA`; `79` task families; `228` unique tasks). Rather than modeling binary accuracy per model in isolation, Track A MIDAS jointly models **trial-level success** and **right-censored log-token expenditure** within a single non-centered hierarchical model (`4 chains × 1,000 draws` via `nutpie`; $\max \hat{R} = 1.0030$, $`\min \text{ESS}_{\text{bulk}} = 1{,}652`$, `0` divergences).

Five concrete findings emerge:

1. **Pre-fit identifiability audit (`model × scaffold` confounding):** Checking bipartite connectedness *before* inference shows that `model × suite` is fully connected, whereas **`model × scaffold` has zero overlap between `react` and `triframe_agent`** on HCAST and RE-Bench. Every Anthropic and Google model ran on `react`; every OpenAI reasoning model (`o1`, `o3`, `GPT-5` family) ran on `triframe_agent`. Any naive regression attempting to separate model effects from scaffold effects on this table is leaning silently on its pooling assumptions and priors.
2. **A `3×–5.5×` frontier token-burn split—and `48.9%` right-censoring on RE-Bench:** Auditing `fatal_error_from` separates `997` `usageLimits` budget terminations (exact right-censored compute observations, bringing total right-censored compute trials to `1,083`) from just `2` `serverOrTask` infrastructure errors. Jointly modeling accuracy and right-censored log-tokens exposes two distinct regimes: `Claude Opus 4.6` ($0.66\times$ mean tokens), `Claude Opus 4.5` ($0.72\times$), and `Gemini 3 Pro` ($0.76\times$) occupy the high-capability/low-token quadrant, whereas `GPT-5.2` ($2.58\times$), `GPT-5.1-Codex-Max` ($3.07\times$), `GPT-5.3-Codex` ($1.85\times$), and `o3` ($3.60\times$) burn `3×–5.5×` more tokens on the same tasks—an effect that remains confounded with `triframe` vs. `react` until cross-scaffold trials exist.
3. **Extrapolation uncertainty and SWAA ceiling sensitivity:** Propagating `79`-family and `228`-task variance highlights substantial uncertainty whenever 50% time horizons ($`H_{50}`$) extrapolate near or past the 30-hour task ceiling (`Claude Opus 4.6`: median `1,658 min`, 90% CI `[420, 12,184]` in the 3-suite fit). Testing a direct sensitivity refit excluding sub-minute `SWAA` tasks (`M2`: `HCAST + RE-Bench` only, $\max \hat{R} = 1.0073$, `0` divergences) leaves models #2–#10 virtually invariant (`ratio = 0.95–1.02`) while attenuating `Claude Opus 4.6` by `22%` (`1,658 → 1,285 min`; slope steepening `0.54 → 0.59`). Sub-minute ceiling saturation partially flattens the estimated slope, though Opus 4.6 still retains the shallowest decay slope on multi-minute/multi-hour tasks.
4. **Task families systematically breaking the `human_minutes` scaling law:** Hierarchical task-family random effects ($`u_f`$) isolate families that are systematically easier for AI than human duration predicts—including `interpret_data` (`+3.26` logits), `audio_classification` (`+2.96`), `hackthebox` (`+2.66`), and `code2code` (`+2.61`)—versus families dramatically harder for AI than human baselines predict: `continue_pattern` (`-3.72`), `spn_cryptanalysis` (`-3.66`), `implement_ace_oauth` (`-2.97`), and `automatic_jailbreak` (`-2.54`).
5. **Mechanism and boundary of out-of-sample predictive gains:** Across the tested METR splits, reusing task and family difficulty estimates improves held-out prediction at observation rates from `10%` to `70%`. Pooling model parameters explains part of the improvement at low coverage; shared task structure accounts for the persistent advantage at higher coverage:
   - *Repeated masking on shared task pools (`12` splits: `10%`, `20%`, `40%`, `70%` observed $\times$ `3` seeds across `5` frontier models on HCAST + RE-Bench; strictly accuracy-only with all withheld model–task rows excluded):* Full Hierarchical MIDAS beats both unpooled logistic regression and an otherwise identical model-only hierarchical ablation on `12/12` splits—with mean per-seed log-loss reductions of **`47.6% ± 10.4%`** at `10%` observed (`0.600 → 0.305`), **`44.7% ± 2.7%`** at `20%` (`0.522 → 0.288`), **`40.3% ± 3.7%`** at `40%` (`0.450 → 0.269`), and **`42.2% ± 1.9%`** at `70%` (`0.425 → 0.246`), while nearly halving ECE (`0.065–0.083 → 0.037–0.047`).
   - *Unseen task families on a dense, balanced matrix (5-fold CV over 79 families):* MIDAS marginal predictions and unpooled logistic regression essentially tie (`LogLoss 0.3181` vs. `0.3151` overall; `0.470` vs. `0.464` on HCAST). Because the two evaluations vary both coverage and task familiarity, the decisive boundary is whether learned task/family structure can be reused, not data density alone.

### Relation to Existing AI Evaluation Methodology

Hierarchical Bayesian modeling and IRT for AI evaluation already have strong neighboring frameworks—most notably UK AISI’s **HiBayES** (Luettgau, Coppock, Dubois, Summerfield, & Ududec, 2025, `arXiv:2505.05602`, designed around `Inspect AI` logs for small-sample hierarchical GLMs), **tinyBenchmarks** (Maia Polo et al., ICML 2024, PMLR v235, anchor-subset IRT estimation), and **Krumdick et al. (2026, `arXiv:2604.01418`, COLM)** (*Cost-Efficient Estimation of General Abilities Across Benchmarks*, multidimensional IRT with adaptive experimental design on WILD). The distinct focus here is combining **pre-fit bipartite identifiability auditing**, **joint accuracy and exact right-censored compute modeling (`pm.logccdf`)**, **ceiling sensitivity refits**, and **explicit mechanism/boundary testing** separating model shrinkage from reusable task/family difficulty.

---

## 1. The Measurement Problem

In cognitive modeling, analyzing accuracy in isolation from response time obscures whether an intervention improved signal extraction or merely shifted response caution. An analogous measurement trap arises in AI agent evaluations:

- **Uneven task and scaffold overlap** confounds model capability with benchmark mix and harness choice.
- **Accuracy without compute expenditure** equates an agent that solves a task cleanly in 20k tokens with one that burns 200k tokens and hits budget caps on 10% of runs.
- **Unpooled per-model curves** discard shared item-level and task-family difficulty structure—wasting massive statistical power whenever new models are evaluated on partial task subsets—and obscure systematic residuals against `human_minutes`.

MIDAS addresses this by specifying a single trial-level generative model:

```math
\eta^{\text{acc}}_i = \mu_{\text{acc}} + \theta_{m[i]} - \exp(\lambda_0 + \gamma_{m[i]}) \, h_{j[i]} + \alpha^{\text{acc}}_{e[i]} + u^{\text{acc}}_{f[i]} + v^{\text{acc}}_{j[i]}
```

```math
\mu^{\text{tok}}_i = \mu_{\text{tok}} + \psi_{m[i]} + \kappa_{m[i]} h_{j[i]} + \alpha^{\text{tok}}_{e[i]} + u^{\text{tok}}_{f[i]} + v^{\text{tok}}_{j[i]}
```

where $`h_j = \log_2(\text{human minutes}_j) - \bar{h}`$, model capability and log-token intercepts are coupled through an LKJ Cholesky bivariate prior $`(\theta_m, \psi_m) \sim \mathcal{N}_2(\mathbf{0}, \Sigma_{\text{model}})`$, binary outcomes use exact sufficient-statistic Binomial aggregation, and right-censored compute trials ($`c_i = 1`$) contribute the exact normal survival log-likelihood $`\log(1 - \Phi((\log C_i - \mu^{\text{tok}}_i)/\sigma_{\text{tok}}))`$ via `pm.logccdf`.

Critically, because the pre-fit bipartite audit confirmed that `model × scaffold` is disconnected on HCAST/RE-Bench, scaffold main effects are intentionally omitted from the primary model (`include_scaffold_effects=False`) so $`\theta_m`$ and $`\psi_m`$ represent the honest, identifiable **agent-system estimand (model + default harness)**.

---

## 2. Empirical Results on METR `time-horizon-1-1`

![Figure 1: MIDAS-Eval Frontier Capability, Time Horizons, and Task-Family Residuals](figures/fig1_metr_frontier_midas.png)

### Key Posterior Estimates (`M1`, 4 chains × 1,000 draws)

| Model | Harness Regime | MIDAS $`H_{50}`$ (min) | Unpooled $`H_{50}`$ (min) | $\theta$ (Capability) | Relative Token Mult ($e^\psi$) | Censored Rate |
|---|---|---:|---:|---:|---:|---:|
| **Claude Opus 4.6** | `react` | **1,658** *(M2 no-SWAA: 1,285)* | 825 | +1.92 | **0.66×** | 2.2% |
| **GPT-5.3-Codex** | `triframe` | **476** *(M2: 453)* | 396 | +1.96 | **1.85×** | 7.7% |
| **GPT-5.2** | `triframe` | **471** *(M2: 450)* | 401 | **+2.63** | **2.58×** | 10.4% |
| **Claude Opus 4.5** | `react` | **298** *(M2: 288)* | 315 | +1.94 | **0.72×** | 1.2% |
| **GPT-5.1-Codex-Max** | `triframe` | **209** *(M2: 209)* | 241 | +2.51 | **3.07×** | 9.1% |
| **Gemini 3 Pro** | `react` | **190** *(M2: 193)* | 230 | +2.27 | **0.76×** | 1.4% |
| **GPT-5** | `triframe` | **172** *(M2: 172)* | 205 | +1.79 | **1.75×** | 5.2% |
| **o3** | `triframe` | **95** *(M2: 97)* | 131 | +1.87 | **3.60×** | 10.8% |

Notice the slope–intercept trade-off invisible in single-number rankings: `GPT-5.2` ($\theta = +2.63$) and `Gemini 3 Pro` ($\theta = +2.27$) exceed `Claude Opus 4.6` ($\theta = +1.92$) at the reference horizon $\bar{h}$, yet `Claude Opus 4.6` leads on extrapolated $`H_{50}`$ because its horizon-decay slope ($\omega = 0.54$ full; `0.59` without SWAA) is markedly shallower than `GPT-5.2` (`0.82`/`0.85`) or `Gemini 3 Pro` (`0.98`/`1.04`).

---

## 3. Model Criticism: Where MIDAS Fits and Where It Exposes Misspecification

Consistent with the validation standards in Kupitz (2020), aggregate fit metrics are never sufficient; conditional posterior predictive checks (PPCs) are used explicitly to look for where the model breaks.

![Figure 2: Conditional Accuracy & Compute PPCs and SWAA Ceiling Sensitivity](figures/fig2_metr_diagnostics_and_sensitivity.png)

- **Accuracy calibration (Figure 2A):** Across six human-horizon quantile bins spanning `0.019 min` to `1,800 min`, observed and posterior-predicted pass rates agree within `0.001` (`6/6` bins inside 90% PPC intervals; in-sample Brier `0.0505`).
- **Compute-submodel PPC exposes suite heteroscedasticity (Figure 2B):** Although model-level median log-tokens track closely ($r = 0.9789$, MAE `0.276` log-units, mean PPC/observed IQR ratio `0.998`), conditioning by suite reveals a structural limitation of a single homoscedastic residual scale $`\sigma_{\text{tok}}`$: single-turn `SWAA` trials have a much tighter empirical log-token IQR (`0.660`) than predicted by the pooled scale (`1.513`), whereas `HCAST` (`3.280` obs vs. `3.082` pred) and `RE-Bench` (`2.575` obs vs. `2.446` pred; **`48.9%` right-censored**) are far wider. A natural v0.2 refinement is suite-specific residual scales $`\sigma_{\text{tok}, e}`$ and heavier-tailed Student-$t$ log-compute errors.
- **SWAA ceiling sensitivity (Figure 2C):** Removing `SWAA` confirms that `9` of the top `10` models shift by less than `5%`, while `Claude Opus 4.6` tightens from `1,658 min` to `1,285 min`, directly quantifying the upper-ceiling leverage of sub-minute tasks.

---

## 4. Out-of-Sample Generalization: Repeated Sparse-Evaluation Curve and Honest Limits

![Headline Benchmark: Repeated Multi-Sparsity Prediction on METR](figures/fig0_sparse_eval_headline.png)

![Figure 3: 5-Fold Held-Out Task-Family Cross-Validation](figures/fig3_metr_cv_benchmark.png)

Evaluating repeated multi-sparsity splits alongside the 5-fold unseen-family CV isolates *why* hierarchical MIDAS improves prediction and *where* the gain disappears:

| Out-of-Sample Evaluation Regime | Unpooled Logistic Log-Loss | Model-Only Pooled (No IRT) | MIDAS Log-Loss *(Mean Per-Seed Δ)* | ECE (Unpooled → MIDAS) | Takeaway |
|---|---:|---:|---:|---:|---|
| **Sparse `10%` Obs** *(3 seeds, HCAST + RE-Bench)* | `0.600 ± 0.152` | `0.479 ± 0.051` | **`0.305 ± 0.034` (-47.6% ± 10.4%)** | `0.083 → 0.047` | Model shrinkage cuts cross-seed SD ~3× (~9× in variance); shared task/family IRT drives the larger remaining drop. |
| **Sparse `20%` Obs** *(3 seeds, HCAST + RE-Bench)* | `0.522 ± 0.066` | `0.487 ± 0.053` | **`0.288 ± 0.031` (-44.7% ± 2.7%)** | `0.083 → 0.045` | Consistent `41.8%–47.1%` per-seed log-loss reduction across all 3 seeds. |
| **Sparse `40%` Obs** *(3 seeds, HCAST + RE-Bench)* | `0.450 ± 0.028` | `0.443 ± 0.024` | **`0.269 ± 0.026` (-40.3% ± 3.7%)** | `0.065 → 0.037` | Model shrinkage nearly vanishes; reusable task/family difficulty accounts for almost all remaining gain. |
| **Sparse `70%` Obs** *(3 seeds, HCAST + RE-Bench)* | `0.425 ± 0.041` | `0.423 ± 0.041` | **`0.246 ± 0.028` (-42.2% ± 1.9%)** | `0.076 → 0.039` | Even after attempting 70% of tasks, learned deviations from `human_minutes` keep improving prediction on the remaining 30%. |
| **Dense Unseen Task Families** *(5-fold CV, 79 families)* | `0.315` *(HCAST `0.464`)* | — | **`0.318`** *(HCAST `0.470`)* | `0.011 → 0.026` | Boundary condition: when target family effects cannot be reused and training data is dense/balanced, unpooled curves match marginal accuracy. |

**Validation & aggregation details (`scripts/run_metr_sparse_benchmark_curve.py`):**
- **No leakage from compute/token observations:** For every withheld `(model, task)` pair, the entire trial rows (both binary success and token observations) are removed prior to fitting (`tr_df = df_ai.loc[~is_test]`). Moreover, both the model-only ablation and full MIDAS run strictly accuracy-only (`include_compute_submodel=False, couple_model_effects=False`) under identical specifications (`include_model_horizon_slopes=True, include_suite_effects=True, include_scaffold_effects=False`), toggling only `include_task_family_effects` and `include_task_effects`.
- **Summary statistics convention:** All `±` values denote sample standard deviations across the three random seeds (`101, 202, 303`). Percentage reductions in the table report the **mean ± SD of the three seed-specific percentage reductions** (`-47.6% ± 10.4%` at `10%`, where seed reductions are `58.5%`, `46.3%`, and `37.8%`). Computing the reduction directly from the displayed cross-seed mean losses (`0.600 → 0.305`) gives `-49.1%` at `10%` (`-44.8%`, `-40.3%`, `-42.2%` at `20%`, `40%`, `70%`), which is what Figure 0B annotates above the cross-seed mean bars.
- **Mechanism interpretation:** Because the shared-pool sweeps and the 5-fold unseen-family CV vary both coverage and task familiarity, the difference should not be attributed to data density alone; the model-only ablation shows that hierarchical model shrinkage stabilizes estimates at low coverage (`10%`), whereas reusable task and family difficulty structure explains the sustained improvement through `70%` coverage.

---

## 5. Same Framework, Different Hat: Track B Human–AI Automation Bias WDM

The identical MIDAS workflow applies directly to **human–AI teaming experiments** by swapping the likelihood from IRT + censored compute to an auto-differentiable pure-PyTensor **Navarro–Fuss Wiener Diffusion Model** (`src/midas_eval/models/human_ai_wdm.py`, validated to `< 1e-9` against adaptive scalar Navarro–Fuss).

![Figure 4: Track B Human-AI Automation Bias WDM MIDAS Recovery](figures/fig4_track_b_wdm_recovery.png)

In a synthetic 16-participant hierarchical choice/RT study (`1,152` trials; `4 chains × 500 draws` via `nutpie`, `40.0s`, `0` divergences), naive accuracy shows an overall AI speedup (`0.759 → 0.840` accuracy; median RT `0.566s → 0.485s`) while masking an incongruent-AI error collapse (`0.610`). Track B WDM MIDAS cleanly recovers all five underlying cognitive mechanisms simultaneously (`7/8` = `87.5%` 90% CI coverage across population parameters): genuine signal augmentation ($\Delta\delta = +0.423$, true $+0.350$), AI complacency/caution drop ($\Delta\log\alpha = -0.208$, true $-0.180$), pre-evidence automation bias ($`\beta_{\text{logit}} = +0.526`$, true $+0.550$), advice-congruency drift shift ($\lambda = +0.366$, true $+0.450$), and reading overhead ($\Delta\tau = +71\text{ ms}$, true $+60\text{ ms}$).

---

## Reproducibility

```powershell
uv sync --python 3.12 --extra bayes --extra dev
uv run pytest -v
uv run python scripts/run_metr_sparse_benchmark_curve.py
uv run python scripts/run_metr_publication_suite.py
uv run python scripts/run_metr_cv_benchmark.py
uv run python scripts/run_track_b_wdm_recovery.py
```
