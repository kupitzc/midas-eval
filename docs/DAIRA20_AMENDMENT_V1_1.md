# DAIRA-20 Amendment v1.1 — Executable Contracts, Non-Contradictory Rubric & Engine Boundaries

**Author:** Colin N. Kupitz, Ph.D.  
**Amendment Date:** December 7, 2026  
**Original Frozen Checkpoint:** [`d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f`](https://github.com/kupitzc/midas-eval/commit/d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f) (December 7, 2026, 10:38:56 AM PT)  
**Status:** **PROPOSED AMENDMENT v1.1 — SYNTHETIC CONTRACT VALIDATION COMPLETE; UNACCESSED CONFIRMATORY DOMAINS HELD PENDING SIGN-OFF**  
**Companion Files:** [`docs/PREREGISTRATION_DAIRA20.md`](PREREGISTRATION_DAIRA20.md) (v1.0 preserved) · [`docs/DAIRA20_ACCESS_AND_DEVIATIONS.md`](DAIRA20_ACCESS_AND_DEVIATIONS.md) · [`docs/daira20_registry.json`](daira20_registry.json) (`v1.1`) · [`scripts/daira20/validate_registry.py`](../scripts/daira20/validate_registry.py)

---

## 1. Purpose of Amendment v1.1

Following commit `d3508d0`, a separate-context AI-assisted preregistration and code-contract audit identified concrete operational ambiguities in the v1.0 outline (contradictory single-verdict labels, scale-dependent percentage scoring for continuous densities, compound endpoints, source/builder mismatches, and unstated source-level split integrity rules). Concurrently, an initial 4-domain engineering pilot (`Q1, U2, U4, U10`) was executed on real upstream data before the audit arrived.

Rather than quietly overwriting history or pretending every v1.0 row is ready, Amendment v1.1:
1. Preserves commit `d3508d0` untouched and reclassifies the already-fitted Wave 1 pilot (`Q1, U2, U4, U10`) strictly as **exploratory engineering pilot** (never relabeled untouched confirmatory).
2. Replaces the ambiguous single verdict with **five orthogonal scorecard columns**.
3. Enforces a **single primary predictive endpoint, proper scoring rule, and unit-invariant margin** per domain.
4. Audits all 20 rows honestly against what `midas-eval`'s public builders *actually implement today*, marking unsupported or source-blocked rows explicitly as `blocked` rather than silently inventing data or undocumented extensions.
5. Integrates targeted fail-fast engine validation and sampler-geometry fixes into `src/midas_eval/` with synthetic unit tests.

---

## 2. Explicit Amendment Change Log (v1.0 → v1.1)

| Area | v1.0 Claim (`d3508d0`) | v1.1 Amended Contract | Reason | Affected Domains | Data / Outcome Access |
|---|---|---|---|---|---|
| **Verdict structure** | Single label (`STRONG WIN`, `CALIBRATION / HYGIENE WIN`, `TIE`, `MISS / BOUNDARY`). | Five orthogonal columns: `execution_status`, `vs_summary_band`, `vs_domain_band`, `diagnostics`, `ranking_sensitivity`. | Eliminates contradictions (e.g., beating naive while lagging domain baseline) and fills intermediate gaps. | All 20 | Wave 1 (`Q1, U2, U4, U10`) accessed; other 16 unaccessed. |
| **Continuous log-scoring** | Percentage reduction of NLL applied uniformly. | Binary NLL uses complete relative bands (`GAIN ≥ 5%`, `NEAR-TIE ±2%`, `LOSS < -5%`, `INTERMEDIATE` otherwise); continuous/censored densities use **absolute $\Delta\text{lpd}$ (nats/obs)** via posterior predictive density $\log(\frac{1}{S}\sum_s p(y_i\mid\theta^{(s)}))$. | Percentage NLL is not invariant to outcome units (e.g., seconds vs. ms shifts NLL by $\log 1000$). | `Q1, Q5, U6, U7, U10` | `Q1, U10` accessed; `Q5, U6, U7` unaccessed. |
| **Primary endpoint** | Compound metric strings mixing NLL, ECE, C-index, rank reversals. | Exactly **one** primary predictive endpoint, scoring rule, scoring unit, and aggregation rule per domain; ECE, C-index, and rank swaps are strictly secondary. | Prevents metric cherry-picking and separates proper scoring rules from calibration/ordering diagnostics (Gneiting & Raftery, 2007). | All 20 | Wave 1 accessed; other 16 unaccessed. |
| **Tier & comparator framing** | "Quantitatively Mature vs. Under-Informed Fields"; "domain SOTA"; "decision corrections". | **Tier I: Domain-Baseline Comparisons** vs. **Tier II: Summary-Baseline Comparisons**; named reproducible **domain baseline**; **model-based ranking sensitivity** unless independently validated. | Avoids unsupported disciplinary claims and prevents treating model-dependent rank changes as self-validating truth. | All 20 | Wave 1 accessed; other 16 unaccessed. |
| **Tier II aggregate rule** | "Clear majority" without integer rule or denominator. | Fixed-roster literal majority **$\ge 6 / 10$** primary predictive `GAIN`s against the summary baseline on the original 10 Tier II IDs (`U1–U10`). Blocked, failed, inconclusive, and pilot-accessed domains stay in the denominator (eligible-confirmatory-only rate reported secondarily). | Makes aggregate claim falsifiable and prevents denominator inflation/shrinkage. | `U1–U10` | `U2, U4, U10` pilot-accessed; 7 unaccessed. |
| **Source & engine honesty** | Implied all 20 datasets were real observational login-free inputs runnable on existing v0.1 builders without extension. | Explicitly flags `Q7` as **synthetic**; blocks `Q10` (PMLB file is metadata only) and `U1` (gated login + unverified persistent reviewer ID); registers `eurovision-votes.csv` for `U3`; marks multi-covariate/3-context/competing-risk domains (`Q4, Q5, Q7–Q9, U5–U9`) `blocked` pending declared adapter/model specs; adds fail-fast binary/tie guards in `judge_bt_midas` & `unified_manifold` and censored-cap handling in `design.py`. | Prevents silent integer truncation (`0.5 → 0`, `0.75 → 0`), unmodeled covariate illusions, and hidden scope expansion. | `Q4, Q5, Q7–Q10, U1–U10` | `U2, U4, U10` pilot-accessed; remaining unaccessed. |
| **Retry & runtime gate** | Open-ended "adjustable if wall-clock exceeds 10 min". | Finite **convergence-only retry schedule** (max 2 attempts; never triggered by held-out score; explicit terminal `CONVERGENCE_FAILED` / `RUNTIME_CAPPED` status). | Prevents adaptive stopping or score-driven retries. | All 20 | Wave 1 accessed; other 16 unaccessed. |
| **Wave 1 classification** | Engineering pilot & confirmatory verdict combined. | Wave 1 (`Q1, U2, U4, U10`) permanently classified `exploratory_pilot_accessed`; synthetic fixtures validate contracts before untouched confirmatory domains run. | Protects confirmatory validity against outcome-aware development (Cawley & Talbot, 2010). | `Q1, U2, U4, U10` | Accessed in `run_wave1.py`. |

---

## 3. Orthogonal Scorecard & Unit-Invariant Scoring Rules

Every domain reports **five separate fields**—never collapsed into one ambiguous verdict:

1. **`execution_status`**: `VALID_CONVERGED` | `CONVERGENCE_FAILED` | `RUNTIME_CAPPED` | `BLOCKED` | `EXPLORATORY_PILOT_ACCESSED` | `INVALID_DATA`.
2. **`vs_summary_band`**: Descriptive comparison vs. the named naive/summary baseline (computed only when `execution_status` has valid held-out predictions).
3. **`vs_domain_band`**: Descriptive comparison vs. the named domain baseline (independent of `vs_summary_band`; `UNAVAILABLE` if no domain comparator applies).
4. **`diagnostics`**: Convergence stats (`max_rhat`, `min_ess_bulk`, `min_ess_tail`, `divergences`), `design.py` bipartite connectedness, data-hygiene flags, and secondary calibration (`ECE`)—never substituted for proper scoring.
5. **`ranking_sensitivity`**: Model-based top-$k$ turnover / Spearman $\rho$ under explicitly defined entity eligibility and tie rules—labeled **sensitivity**, not validated decision correction.

### Complete Non-Contradictory Descriptive Bands

- **Binary / Discrete Proper NLL** (requires finite strictly positive baseline mean NLL $L_0 > 0$ and finite MIDAS mean NLL $L_m \ge 0$; define $r = (L_0 - L_m) / L_0$):
  - `GAIN`: $r \ge 0.05$
  - `NEAR-TIE`: $-0.02 \le r \le 0.02$
  - `LOSS`: $r < -0.05$
  - `INTERMEDIATE`: all remaining finite $r \in [-0.05, -0.02) \cup (0.02, 0.05)$
  - `INVALID_BASELINE` / `INVALID_PREDICTION`: non-finite or $L_0 \le 0$.
- **Continuous / Censored Log Predictive Density** (requires domain-prespecified practical margin $\delta_{\text{nats}} > 0$ in **nats per observation**, invariant to multiplicative unit rescaling):
  - Define $\Delta\text{lpd} = \overline{\text{lpd}}_{\text{MIDAS}} - \overline{\text{lpd}}_{\text{baseline}}$ using posterior predictive density $\text{lpd}_i = \log \left(\frac{1}{S}\sum_{s=1}^S p(y_i \mid \theta^{(s)})\right)$.
  - `GAIN`: $\Delta\text{lpd} \ge +\delta_{\text{nats}}$
  - `NEAR-TIE`: $|\Delta\text{lpd}| \le 0.4\,\delta_{\text{nats}}$
  - `LOSS`: $\Delta\text{lpd} \le -\delta_{\text{nats}}$
  - `INTERMEDIATE`: all remaining finite values.
  - Any continuous/censored domain without a pre-signed $\delta_{\text{nats}}$ **fails readiness validation** and remains blocked.
- **Inferential Uncertainty (Separate from Descriptive Bands):** Paired fold/cluster SEs and 95% paired bootstrap intervals over original observational units are reported alongside descriptive bands; formal superiority or equivalence claims require the full paired CI to clear the pre-specified margin.

---

## 4. Split Integrity & Finite Convergence-Only Retry Schedule

- **Source-Level Splitting:** Original observational units (trials, games, subjects, lots, events, records) are assigned to train/test splits **before** any pairwise expansion, preprocessing, scaling, or threshold fitting. Derived pairwise rows may never cross source splits.
- **Administrative Censoring:** For chronological survival/duration evaluations, any record/ticket/stay still active at the training cutoff is administratively censored *at the training cutoff*, never borrowing a future termination timestamp.
- **Finite Convergence-Only Retry Schedule (Fixed Budget, Zero Score-Driven Retries):**
  - *Split seeds:* `[101, 202, 303]` (strictly separated from sampler seeds).
  - *Attempt 1:* `4 chains × 1,000 tune + 1,000 draws`, `target_accept=0.90`, `sampler_seed=20261207`, runtime cap `600s` per fit.
  - *Attempt 2 (only if Attempt 1 fails $\max\hat{R} \le 1.02$, bulk/tail ESS $\ge 200$, or `divergences == 0` on pre-named headline parameters):* `4 chains × 1,500 tune + 1,000 draws`, `target_accept=0.95`, `sampler_seed=20261208`, runtime cap `900s` per fit (total cap `1,500s`).
  - *Terminal rule:* If Attempt 2 fails convergence or hits the runtime cap, terminate immediately with `CONVERGENCE_FAILED` or `RUNTIME_CAPPED` and preserve every attempt log.

---

## 5. Public Engine Upgrades Integrated Post-Pilot (`src/midas_eval/`)

Wave 1 pilot diagnostics and the separate-context AI-assisted code-contract audit surfaced four concrete, backwards-compatible public engine upgrades integrated directly into `midas-eval` and verified synthetically:

1. **Fail-fast binary/tie guards (`judge_bt_midas.py`, `unified_manifold.py`):** Reject fractional values (`0.5`, `0.75`, `NaN`) loudly with `ValueError` prior to integer casting instead of silently truncating ties/rates to `0`.
2. **Zero-sum centered judge sharpness (`judge_bt_midas.py`, `kappa_identifiability="zero_sum"`):** Opt-in `ZeroSumNormal` parameterization on `log(kappa_judge)` (default `"anchor"` preserved for full backwards compatibility) addressing the `sigma_theta × kappa_judge` scale ridge observed on large multi-judge panels (`U2`).
3. **Observed follow-up fallback for right-censored caps (`design.py`):** Preserves rows with `is_right_censored=True` and positive `compute_cap` when `compute_value` is missing (emitting an explicit audit warning rather than silently excluding censored observations).
4. **Opt-in Ratcliff–Tuerlinckx uniform lapse mixture (`fast_wiener_op.py`, `wiener_fpt.py`):** Optional `lapse_prob` / `lapse_rt_max` mixture with exact analytical chain-rule gradients verified to `< 1e-7` against central finite differences (default `lapse_prob=0.0` preserves byte-identical pure Wiener behavior), directly addressing heavy-tail clinical RT sensitivity observed on `Q1`.

---

## 6. Readiness Ledger Across All 20 Domains (`v1.1`)

Full machine-readable 9-part contracts live in [`docs/daira20_registry.json`](daira20_registry.json) and are enforced by [`scripts/daira20/validate_registry.py`](../scripts/daira20/validate_registry.py).

| Readiness Status | Domains | Meaning |
|---|---|---|
| **`exploratory_pilot_accessed`** *(4)* | `Q1, U2, U4, U10` | Downloaded and fitted in Wave 1 (`run_wave1.py`) prior to Amendment v1.1. Preserved transparently as exploratory engineering pilot; cannot be relabeled untouched confirmatory. |
| **`contract_drafted_pending_signoff`** *(4)* | `Q2, Q3, Q6, U3` | Zero data downloaded/accessed. Source objects, binary/pairwise endpoints, splits, baselines, and existing public builders (`A` / `B`) are completely specified; awaiting Colin's final scientific sign-off before execution. |
| **`blocked`** *(12)* | `Q4, Q5, Q7, Q8, Q9, Q10, U1, U5, U6, U7, U8, U9` | Zero data downloaded/accessed. Explicitly blocked on concrete, documented prerequisites (e.g., `Q10` missing performance matrix; `U1` login-gated source & unverified reviewer IDs; `Q4` needs 3-context opponent BT extension; `Q5, Q7–Q9, U5–U9` require declared multivariable/continuous/competing-risk extensions or pre-signed continuous nats margins before confirmatory fitting). |

---

## 7. Review Process & Tool Provenance (Added December 7, 2026)

*Documentation provenance entry added after commit [`db895e3`](https://github.com/kupitzc/midas-eval/commit/db895e3a477d40962c682890ee876afbee187eb2). This is a new documentation record—not a retroactive pre-data freeze—and makes zero changes to scientific parameters, readiness statuses, or data-access classifications.*

**AI-assisted methodological review.** [Mira Bouncer](https://kupitzc.github.io/mira-bouncer/) packages reusable instructions for scientific audit, preregistration review, hypothesis development, evidence-calibrated writing, and reproducible handoffs. It is a review aid within an author-directed workflow. Suggestions remain proposals for review; accepted methodological changes are documented with their rationale, affected domains, and relevant data-access or outcome-access status (see Section 2 above and [`docs/DAIRA20_ACCESS_AND_DEVIATIONS.md`](DAIRA20_ACCESS_AND_DEVIATIONS.md)). The plugin's involvement does not constitute peer-review acceptance, certification, or evidence that DAIRA-20's hypotheses or models are valid. Scientific conclusions remain tied to the study's observations, estimands, analyses, and stated result rules.

- **Historical audit vs. subsequently packaged plugin (no retroactive attribution):** The December 7, 2026 review of original preregistration commit [`d3508d0`](https://github.com/kupitzc/midas-eval/commit/d3508d0914fbe0613fd0ea3a52f12b221dbf9d0f) that motivated Amendment v1.1 and the engine fixes in [`db895e3`](https://github.com/kupitzc/midas-eval/commit/db895e3a477d40962c682890ee876afbee187eb2) was performed in a **separate-context AI-assisted review workflow** (distinct role and context; it is neither independent human peer review nor statistically independent of underlying model errors, and unspecified runtime host/model invocation details remain unknown). **That earlier review was not an installed-plugin invocation of Mira Bouncer.**
- **Packaged future review aid & public availability (`0.1.1`):** Mira Bouncer `0.1.1` was packaged subsequently on December 7, 2026 as a reusable instruction-only review aid for future methodological audits (plugin source checkpoint `21189e65981caf118d8f3ca1fef97498b56ad838`). It is publicly available via its dedicated page ([`kupitzc.github.io/mira-bouncer/`](https://kupitzc.github.io/mira-bouncer/), companion [Support](https://kupitzc.github.io/mira-bouncer/support.html), [Privacy](https://kupitzc.github.io/mira-bouncer/privacy.html), and [Terms](https://kupitzc.github.io/mira-bouncer/terms.html)) and portable ZIP download ([`mira-bouncer-0.1.1.zip`](https://kupitzc.github.io/mira-bouncer/mira-bouncer-0.1.1.zip), `635,431` bytes, SHA-256 `b54a3026dcd5414532a449e0f03d82a7cbce2c44da31685096204fce425e00d7`).
- **Directory status (separate from public webpage/ZIP availability):** As of December 7, 2026, a clean `0.1.1` draft was uploaded to the OpenAI plugin portal, where a platform intake restriction for skills-only packages (*"We are not accepting more skills-only submissions at this time"*) prevented submission. **No public directory review submission or directory publication has occurred.**
- **Cross-LLM portability (verified plain-text skills) & companion web article:** Direct inspection of `mira-bouncer-0.1.1.zip` confirms all six skills (`scientific-voice`, `scientific-audit`, `preregistration-review`, `claims-and-writing`, `hypothesis-workshop`, `reproducible-handoff`; `~41.8 KB` combined) are plain-text Markdown (`SKILL.md` with YAML frontmatter) containing zero vendor-specific tool references, external servers, or MCP dependencies (only the optional UI block in `plugin.json` is OpenAI-specific). They can be pasted or loaded directly into any LLM system prompt or agent skills folder, with actual behavior depending on the chosen host model and authorized tools. Companion web presentation: [`https://kupitzc.github.io/daira20-amendment-1.1.html`](https://kupitzc.github.io/daira20-amendment-1.1.html).
- **Bounded development checks:** Recorded evaluation of Mira Bouncer `0.1.1` consists of six selected synthetic instruction rehearsals manually assessed as passing, nine unrun cases, and untested installed-host (and cross-host) invocation. These bounded checks do not establish general accuracy, host integration behavior, or measured improvement over the host model.

---

## 8. Pre-Data Contract Hardening Addendum (`v1.1.1`, `D01–D05`, Added December 7, 2026)

Following the R01 pre-fit review (zero confirmatory data opened), five concrete pre-data executable contract refinements (`D01–D05`) were implemented and verified strictly on synthetic fixtures prior to confirmatory fitting:

1. **D01 — Shared Executable Gate, Posterior Predictive Mixing & Retry Honors:**
   - Hardened `scripts/daira20/validate_registry.py` so `ready` and `contract_drafted_pending_signoff` enforce finite split fractions strictly inside `[0, 1]`, non-empty typed split/scoring/builder fields, immutable source pins (commit SHA or DOI version + exact file), existing runner & synthetic test paths, frozen paired cluster bootstrap (`seed=20261207`, `2,000` replicates resampling identical underlying units across repeated splits), and explicit `author_signoff` for promotion to `ready`.
   - Standardized held-out binary prediction to **marginal posterior predictive probability** ($\bar{p}_i = \frac{1}{S}\sum_s p_i^{(s)}$ before log-score, never log-score of mean parameters or average conditional log-scores), training-ID label mapping, and per-draw prior marginalization for unseen entities (`scripts/daira20/common.py`).
   - Added backwards-compatible `target_accept: float = 0.90` to `fit_judge_bt_midas()` so Attempt 2 (`target_accept=0.95`) executes faithfully; if Attempt 1 exceeds the `600s` runtime cap, terminate immediately with `RUNTIME_CAPPED` (zero score-driven retries). Fixed Section 3 prose interval to include `-0.05` in `INTERMEDIATE`.
2. **D02 — `Q2` VerbAgg (`scripts/daira20/run_q2_verbagg.py`):** Pinned `vincentarelbundock/Rdatasets` commit `cc03c29690889dbe83089f5206e2422db8c3f71f`; locked deterministic outcome-blind cell mask (`1,517` / `3,792` observed cells for `20%` / `50%` over complete `7,584` cells via seeded sorted keys with forced `>= 1` train cell per person & item) and locked train-only Rasch L2-logistic comparator (person + item features, penalty grid `[0.01, 0.1, 1.0, 10.0]`, inner 5-fold CV). Explicitly notes `mode`/`btype`/`situ` nesting inside item identity.
3. **D03 — `Q3` Lichess (`scripts/daira20/run_q3_lichess.py`):** Pinned `rfordatascience/tidytuesday` commit `d54ea404bbf7bfc786c2aada117650a7b86d327b`; aligned upstream column name `time_increment` (per TidyTuesday `2024-10-01` dictionary), enforced `rated == True`, unique `game_id`, fail-fast time-control bucket parser, and strict information-time training cutoff (`end_time <= cutoff`). Separated equal-information frozen-history L2 Bradley–Terry baseline from the richer-information pre-game Lichess rating operational reference; disabled unused style/self terms (`require_style_cols=False`, `include_style_covariates=False`, `include_self_preference=False`), with temporal-block paired bootstrap.
4. **D04 — `Q6` Cipriani NMA (`scripts/daira20/run_q6_cipriani.py`):** Pinned Mendeley DOI `10.17632/83rthbp8ys.2` exact file `Cipriani et al_GRISELDA_Lancet 2018_Open data.xlsx` (`189,027` B, ID `8bd604c3-6b8f-4d32-a904-5e191a80b859`). Locked primary metric to exact **marginal patient binary NLL** $L = -\frac{1}{\sum_a n_a}\sum_a [r_a \log \bar{p}_a + (n_a - r_a)\log(1 - \bar{p}_a)]$ (joint Binomial count density strictly secondary as absolute $\Delta\text{lpd}$); added per-fold `Drug × StudyID` bipartite connectedness auditing via `design.audit_entity_item_graph()`; renamed additive `Drug + StudyID` comparator honestly as an **arm-based additive ridge logistic NMA**; enforced exact integer `(r, n)` validation and deterministic within-trial arm-completion folds.
5. **D05 — `U3` Eurovision (`scripts/daira20/run_u3_eurovision.py`):** Pinned `rfordatascience/tidytuesday` commit `da166df8840a64349af9ddec717bdc0214a502bc`; aligned upstream dictionary columns (`section`, `artist_country`, `semi_final`, `from_country`, `to_country`, `jury_or_televoting`, `points`, `duplicate`) and metadata-verified shared split-voting era (`2016–2019`, not `2022`). Per author decision following the R01 identifiability proof, **narrowed `U3` primary** to held-out whole-ballot pairwise preference with entry skills + Jury/Televote channel sharpness (`kappa_identifiability="zero_sum"`, `include_position_bias=False`, `include_style_covariates=False`, `include_self_preference=False`), preserving strict `(A, B)` swap invariance and omitting the non-identified running-order/geography regressors (retained as explicitly exploratory only). Whole-ballot 5-fold assignment precedes pairwise expansion and uses ballot-clustered paired bootstrap plus ballot-equal-weighted sensitivity.
