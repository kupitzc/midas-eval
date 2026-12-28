# hibayes-midas

midas-eval methods as drop-in [HiBayES](https://github.com/UKGovernmentBEIS/hibayes) plugins, written in NumPyro so HiBayES users need nothing beyond HiBayES itself. No PyMC, no midas-eval import.

Status: first pass (v0.1.0), built against HiBayES 1.0.4 / NumPyro 0.22 / Inspect AI 0.3.298.

## What it adds

| Stage | Component | What it does |
|---|---|---|
| load | `limit_extractor` | Records whether a run hit a resource limit (`sample.limit`), which one, the limit value, tokens and working time. Optional near-limit inference for old logs, off by default. |
| load | `error_extractor` | Flags runs that ended on an infrastructure error (`sample.error`), with retries. Error text is opt-in (`include_message: true`). |
| load | `scaffold_extractor` | Names the solver chain (agent scaffold) from `eval_log.plan`. |
| process | `classify_run_outcome` | `success` / `limit` / `early_failure` / `error` per run. A missing score stops the run by default (`on_missing_score`) rather than counting as a failure. |
| process | `drop_run_outcomes` | Drops runs by outcome (default: `error`). |
| process | `prepare_time_to_event` | Builds time-to-success columns: successes are events, limit stops are right-censored, early wrong stops are censored, dropped, or kept as competing give-up events. A limit's value is used only for a measurement in the same units (a token limit never becomes a time). |
| process | `extract_time_to_event_features` | `obs`, `censored`, `give_up`, plus a log-time centre and scale for priors. |
| process | `extract_censored_compute_features` | Per-attempt compute as a censored second likelihood, alongside accuracy in `obs`. |
| process | `audit_design_connectedness` | Pre-fit gate: are `model x task` (or any pair) one connected graph? `warn`, `raise` or `keep_largest`. |
| check (before fit) | `design_connectedness` | The same check on the exact index features each model will see. |
| model | `crossed_irt_binomial` | Crossed ability x difficulty (Rasch-type) model, optional task-family nesting and an additive condition (scaffold) shift. The midas-eval sparse-eval model. |
| model | `time_to_success_lognormal` | Hierarchical log-normal AFT for compute-to-success with right-censoring. Optional competing give-up hazard (model and task by default), optional `never_solves` share, and `p_success_by_budget` [model x budget] as average success across tasks (`p_success_by_budget_at_average_task` for one average task). |
| model | `censored_lognormal_compute` | Compute per attempt, with limit stops censored. |
| model | `joint_accuracy_censored_compute` | Accuracy IRT plus censored compute, with per-model traits coupled by an LKJ correlation. |
| communicate | `run_outcome_table` | Outcome shares per model, and how much "failure" is limit stops. |
| communicate | `success_within_budget_table` | Posterior P(success within budget) with intervals. |
| communicate | `judge_agreement_table` | Raw agreement, Cohen's kappa, and PABAK with an exact beta-binomial interval, plus prevalence and bias indices. |

## Install and use

```bash
pip install -e path/to/hibayes_midas        # or: uv pip install -e .
python -m hibayes_midas                     # prints the plugin file to use as `path:`
```

In any config section, `path:` points at the plugin file. Importing it once registers everything:

```yaml
data_loader:
  paths: {files_to_process: [logs/]}
  extractors:
    path: path/to/hibayes_midas_plugin.py
    enabled: [base_extractor, limit_extractor, error_extractor, scaffold_extractor]
data_process:
  processors:
    - classify_run_outcome
    - drop_run_outcomes: {outcomes: [error]}
    - prepare_time_to_event: {time_column: total_tokens, early_failure: competing}
    - audit_design_connectedness: {pairs: [[model, task]], on_disconnected: raise}
    - extract_features: {categorical_features: [model, task]}
    - extract_time_to_event_features
model:
  models:
    - name: time_to_success_lognormal
      config: {competing: true, budgets: [20000, 50000, 100000]}
check:
  checkers: [design_connectedness, r_hat, divergences, ess_bulk]
communicate:
  communicators: [run_outcome_table, success_within_budget_table]
```

A complete runnable example on synthetic Inspect logs is in `examples/`.

## Estimand choices this makes explicit

* **Success within a fixed budget**: a limit stop is a failure. Use HiBayES's binomial models or `crossed_irt_binomial`.
* **Compute or time to success**: a limit stop is right-censored at the compute it used. Use `time_to_success_lognormal`.
* **Early wrong stop**: censoring it assumes the run could still have succeeded. `early_failure: competing` instead models giving up as a competing outcome, and reports the cumulative incidence of success by budget.

## Notes for the HiBayES maintainers

[`docs/SUGGESTIONS.md`](docs/SUGGESTIONS.md) lists the places in HiBayES that made these plugins harder to write, with what we'd suggest and why. All of it is optional.

## Running the tests

```bash
pytest                 # fast: extractors, processors, design, agreement, model tracing
pytest --runslow       # also fits models and checks parameter recovery
```

License: MIT, to match HiBayES so any piece can move upstream unchanged.
