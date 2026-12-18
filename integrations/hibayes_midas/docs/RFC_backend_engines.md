# RFC draft: pluggable sampling engines and declared observables for HiBayES

**Status:** draft for discussion with the HiBayES maintainers. Not submitted.
**Scope:** proposals only. Each item is sized as one small PR, behaviour-preserving by default.

## Motivation

While building `hibayes-midas` (censoring, design connectedness, crossed IRT, time-to-success models as HiBayES plugins), a few places in HiBayES made otherwise ordinary models awkward:

1. `fit()` supports NumPyro `NUTS` and `HMC` only.
2. Prior and posterior predictive checks call `numpyro.infer.Predictive` directly.
3. `prior_features` treats `obs` as the only observable, so a model with two likelihoods (accuracy plus censored compute, or success plus give-up) keeps conditioning on the second during prior predictive checks.
4. A pre-fit checker that returns `fail` is logged, and the fit proceeds anyway.
5. Plugins load by file path only, so an installed package needs a shim file.
6. The default loader doesn't record Inspect's `sample.limit` or `sample.error`, so runs stopped by a token or time limit are scored like ordinary failures.

## Proposals

### 1. Engine registry (no change to models)

Every NumPyro model already defines a JAX log density. Add an `@engine` registry type:

```python
class Engine(Protocol):
    def fit(self, state: ModelAnalysisState) -> az.InferenceData: ...
    def predictive(self, state, kind: Literal["prior", "posterior"], num_samples: int) -> az.InferenceData: ...
```

`fit.engine` defaults to `numpyro_nuts`, which is today's code path unchanged. Candidate engines, each an optional extra:
* `nutpie` (Rust NUTS, through a JAX log density);
* BlackJAX (ChEES-HMC, MCLMC, Pathfinder) for many-chain or quick-look fitting.

The three `Predictive` call sites move behind `engine.predictive`.

### 2. Run tiers

`fit.tier: dry | quick | long | final` maps to draws, warmup and chains, so a config can be iterated quickly and then run at full length without editing numbers. Convergence reports list only the parameters that fail.

### 3. Declared observables

`@model(story=..., observed=["obs", "compute_obs"])`. `prior_features` sets every declared observable to `None`, `log_likelihood` is stored per site, and `loo`/`waic` take a `var_name`. Default `observed=["obs"]`, unchanged.

### 4. Blocking checkers

A per-checker `on_fail: warn | stop` option. Default `warn`, unchanged. Lets a pre-fit design or prior check stop an analysis.

### 5. Entry-point plugins

Discover components from installed packages through `[project.entry-points."hibayes.plugins"]`, alongside `path:`.

### 6. Limits and errors in the default loader

Record `hit_limit`, `limit_type`, `limit_value`, token totals and `has_error` by default (ported from `hibayes-midas` `limit_extractor` / `error_extractor`). Runs stopped by limits can then be censored rather than miscounted.

### Later, separately: other model languages

Letting a model be written in PyMC or Stan needs ArviZ 1.x, because PyMC 6 requires it. That migration touches saving, loading, fingerprinting and every checker, so it would be its own proposal, only if the maintainers want it.

## Testing

Each PR follows CONTRIBUTING: behaviour-preserving defaults, recovery tests for any new engine (the same model recovered under `numpyro_nuts` and the new engine), and a "fails when it should" test for blocking checkers.
