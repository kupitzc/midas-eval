# Notes on HiBayES, from building hibayes-midas

## The short version

We read through HiBayES (at `2acb136`, December 2026) while building `hibayes-midas`, a set of plugins that bring midas-eval's censoring, design-connectedness and crossed-IRT methods into HiBayES. The plugins work as they are and need no changes to HiBayES.

Along the way we hit a handful of places where HiBayES made an ordinary analysis harder than it needed to be. They're listed below with what we'd suggest and why.

To be clear about intent: it's your repo, and you know its direction and constraints far better than we do. None of this is a request. If any item would actually get used, we're happy to do the work ourselves, as small, separate PRs with the tests your CONTRIBUTING asks for. If none of it fits, that's a perfectly good answer, and we'd rather know than spend your review time on PRs you didn't want.

What we'd start with, if anything: the cross-check from issue #132 (same Inspect logs through HiBayES and midas-eval, side by side), then whichever single item below you'd find most useful.

| # | What we ran into | Suggestion | Size |
|---|---|---|---|
| 1 | The loader records which kind of limit stopped a run, but not its value, and nothing downstream uses it | A processor (or documented recipe) that turns limit stops into censoring when the estimand calls for it | small |
| 2 | Models with two likelihoods (e.g. accuracy plus compute) keep their second observation during prior predictive checks | Let a model declare all of its observed sites | small to medium |
| 3 | A pre-fit check that fails is logged, and the fit runs anyway | An opt-in `on_fail: stop` per checker | small |
| 4 | A pip-installed plugin package still needs a shim file to load | Entry-point plugin discovery, alongside `path:` | small |
| 5 | Only NumPyro NUTS/HMC are available for fitting | An engine registry, with today's sampler as the unchanged default | medium |
| 6 | PyMC models can't share an environment with HiBayES | ArviZ 1.x migration (only if you want it; it's the largest item) | large |

---

## Technical detail

### 1. Using the limit fields the loader already records

**What happens now.** The default loader's `SampleSummary` columns already include `limit` (the kind of limit a run hit, e.g. `"token"`) and `error`. What's missing is the limit's value, and any step that uses these columns. So whether a limit stop counts as a failure or as censored is left to each analysis.

Treating it as a failure is right for "success within this budget". It isn't right for "compute or time to success", where a run cut off at the limit only tells you its success time was longer than the limit. Getting that wrong shifts the time-to-success curve.

**Suggestion.** Add the limit's value (from `sample.limit.limit`, falling back to the eval config's `token_limit` / `time_limit` / `working_limit`), plus a small processor, or just a documented recipe, that turns limit stops into a censoring indicator when the estimand calls for it. `hibayes-midas` has working versions (`limit_extractor`, `prepare_time_to_event`). A limit's value is used only for measurements in the same units: a token limit never becomes a time.

**Tests.** A pipeline test on real `.eval` files: a limit-stopped run is censored at the limit under the time-to-success setting, and stays a failure under the fixed-budget setting.

### 2. Declared observables

**What happens now.** `prior_features` sets `obs` to `None` and leaves any other observed feature alone. A model with a second likelihood site (accuracy plus censored compute, or success plus give-up) therefore still conditions on the second site during prior predictive checks, and only `obs` is saved in `observed_data`. Our models work around it by treating `obs is None` as prior mode.

**Suggestion.** `@model(story=..., observed=["obs", "compute_obs"])`, defaulting to `["obs"]` so nothing changes for existing models. `prior_features` nulls every declared site, `observed_data` and `log_likelihood` keep one entry per site, and `loo` / `waic` take a `var_name`.

**Tests.** A two-site model whose prior predictive draws do not depend on the second site's data; existing model tests unchanged.

### 3. Blocking checkers

**What happens now.** A checker that returns `fail` before fitting is recorded, and the fit proceeds. There's no way to stop on, say, a disconnected design or a failed prior predictive check. `hibayes-midas` puts its hard stop in a processor instead.

**Suggestion.** A per-checker `on_fail: warn | stop`, default `warn`.

**Tests.** A "fails when it should" test that `stop` halts before fitting, and that `warn` behaves exactly as today.

### 4. Entry-point plugins

**What happens now.** Custom components load by file path (`path:` in each config section). A plugin installed with pip needs a small shim file, and relative imports inside a path-loaded package break.

**Suggestion.** Also discover components from installed packages through `[project.entry-points."hibayes.plugins"]`. `path:` keeps working.

**Tests.** A test package registered by entry point is found without a `path:` line.

### 5. Engine registry

**What happens now.** `fit()` builds NumPyro `NUTS` or `HMC` directly, and three checkers (`prior_predictive_check`, `posterior_predictive_plot`, `prior_scale_check`) call `numpyro.infer.Predictive` directly.

**Suggestion.** An `@engine` registry type:

```python
class Engine(Protocol):
    def fit(self, state: ModelAnalysisState) -> az.InferenceData: ...
    def predictive(self, state, kind: Literal["prior", "posterior"], num_samples: int) -> az.InferenceData: ...
```

`fit.engine` defaults to `numpyro_nuts`, which is today's code moved behind the interface. The three `Predictive` calls go through `engine.predictive`. Because every NumPyro model already defines a JAX log density, other samplers could be added as optional extras without touching models: BlackJAX (ChEES-HMC, Pathfinder) is a natural first candidate. We'd want to prototype nutpie through its `from_pyfunc` interface before suggesting it; gradients, constrained-parameter reconstruction and diagnostics all need checking first.

The NumPyro-specific memory preflight (`model/memory.py`) would report "not estimated" for engines it doesn't know.

**Tests.** The same model recovered under `numpyro_nuts` and any new engine; the default path bit-for-bit unchanged.

### 6. ArviZ 1.x (only if wanted)

**What happens now.** HiBayES pins `arviz<1.0`. PyMC 6 needs `arviz>=1.1`, so the two can't share an environment. (Our cross-check runs each side in its own environment for this reason.)

**What it would take.** InferenceData to DataTree; converters, summaries, `loo` / `waic` and plots moved to the split ArviZ packages; netcdf save and load; the idata fingerprinting used for incremental saves rewritten. That touches most outputs and many tests, so it's a decision for you on your own timeline, not something we'd want to push. A Stan backend would not depend on this migration.

---

## How we'd work

One PR at a time, each opened as an issue first so you can say no before any code arrives. Conventional-commit titles, defaults that preserve current behaviour, and the recovery, pipeline and checker tests CONTRIBUTING asks for.
