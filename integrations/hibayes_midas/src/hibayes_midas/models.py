"""NumPyro models ported from midas-eval: crossed IRT, censored compute, time to success.

All models follow HiBayES conventions: registered with ``@model(story=...)``,
the main observed site is ``obs``, factor features come from
``extract_features`` (``{factor}_index`` / ``num_{factor}``), and every
per-level effect is stored as a ``{factor}_effects`` deterministic so it picks
up the coords and dims ``extract_features`` already made.

HiBayES treats ``obs`` as the only observable (``prior_features`` sets it to
``None``). Models here with a second likelihood treat ``obs is None`` as
"prior mode" and drop their other observations too, so prior predictive
checks stay prior-only. For the same reason HiBayES saves only ``obs`` in
``observed_data``; the second site's values stay in the features.

Per-model summaries. ``p_success_by_budget`` is average success across the
tasks in the data: the per-task probability, averaged with equal weight over
every task level. ``p_success_by_budget_at_average_task`` and ``median_*``
describe one average task instead: every non-model effect (task, and any
extra give-up factor) enters at its mean fitted value. The two differ when
tasks vary a lot, because averaging probabilities is not the same as taking
the probability at the average effect. Task effects are zero-mean in their
population, not in the sample, so "the average task" also differs from "a
task with effect 0".
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from hibayes.model import Model, model
from hibayes.model.models import check_features
from hibayes.process import Features
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm
from numpyro.distributions import constraints
from numpyro.distributions.util import promote_shapes

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)


# --------------------------------------------------------------------------- helpers


def _random_effect(features: Features, factor: str, scale: float, site: str | None = None):
    """Non-centred zero-mean random effect per level of ``factor``."""
    site = site or factor
    n = int(features[f"num_{factor}"])
    sigma = numpyro.sample(f"sigma_{site}", dist.HalfNormal(scale))
    z = numpyro.sample(f"z_{site}", dist.Normal(0, 1).expand([n]))
    return sigma * z


def _reference_effect(features: Features, factor: str, scale: float, site: str | None = None):
    """Fixed effect per level, first level (the ``extract_features`` reference) pinned at 0."""
    site = site or factor
    n = int(features[f"num_{factor}"])
    if n <= 1:
        return jnp.zeros(max(n, 1))
    free = numpyro.sample(f"{site}_contrast", dist.Normal(0, scale).expand([n - 1]))
    return jnp.concatenate([jnp.zeros(1), free])


def _index(features: Features, factor: str):
    return features[f"{factor}_index"]


def _log_time_frame(features: Features, prefix: str = "log_time"):
    center = features.get(f"{prefix}_center", 0.0)
    scale = features.get(f"{prefix}_scale", 1.0)
    return center, scale


class RightCensoredLogNormal(dist.Distribution):
    """LogNormal observation that is right-censored where ``censored`` is true.

    A censored row contributes log P(T > t) = log Phi(-(log t - loc) / scale),
    computed with ``log_ndtr`` so it stays accurate (with a non-zero
    gradient) far into the tail. NumPyro's generic RightCensoredDistribution
    clips the survival probability there. Samples are the latent,
    uncensored times.
    """

    arg_constraints: ClassVar[dict] = {"loc": constraints.real, "scale": constraints.positive}
    support = constraints.positive
    reparametrized_params: ClassVar[list] = ["loc", "scale"]

    def __init__(self, loc, scale, censored, *, validate_args=None):
        self.loc, self.scale, self.censored = promote_shapes(
            loc, scale, jnp.asarray(censored, dtype=bool)
        )
        batch_shape = jnp.broadcast_shapes(jnp.shape(loc), jnp.shape(scale), jnp.shape(censored))
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        return dist.LogNormal(self.loc, self.scale).expand(self.batch_shape).sample(key, sample_shape)

    def log_prob(self, value):
        z = (jnp.log(value) - self.loc) / self.scale
        observed = dist.LogNormal(self.loc, self.scale).log_prob(value)
        return jnp.where(self.censored, log_ndtr(-z), observed)


def _censored_lognormal_site(name, loc, scale, value, censored, mask=None):
    """Right-censored LogNormal observation; plain prior/posterior draw when ``value`` is None."""
    base = dist.LogNormal(loc, scale)
    if value is None:
        d = base
    else:
        d = RightCensoredLogNormal(loc, scale, censored)
    if mask is not None:
        d = d.mask(mask)
    return numpyro.sample(name, d, obs=value)


NEVER_SOLVES_DRAW = 1e30
"""Predictive draw of a success time for a run that would never succeed."""


class NeverSolvesRightCensoredLogNormal(dist.Distribution):
    """Right-censored LogNormal success time with a share of runs that never succeed.

    With probability ``p_never`` a run would not succeed at any budget; otherwise
    its success time is LogNormal(loc, scale). A success at t contributes
    log(1 - p_never) + log pdf(t). A censored row (limit stop, or a give-up when
    give-ups are a competing outcome) contributes
    log(p_never + (1 - p_never) * P(T > t)). Samples are latent success times,
    with ``NEVER_SOLVES_DRAW`` for runs that never succeed.
    """

    arg_constraints: ClassVar[dict] = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "p_never": constraints.unit_interval,
    }
    support = constraints.positive

    def __init__(self, loc, scale, p_never, censored, *, validate_args=None):
        self.loc, self.scale, self.p_never, self.censored = promote_shapes(
            loc, scale, p_never, jnp.asarray(censored, dtype=bool)
        )
        batch_shape = jnp.broadcast_shapes(
            jnp.shape(loc), jnp.shape(scale), jnp.shape(p_never), jnp.shape(censored)
        )
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        k1, k2 = jax.random.split(key)
        t = dist.LogNormal(self.loc, self.scale).expand(self.batch_shape).sample(k1, sample_shape)
        never = dist.Bernoulli(probs=self.p_never).expand(self.batch_shape).sample(k2, sample_shape)
        return jnp.where(never.astype(bool), NEVER_SOLVES_DRAW, t)

    def log_prob(self, value):
        z = (jnp.log(value) - self.loc) / self.scale
        log_p = jnp.log(self.p_never)
        log_q = jnp.log1p(-self.p_never)
        event = log_q + dist.LogNormal(self.loc, self.scale).log_prob(value)
        survive = jnp.logaddexp(log_p, log_q + log_ndtr(-z))
        return jnp.where(self.censored, survive, event)


_GIVE_UP_BREAKS = jnp.asarray([-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0])
_SUCCESS_BREAKS = jnp.asarray([-6.0, -4.0, -2.5, -1.25, 0.0, 1.25, 2.5, 4.0, 6.0])


def cumulative_incidence(log_budget, loc_s, sd_s, loc_g=None, sd_g=None):
    """P(success by budget B). Without a give-up hazard: Phi((log B - loc_s)/sd_s).

    With one (cause-specific, independent latent log-normal times) it is the
    integral, in the standardised success scale z = (u - loc_s)/sd_s, of
    phi(z) * S_g(loc_s + sd_s z) for z up to z_B = (log B - loc_s)/sd_s.

    The range is [-10, min(z_B, 10)] (phi is negligible outside it). It is
    split at fixed points of the success scale (z = 0, +-1.25, +-2.5, +-4,
    +-6) and at the points where the give-up time is loc_g + k sd_g
    (k = 0, +-1, +-2, +-4, +-8), since S_g can drop sharply when sd_g is
    small. Each piece gets 24-point Gauss-Legendre. The result is clipped to
    [0, Phi(z_B)], its theoretical range. Works on numpy or jax arrays that
    broadcast together.
    """
    z_b = (log_budget - loc_s) / sd_s
    if loc_g is None:
        return norm.cdf(z_b)
    loc_s, sd_s, loc_g, sd_g, z_b = jnp.broadcast_arrays(
        jnp.asarray(loc_s), jnp.asarray(sd_s), jnp.asarray(loc_g), jnp.asarray(sd_g), jnp.asarray(z_b)
    )
    lo = jnp.full_like(z_b, -10.0)
    hi = jnp.clip(z_b, -10.0, 10.0)
    g_breaks = (loc_g[..., None] + sd_g[..., None] * _GIVE_UP_BREAKS - loc_s[..., None]) / sd_s[..., None]
    breaks = jnp.concatenate([g_breaks, jnp.broadcast_to(_SUCCESS_BREAKS, g_breaks.shape)], axis=-1)
    edges = jnp.sort(
        jnp.concatenate([lo[..., None], jnp.clip(breaks, lo[..., None], hi[..., None]), hi[..., None]], axis=-1),
        axis=-1,
    )
    a, b = edges[..., :-1], edges[..., 1:]
    half, mid = (b - a) / 2.0, (b + a) / 2.0
    z = mid[..., None] + half[..., None] * jnp.asarray(_GL_NODES)
    u = loc_s[..., None, None] + sd_s[..., None, None] * z
    integrand = norm.pdf(z) * norm.sf((u - loc_g[..., None, None]) / sd_g[..., None, None])
    total = jnp.sum(half * jnp.sum(jnp.asarray(_GL_WEIGHTS) * integrand, axis=-1), axis=-1)
    return jnp.clip(total, 0.0, norm.cdf(z_b))


def _budget_coords_and_dims(
    ability_factor: str,
    budgets: Sequence[float] | None,
    give_up_factors: Sequence[str] | None = None,
    never_solves_factors: Sequence[str] | None = None,
):
    def coords_and_dims(coords, dims):
        if budgets:
            coords["budget"] = [float(b) for b in budgets]
            dims["p_success_by_budget"] = [ability_factor, "budget"]
            dims["p_success_by_budget_at_average_task"] = [ability_factor, "budget"]
        if ability_factor in coords:
            dims["median_success_time"] = [ability_factor]
            if never_solves_factors:
                dims["p_never_solves"] = [ability_factor]
        for f in give_up_factors or []:
            if f in coords:
                dims[f"give_up_{f}_effects"] = [f]
        for f in never_solves_factors or []:
            if f in coords:
                dims[f"never_solves_{f}_effects"] = [f]
        return coords, dims

    return coords_and_dims


# --------------------------------------------------------------------------- crossed IRT


@model(
    story="""
    1. Every model (the ability factor) has a latent ability on the log-odds
       scale, drawn from a normal population centred on zero. Models are
       exchangeable a priori; how much they differ is learned.
    2. Every task (the item factor) has a latent difficulty drawn from its own
       normal population; tasks are exchangeable within the benchmark (or
       within their task family, if one is given, whose difficulties are drawn
       first).
    3. If a condition factor is given (e.g. the agent scaffold), each
       condition shifts the log-odds of success by the same amount for every
       model and task, relative to the reference condition. This additive
       shift is an assumption, not something the data check by default.
    4. A run succeeds with probability sigmoid(overall + ability - difficulty
       + condition shift), independently of every other run given these
       effects. Repeated runs (epochs) of one model on one task are
       exchangeable.
    """
)
def crossed_irt_binomial(
    ability_factor: str = "model",
    item_factor: str = "task",
    item_group_factor: str | None = None,
    condition_factor: str | None = None,
    prior_overall_scale: float = 1.5,
    prior_ability_scale: float = 1.0,
    prior_item_scale: float = 1.5,
    prior_item_group_scale: float = 1.0,
    prior_condition_scale: float = 1.0,
) -> Model:
    """Crossed ability x difficulty model (Rasch-type IRT) for sparse model-by-task tables.

    The core midas-eval accuracy model. Unlike a group binomial it pools
    information across *both* models and tasks, so a model's estimate borrows
    from every other model that ran the same tasks; that is what makes sparse
    coverage usable, and why the design must be connected
    (``design_connectedness``).

    Features: ``obs`` (0/1 per run, or success counts with ``n_total``),
    ``{ability_factor}_index``, ``{item_factor}_index``, optional
    ``{item_group_factor}_index`` and ``{condition_factor}_index``.
    Stored: ``{ability_factor}_effects`` (ability), ``{item_factor}_effects``
    (difficulty, higher is harder), ``{condition_factor}_effects``.
    """

    def model_fn(features: Features) -> None:
        req = ["obs", f"{ability_factor}_index", f"{item_factor}_index"]
        req += [f"{f}_index" for f in (item_group_factor, condition_factor) if f]
        check_features(features, req)

        overall = numpyro.sample("overall", dist.Normal(0, prior_overall_scale))
        ability = _random_effect(features, ability_factor, prior_ability_scale)
        numpyro.deterministic(f"{ability_factor}_effects", ability)

        difficulty = _random_effect(features, item_factor, prior_item_scale)
        if item_group_factor:
            group = _random_effect(features, item_group_factor, prior_item_group_scale)
            numpyro.deterministic(f"{item_group_factor}_effects", group)
            # task difficulty = family difficulty + task deviation (needs nested task ids)
            fam_of_item = _item_parent(features, item_factor, item_group_factor)
            difficulty = difficulty + group[fam_of_item]
        numpyro.deterministic(f"{item_factor}_effects", difficulty)

        eta = overall + ability[_index(features, ability_factor)] - difficulty[
            _index(features, item_factor)
        ]
        if condition_factor:
            cond = _reference_effect(features, condition_factor, prior_condition_scale)
            numpyro.deterministic(f"{condition_factor}_effects", cond)
            eta = eta + cond[_index(features, condition_factor)]

        n_total = features.get("n_total", 1)
        numpyro.sample("obs", dist.Binomial(total_count=n_total, logits=eta), obs=features["obs"])

    return model_fn


def _item_parent(features: Features, item_factor: str, group_factor: str):
    """Map each item level to its group level; items must nest in exactly one group."""
    key = f"_{item_factor}_parent_{group_factor}"
    if key in features:
        return features[key]
    items = np.asarray(features[f"{item_factor}_index"])
    groups = np.asarray(features[f"{group_factor}_index"])
    n_items = int(features[f"num_{item_factor}"])
    parent = np.full(n_items, -1, dtype=np.int32)
    for i, g in zip(items, groups):
        if parent[i] == -1:
            parent[i] = g
        elif parent[i] != g:
            raise ValueError(
                f"{item_factor} level {i} appears in more than one {group_factor}; "
                f"{item_factor} must nest within {group_factor}."
            )
    if (parent < 0).any():
        raise ValueError(f"Some {item_factor} levels have no observations.")
    return jnp.asarray(parent)


# --------------------------------------------------------------------------- censored compute / survival


def _aft_model(
    *,
    ability_factor: str,
    item_factor: str | None,
    budgets: Sequence[float] | None,
    competing: bool,
    give_up_factors: Sequence[str],
    prior_ability_scale: float,
    prior_item_scale: float,
    prior_sigma_scale: float,
    deterministic_prefix: str,
    never_solves: bool = False,
    prior_never_solves_scale: float = 1.0,
):
    def model_fn(features: Features) -> None:
        req = ["obs", "censored", f"{ability_factor}_index"]
        if item_factor:
            req.append(f"{item_factor}_index")
        check_features(features, req)
        prior_mode = features["obs"] is None
        center, scale = _log_time_frame(features)
        if budgets and not never_solves and not prior_mode:
            _warn_budgets_past_limit(features, budgets)

        # success (or compute) time, standardised log scale
        alpha = numpyro.sample("alpha", dist.Normal(0, 1))
        a_eff = _random_effect(features, ability_factor, prior_ability_scale)
        numpyro.deterministic(f"{ability_factor}_effects", a_eff)
        mu = alpha + a_eff[_index(features, ability_factor)]
        t_eff = None
        if item_factor:
            t_eff = _random_effect(features, item_factor, prior_item_scale)
            numpyro.deterministic(f"{item_factor}_effects", t_eff)
            mu = mu + t_eff[_index(features, item_factor)]
        sigma = numpyro.sample("sigma", dist.HalfNormal(prior_sigma_scale))

        # Share of runs that would never succeed, on the log-odds scale:
        # overall + model effect (+ task effect).
        n_items = int(features[f"num_{item_factor}"]) if item_factor else 1
        n_ability = int(features[f"num_{ability_factor}"])
        if never_solves:
            alpha_n = numpyro.sample("alpha_never_solves", dist.Normal(-1.0, 1.5))
            n_a = _random_effect(features, ability_factor, prior_never_solves_scale, site=f"never_solves_{ability_factor}")
            numpyro.deterministic(f"never_solves_{ability_factor}_effects", n_a)
            logit_rows = alpha_n + n_a[_index(features, ability_factor)]
            logit_grid = alpha_n + n_a[:, None] * jnp.ones((1, n_items))
            if item_factor:
                n_t = _random_effect(features, item_factor, prior_never_solves_scale, site=f"never_solves_{item_factor}")
                numpyro.deterministic(f"never_solves_{item_factor}_effects", n_t)
                logit_rows = logit_rows + n_t[_index(features, item_factor)]
                logit_grid = logit_grid + n_t[None, :]
            p_never_grid = jax.nn.sigmoid(logit_grid)  # [ability, item]
            numpyro.deterministic(
                "p_never_solves",
                jax.nn.sigmoid(alpha_n + n_a + (jnp.mean(n_t) if item_factor else 0.0)),
            )
            value = None if prior_mode else features["obs"]
            loc_rows, scale_rows = center + scale * mu, scale * sigma
            if value is None:
                d = NeverSolvesRightCensoredLogNormal(
                    loc_rows, scale_rows, jax.nn.sigmoid(logit_rows), jnp.zeros_like(loc_rows, dtype=bool)
                )
            else:
                d = NeverSolvesRightCensoredLogNormal(
                    loc_rows, scale_rows, jax.nn.sigmoid(logit_rows), features["censored"]
                )
            numpyro.sample("obs", d, obs=value)
        else:
            p_never_grid = jnp.zeros((n_ability, n_items))
            _censored_lognormal_site(
                "obs",
                center + scale * mu,
                scale * sigma,
                None if prior_mode else features["obs"],
                features["censored"],
            )

        # Success-time location for every (model, task) level, and at the
        # average task of the tasks in the data (the mean fitted task effect).
        t_grid = t_eff[None, :] if item_factor else jnp.zeros((1, 1))
        t_mean = jnp.mean(t_eff) if item_factor else 0.0
        loc_s_grid = center + scale * (alpha + a_eff[:, None] + t_grid)
        loc_s = center + scale * (alpha + a_eff + t_mean)
        sd_s = scale * sigma
        numpyro.deterministic(f"median_{deterministic_prefix}", jnp.exp(loc_s))

        loc_g_grid = loc_g = None
        sd_g = None
        if competing:
            if "give_up" not in features:
                raise ValueError("competing=True needs the 'give_up' feature (prepare_time_to_event with early_failure: competing)")
            alpha_g = numpyro.sample("alpha_give_up", dist.Normal(0, 1))
            mu_g = alpha_g
            g_level = jnp.zeros(n_ability)  # at the average of every non-model factor
            g_grid = jnp.zeros((n_ability, n_items))  # per (model, task)
            for f in give_up_factors:
                eff = _random_effect(features, f, prior_ability_scale, site=f"give_up_{f}")
                numpyro.deterministic(f"give_up_{f}_effects", eff)
                mu_g = mu_g + eff[_index(features, f)]
                if f == ability_factor:
                    g_level = g_level + eff
                    g_grid = g_grid + eff[:, None]
                elif item_factor and f == item_factor:
                    g_level = g_level + jnp.mean(eff)
                    g_grid = g_grid + eff[None, :]
                else:
                    g_level = g_level + jnp.mean(eff)
                    g_grid = g_grid + jnp.mean(eff)
            sigma_g = numpyro.sample("sigma_give_up", dist.HalfNormal(prior_sigma_scale))
            give_up = features["give_up"]
            _censored_lognormal_site(
                "give_up_obs",
                center + scale * mu_g,
                scale * sigma_g,
                None if prior_mode else features["obs"],
                1 - jnp.asarray(give_up),
            )
            loc_g = center + scale * (alpha_g + g_level)
            loc_g_grid = center + scale * (alpha_g + g_grid)
            sd_g = scale * sigma_g

        if budgets:
            lb = jnp.log(jnp.asarray(budgets, dtype=jnp.float32))
            # per (model, task, budget), then averaged over tasks with equal weight
            ci_grid = cumulative_incidence(
                lb[None, None, :],
                loc_s_grid[:, :, None],
                sd_s * jnp.ones_like(loc_s_grid)[:, :, None],
                None if loc_g_grid is None else jnp.broadcast_to(loc_g_grid, loc_s_grid.shape)[:, :, None],
                None if sd_g is None else sd_g * jnp.ones_like(loc_s_grid)[:, :, None],
            )
            p_grid = (1.0 - p_never_grid)[:, :, None] * ci_grid
            numpyro.deterministic("p_success_by_budget", jnp.mean(p_grid, axis=1))
            # at the average task (old summary), kept and labelled
            ci_avg = cumulative_incidence(
                lb[None, :],
                loc_s[:, None],
                sd_s * jnp.ones_like(loc_s)[:, None],
                None if loc_g is None else loc_g[:, None],
                None if sd_g is None else sd_g * jnp.ones_like(loc_g)[:, None],
            )
            if never_solves:
                p_never_avg = jax.nn.sigmoid(jnp.mean(logit_grid, axis=1))
                ci_avg = (1.0 - p_never_avg)[:, None] * ci_avg
            numpyro.deterministic("p_success_by_budget_at_average_task", ci_avg)

    return model_fn


def _warn_budgets_past_limit(features: Features, budgets: Sequence[float]) -> None:
    """Warn when a reported budget lies beyond every observed limit stop.

    Without a never-solves share the model assumes every run would succeed
    eventually, so its success curve keeps rising past the data and can
    overstate success far beyond the limit.
    """
    obs = np.asarray(features["obs"], dtype=float)
    cens = np.asarray(features["censored"]).astype(bool)
    if not cens.any():
        return
    top = float(np.nanmax(obs[cens]))
    past = [b for b in budgets if b > top]
    if past:
        warnings.warn(
            f"Budgets {past} are beyond the largest limit stop ({top:g}). Without "
            "never_solves: true the model assumes every run would eventually succeed, "
            "so success there is extrapolated and can be too high.",
            stacklevel=3,
        )


@model(
    story="""
    1. Each run of a model on a task has a latent time to success (compute,
       tokens or seconds), log-normally distributed: its log is the model's
       speed level plus the task's length plus normal noise with one shared
       spread. Models and tasks are exchangeable within their populations.
    2. A run that succeeds reveals its success time.
    3. A run that hits its resource limit without succeeding is
       right-censored: its success time is only known to exceed the compute
       it used (at least the limit). Censoring is assumed non-informative
       given the model and task.
    4. A run that stops on its own with a wrong answer is, depending on the
       processor setting, censored at its stop (it might still have
       succeeded), dropped, or a give-up event of a second, competing
       log-normal process with its own model and task levels; the two latent
       times are independent given the effects.
    5. Optionally, a share of runs would never succeed at any budget; that
       share varies by model and task on the log-odds scale. Without it, every
       run is assumed to succeed eventually.
    6. The success probability within a budget B is the chance the success
       time falls below B (and, with give-ups, before the run gives up), times
       the chance the run can succeed at all. It is reported per model as the
       average over the tasks in the data, and separately for one average
       task.
    7. Predictive draws of ``obs`` are latent success times, not observed run
       lengths: a draw above the limit means "would not have succeeded in
       time", and a draw of 1e30 means "would never succeed".
    """
)
def time_to_success_lognormal(
    ability_factor: str = "model",
    item_factor: str | None = "task",
    budgets: list[float] | None = None,
    competing: bool = False,
    give_up_factors: list[str] | None = None,
    never_solves: bool = False,
    prior_ability_scale: float = 1.0,
    prior_item_scale: float = 1.0,
    prior_sigma_scale: float = 1.0,
    prior_never_solves_scale: float = 1.0,
) -> Model:
    """Hierarchical log-normal accelerated-failure-time model of compute-to-success.

    Use after ``prepare_time_to_event`` and ``extract_time_to_event_features``.
    With ``budgets`` it stores ``p_success_by_budget`` [model x budget]: average
    success across the tasks in the data, the estimand behind "success rate at
    budget B" without pretending runs that were cut off had failed. It also
    stores ``p_success_by_budget_at_average_task``, the same curve for one
    average task.

    ``competing: true`` makes early failures a give-up hazard, and
    ``p_success_by_budget`` becomes the cumulative incidence. Giving up depends
    on the model and the task by default (``give_up_factors`` overrides this).

    ``never_solves: true`` adds a share of runs that would never succeed at any
    budget, varying by model and task on the log-odds scale, so success levels
    off instead of rising towards 1 past the largest limit. It is a run-level
    share: repeated runs of one model on one task are independent given the
    model and task effects. Without it, the model warns when a budget lies
    beyond every observed limit stop.
    """
    if give_up_factors is None:
        give_up_factors = [ability_factor] + ([item_factor] if item_factor else [])
    never_factors = ([ability_factor] + ([item_factor] if item_factor else [])) if never_solves else []
    fn = _aft_model(
        ability_factor=ability_factor,
        item_factor=item_factor,
        budgets=budgets,
        competing=competing,
        give_up_factors=give_up_factors,
        prior_ability_scale=prior_ability_scale,
        prior_item_scale=prior_item_scale,
        prior_sigma_scale=prior_sigma_scale,
        deterministic_prefix="success_time",
        never_solves=never_solves,
        prior_never_solves_scale=prior_never_solves_scale,
    )
    fn.coords_and_dims = _budget_coords_and_dims(
        ability_factor, budgets, give_up_factors if competing else [], never_factors
    )
    return fn


@model(
    story="""
    1. Each run spends a latent amount of compute, log-normally distributed:
       log compute is the model's level plus the task's level plus normal
       noise with one shared spread. Models and tasks are exchangeable within
       their populations.
    2. A run that finished (in success or failure) reveals the compute it
       used. A run stopped by its resource limit is right-censored at the
       limit: it would have used at least that much. Censoring is assumed
       non-informative given the model and task.
    """
)
def censored_lognormal_compute(
    ability_factor: str = "model",
    item_factor: str | None = "task",
    prior_ability_scale: float = 1.0,
    prior_item_scale: float = 1.0,
    prior_sigma_scale: float = 1.0,
) -> Model:
    """Compute per attempt with limit stops right-censored (midas-eval's compute submodel).

    Feed it every run with ``censored`` = hit a limit: ``prepare_time_to_event``
    with ``early_failure: censor`` (cleans times and folds in the limit value),
    then ``extract_time_to_event_features: {censored_column: hit_limit}``.
    Stores ``median_compute`` per model at an average task.
    """
    fn = _aft_model(
        ability_factor=ability_factor,
        item_factor=item_factor,
        budgets=None,
        competing=False,
        give_up_factors=[],
        prior_ability_scale=prior_ability_scale,
        prior_item_scale=prior_item_scale,
        prior_sigma_scale=prior_sigma_scale,
        deterministic_prefix="compute",
    )

    def coords_and_dims(coords, dims):
        if ability_factor in coords:
            dims["median_compute"] = [ability_factor]
        return coords, dims

    fn.coords_and_dims = coords_and_dims
    return fn


# --------------------------------------------------------------------------- joint model


@model(
    story="""
    1. Every model has two latent traits: ability (log-odds of success) and
       compute level (log compute per run). The pair is drawn from a
       bivariate normal population whose correlation is learned
       (LKJ prior), so a model's accuracy data inform its compute level and
       vice versa.
    2. Every task has a difficulty (for success) and a length (for compute),
       each drawn from its own normal population.
    3. A run succeeds with probability sigmoid(overall + ability - difficulty),
       independently given the effects.
    4. A run's compute is log-normal around its model level plus task length.
       Runs stopped by a resource limit are right-censored at the limit;
       runs with no compute record are left out of the compute part only.
    """
)
def joint_accuracy_censored_compute(
    ability_factor: str = "model",
    item_factor: str = "task",
    prior_ability_scale: float = 1.0,
    prior_item_scale: float = 1.5,
    prior_compute_scale: float = 1.0,
    prior_sigma_scale: float = 1.0,
    lkj_concentration: float = 2.0,
) -> Model:
    """midas-eval's joint model: accuracy IRT + right-censored compute, coupled per model.

    Features: ``obs`` (0/1), factor indices, and ``compute_obs`` /
    ``compute_censored`` / ``compute_mask`` /
    ``compute_log_center`` / ``compute_log_scale`` from
    ``extract_censored_compute_features``. Stores ``ability_compute_corr``.
    """

    def model_fn(features: Features) -> None:
        check_features(
            features,
            ["obs", f"{ability_factor}_index", f"{item_factor}_index", "compute_obs", "compute_censored"],
        )
        prior_mode = features["obs"] is None
        m_idx = _index(features, ability_factor)
        t_idx = _index(features, item_factor)
        n_m = int(features[f"num_{ability_factor}"])

        scales = numpyro.sample(
            "trait_scales",
            dist.HalfNormal(jnp.array([prior_ability_scale, prior_compute_scale])),
        )
        L = numpyro.sample("trait_corr_chol", dist.LKJCholesky(2, concentration=lkj_concentration))
        z = numpyro.sample("z_traits", dist.Normal(0, 1).expand([n_m, 2]))
        traits = z @ (scales[:, None] * L).T
        ability, compute_level = traits[:, 0], traits[:, 1]
        numpyro.deterministic(f"{ability_factor}_effects", ability)
        numpyro.deterministic(f"{ability_factor}_compute_effects", compute_level)
        numpyro.deterministic("ability_compute_corr", (L @ L.T)[0, 1])

        overall = numpyro.sample("overall", dist.Normal(0, 1.5))
        difficulty = _random_effect(features, item_factor, prior_item_scale)
        numpyro.deterministic(f"{item_factor}_effects", difficulty)
        numpyro.sample(
            "obs",
            dist.Binomial(
                total_count=features.get("n_total", 1),
                logits=overall + ability[m_idx] - difficulty[t_idx],
            ),
            obs=features["obs"],
        )

        center, scale = _log_time_frame(features, "compute_log")
        alpha_c = numpyro.sample("alpha_compute", dist.Normal(0, 1))
        length = _random_effect(features, item_factor, prior_item_scale, site=f"{item_factor}_length")
        numpyro.deterministic(f"{item_factor}_length_effects", length)
        sigma_c = numpyro.sample("sigma_compute", dist.HalfNormal(prior_sigma_scale))
        mu_c = alpha_c + compute_level[m_idx] + length[t_idx]
        _censored_lognormal_site(
            "compute_obs",
            center + scale * mu_c,
            scale * sigma_c,
            None if prior_mode else features["compute_obs"],
            features["compute_censored"],
            mask=features.get("compute_mask"),
        )
        # at the average length of the tasks in the data
        numpyro.deterministic(
            "median_compute", jnp.exp(center + scale * (alpha_c + compute_level + jnp.mean(length)))
        )

    def coords_and_dims(coords, dims):
        if ability_factor in coords:
            dims[f"{ability_factor}_compute_effects"] = [ability_factor]
            dims["median_compute"] = [ability_factor]
        if item_factor in coords:
            dims[f"{item_factor}_length_effects"] = [item_factor]
        return coords, dims

    model_fn.coords_and_dims = coords_and_dims
    return model_fn


__all__ = [
    "censored_lognormal_compute",
    "crossed_irt_binomial",
    "cumulative_incidence",
    "joint_accuracy_censored_compute",
    "time_to_success_lognormal",
]

