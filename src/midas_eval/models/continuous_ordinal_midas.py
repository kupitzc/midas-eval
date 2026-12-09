"""Continuous/Bounded, Native Ordinal, and Competing-Cause Hierarchical MIDAS Engines.

Extends `midas-eval` beyond binary pass/fail and single-event right-censored duration to
cover three ubiquitous measurement structures encountered in real-world audits:
  1. Continuous or bounded `(0, 1)` evaluation matrices (e.g., classifier accuracy tables,
     continuous cupping/rubric scores) via identity Normal/Student-t or exact
     Jacobian-corrected Logit-Normal hierarchical models.
  2. Native discrete ordinal ratings (e.g., quarter-point sensory ratings, conference peer
     review scores, Likert rubrics) via hierarchical cumulative Ordered Logistic
     (`pm.OrderedLogistic`) without ad-hoc binary dichotomization.
  3. Hierarchical multinomial outcome-cause models paired with Prentice (1978) cause-specific
     right-censored survival for competing-risks workflows (e.g., animal shelter intakes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, softmax
from scipy.stats import norm as scipy_norm
from scipy.stats import t as scipy_t


def _safe_logit(y: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    yc = np.clip(np.asarray(y, dtype=np.float64), eps, 1.0 - eps)
    return np.log(yc / (1.0 - yc))


# =============================================================================
# 1. Continuous / Bounded (0, 1) Crossed Hierarchical MIDAS
# =============================================================================


@dataclass(frozen=True)
class IndexedContinuousDesign:
    """Indexed continuous or bounded (0, 1) evaluation matrix."""

    entities: tuple[str, ...]
    items: tuple[str, ...]
    entity_idx: np.ndarray
    item_idx: np.ndarray
    y_raw: np.ndarray
    y_transformed: np.ndarray
    link: str  # "identity" | "logit"
    eps_clip: float
    X_cov: np.ndarray | None = None
    cov_names: tuple[str, ...] = ()


def build_continuous_design(
    df: pd.DataFrame,
    *,
    entity_col: str = "entity",
    item_col: str | None = "item",
    y_col: str = "y",
    link: str = "identity",
    eps_clip: float = 1e-4,
    X_cov: np.ndarray | None = None,
    cov_names: tuple[str, ...] = (),
) -> IndexedContinuousDesign:
    """Build validated indexed arrays for continuous or bounded (0, 1) hierarchical modeling."""
    if link not in ("identity", "logit"):
        raise ValueError(f"link must be 'identity' or 'logit'; got {link!r}.")
    work = df.reset_index(drop=True)
    y_raw = pd.to_numeric(work[y_col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(y_raw)):
        raise ValueError(f"Continuous outcome column {y_col!r} contains NaN or non-finite values.")
    if link == "logit":
        if np.any(y_raw < 0.0) or np.any(y_raw > 1.0):
            raise ValueError("link='logit' requires outcomes bounded in [0, 1].")
        y_tr = _safe_logit(y_raw, eps=eps_clip)
    else:
        y_tr = y_raw.copy()

    entities = tuple(sorted(work[entity_col].astype(str).unique().tolist()))
    e_map = {k: i for i, k in enumerate(entities)}
    e_idx = work[entity_col].astype(str).map(e_map).to_numpy(dtype=int)

    if item_col is not None and item_col in work.columns:
        items = tuple(sorted(work[item_col].astype(str).unique().tolist()))
        i_map = {k: i for i, k in enumerate(items)}
        i_idx = work[item_col].astype(str).map(i_map).to_numpy(dtype=int)
    else:
        items = ("_all",)
        i_idx = np.zeros(len(work), dtype=int)

    x_arr: np.ndarray | None = None
    names_out: tuple[str, ...] = ()
    if X_cov is not None:
        x_arr = np.asarray(X_cov, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] != len(work) or x_arr.shape[1] == 0:
            raise ValueError(f"X_cov shape mismatch: expected ({len(work)}, P > 0), got {x_arr.shape}.")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("X_cov contains non-finite values.")
        names_out = (
            tuple(cov_names)
            if len(cov_names) == x_arr.shape[1]
            else tuple(f"cov_{k}" for k in range(x_arr.shape[1]))
        )

    return IndexedContinuousDesign(
        entities=entities,
        items=items,
        entity_idx=e_idx,
        item_idx=i_idx,
        y_raw=y_raw,
        y_transformed=y_tr,
        link=link,
        eps_clip=float(eps_clip),
        X_cov=x_arr,
        cov_names=names_out,
    )


def build_continuous_midas_model(
    design: IndexedContinuousDesign,
    *,
    robust_student_t: bool = False,
    sigma_entity_prior_sd: float = 1.0,
    sigma_item_prior_sd: float = 1.5,
    item_parameterization: str = "non_centered",
    cov_prior_sd: float = 1.0,
):
    """Build crossed zero-sum hierarchical Normal / Student-t model on transformed scale."""
    import pymc as pm
    import pytensor.tensor as pt

    if item_parameterization not in ("non_centered", "centered"):
        raise ValueError("item_parameterization must be 'non_centered' or 'centered'.")

    y_tr = design.y_transformed
    y_loc = float(np.median(y_tr))
    y_scale = max(float(np.std(y_tr)), 0.1)
    has_entities = len(design.entities) > 1
    has_items = len(design.items) > 1
    has_cov = design.X_cov is not None and design.X_cov.shape[1] > 0

    coords: dict[str, object] = {
        "entity": list(design.entities),
        "item": list(design.items),
    }
    if has_cov:
        coords["cov"] = list(design.cov_names)

    with pm.Model(coords=coords) as model:
        mu_0 = pm.Normal("mu_0", mu=y_loc, sigma=max(2.0 * y_scale, 1.0))
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=max(1.5 * y_scale, 0.5))

        if has_entities:
            sigma_entity = pm.HalfNormal("sigma_entity", sigma=float(sigma_entity_prior_sd))
            z_entity = pm.ZeroSumNormal("z_entity", sigma=1.0, dims="entity")
            u_entity = pm.Deterministic("u_entity", z_entity * sigma_entity, dims="entity")
        else:
            u_entity = pt.zeros(len(design.entities))

        if has_items:
            sigma_item = pm.HalfNormal("sigma_item", sigma=float(sigma_item_prior_sd))
            if item_parameterization == "centered":
                v_item_raw = pm.ZeroSumNormal("v_item_raw", sigma=sigma_item, dims="item")
                v_item = pm.Deterministic("v_item", v_item_raw, dims="item")
            else:
                z_item = pm.ZeroSumNormal("z_item", sigma=1.0, dims="item")
                v_item = pm.Deterministic("v_item", z_item * sigma_item, dims="item")
        else:
            v_item = pt.zeros(len(design.items))

        mu = mu_0 + u_entity[design.entity_idx] + v_item[design.item_idx]
        if has_cov and design.X_cov is not None:
            beta_cov = pm.Normal("beta_cov", mu=0.0, sigma=float(cov_prior_sd), dims="cov")
            mu = mu + pt.dot(design.X_cov, beta_cov)

        if robust_student_t:
            nu_minus_2 = pm.Exponential("nu_minus_2", lam=1.0 / 10.0)
            nu = pm.Deterministic("nu", nu_minus_2 + 2.0)
            pm.StudentT("y_obs", nu=nu, mu=mu, sigma=sigma_obs, observed=y_tr)
        else:
            pm.Normal("y_obs", mu=mu, sigma=sigma_obs, observed=y_tr)

    return model


def fit_continuous_midas(
    design: IndexedContinuousDesign,
    *,
    robust_student_t: bool = False,
    sigma_entity_prior_sd: float = 1.0,
    sigma_item_prior_sd: float = 1.5,
    item_parameterization: str = "non_centered",
    cov_prior_sd: float = 1.0,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.92,
    leave_free_cores: int = 4,
    random_seed: int = 20261207,
):
    """Fit continuous / bounded Logit-Normal hierarchical MIDAS via Rust ``nutpie``."""
    import pymc as pm

    from midas_eval.workflow import RunTier, resolve_mcmc_profile

    profile = resolve_mcmc_profile(
        RunTier.LONG,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=cores,
        target_accept=target_accept,
        leave_free_cores=leave_free_cores,
    )
    model = build_continuous_midas_model(
        design,
        robust_student_t=robust_student_t,
        sigma_entity_prior_sd=sigma_entity_prior_sd,
        sigma_item_prior_sd=sigma_item_prior_sd,
        item_parameterization=item_parameterization,
        cov_prior_sd=cov_prior_sd,
    )
    with model:
        idata = pm.sample(
            draws=profile.draws,
            tune=profile.tune,
            chains=profile.chains,
            cores=profile.cores,
            random_seed=random_seed,
            nuts_sampler="nutpie",
            target_accept=profile.target_accept,
            progressbar=False,
        )
    return model, idata


def predict_continuous_midas_lpd(
    idata,
    train_design: IndexedContinuousDesign,
    test_df: pd.DataFrame,
    *,
    entity_col: str = "entity",
    item_col: str | None = "item",
    y_col: str = "y",
    X_cov_test: np.ndarray | None = None,
    seed: int = 20261207,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact marginal predictive lpd (nats/obs) and posterior mean predictions on test rows."""
    post = idata.posterior
    mu_0 = post["mu_0"].to_numpy().ravel()
    sig = post["sigma_obs"].to_numpy().ravel()
    n_draws = len(mu_0)
    n_test = len(test_df)
    rng = np.random.default_rng(seed)

    mu_draws = np.broadcast_to(mu_0[:, None], (n_draws, n_test)).copy()

    if "u_entity" in post:
        u_flat = post["u_entity"].to_numpy().reshape(n_draws, -1)
        sig_e = post["sigma_entity"].to_numpy().ravel()
        e_map = {k: i for i, k in enumerate(train_design.entities)}
        e_names = test_df[entity_col].astype(str).tolist()
        unseen_e = {nm: rng.normal(0.0, sig_e) for nm in sorted({x for x in e_names if x not in e_map})}
        for i, nm in enumerate(e_names):
            mu_draws[:, i] += u_flat[:, e_map[nm]] if nm in e_map else unseen_e[nm]

    if item_col is not None and item_col in test_df.columns and "v_item" in post:
        v_flat = post["v_item"].to_numpy().reshape(n_draws, -1)
        sig_i = post["sigma_item"].to_numpy().ravel()
        i_map = {k: i for i, k in enumerate(train_design.items)}
        i_names = test_df[item_col].astype(str).tolist()
        unseen_i = {nm: rng.normal(0.0, sig_i) for nm in sorted({x for x in i_names if x not in i_map})}
        for i, nm in enumerate(i_names):
            mu_draws[:, i] += v_flat[:, i_map[nm]] if nm in i_map else unseen_i[nm]

    if X_cov_test is not None and "beta_cov" in post:
        b_flat = post["beta_cov"].to_numpy().reshape(n_draws, -1)
        mu_draws += b_flat @ np.asarray(X_cov_test, dtype=np.float64).T

    y_raw = pd.to_numeric(test_df[y_col], errors="coerce").to_numpy(dtype=np.float64)
    if train_design.link == "logit":
        yc = np.clip(y_raw, train_design.eps_clip, 1.0 - train_design.eps_clip)
        y_tr = np.log(yc / (1.0 - yc))
        # Exact Jacobian for logit transformation: log |d logit(y) / dy| = -log(y) - log(1-y)
        log_jac = -np.log(yc) - np.log(1.0 - yc)
        y_pred_mean = expit(mu_draws).mean(axis=0)
    else:
        y_tr = y_raw
        log_jac = np.zeros(n_test, dtype=np.float64)
        y_pred_mean = mu_draws.mean(axis=0)

    if "nu" in post:
        nu_flat = post["nu"].to_numpy().ravel()[:, None]
        log_p = scipy_t.logpdf(y_tr[None, :], df=nu_flat, loc=mu_draws, scale=sig[:, None]) + log_jac[None, :]
    else:
        log_p = scipy_norm.logpdf(y_tr[None, :], loc=mu_draws, scale=sig[:, None]) + log_jac[None, :]

    lpd_obs = logsumexp(log_p, axis=0) - np.log(float(n_draws))
    return float(lpd_obs.mean()), lpd_obs, y_pred_mean


# =============================================================================
# 2. Native Cumulative Ordered Logistic Hierarchical MIDAS (`OrdinalMidas`)
# =============================================================================


@dataclass(frozen=True)
class IndexedOrdinalDesign:
    """Indexed native discrete ordinal rating table (0 .. n_levels - 1)."""

    entities: tuple[str, ...]
    items: tuple[str, ...]
    levels: tuple[object, ...]
    entity_idx: np.ndarray
    item_idx: np.ndarray
    y_ord: np.ndarray  # integer codes in {0, ..., C-1}
    X_cov: np.ndarray | None = None
    cov_names: tuple[str, ...] = ()


def build_ordinal_design(
    df: pd.DataFrame,
    *,
    levels: tuple[object, ...],
    entity_col: str = "entity",
    item_col: str | None = "item",
    y_col: str = "y_level",
    X_cov: np.ndarray | None = None,
    cov_names: tuple[str, ...] = (),
) -> IndexedOrdinalDesign:
    """Build validated indexed arrays for cumulative Ordered Logistic modeling."""
    if len(levels) < 3:
        raise ValueError(f"Ordinal design requires >= 3 ordered levels; got {len(levels)}.")
    work = df.reset_index(drop=True)
    lvl_map = {lv: idx for idx, lv in enumerate(levels)}
    mapped = work[y_col].map(lvl_map)
    if mapped.isna().any():
        bad = work.loc[mapped.isna(), y_col].unique()[:5].tolist()
        raise ValueError(f"Unrecognized ordinal levels in {y_col!r}: {bad} (expected subset of {levels}).")
    y_ord = mapped.to_numpy(dtype=int)

    entities = tuple(sorted(work[entity_col].astype(str).unique().tolist()))
    e_map = {k: i for i, k in enumerate(entities)}
    e_idx = work[entity_col].astype(str).map(e_map).to_numpy(dtype=int)

    if item_col is not None and item_col in work.columns:
        items = tuple(sorted(work[item_col].astype(str).unique().tolist()))
        i_map = {k: i for i, k in enumerate(items)}
        i_idx = work[item_col].astype(str).map(i_map).to_numpy(dtype=int)
    else:
        items = ("_all",)
        i_idx = np.zeros(len(work), dtype=int)

    x_arr: np.ndarray | None = None
    names_out: tuple[str, ...] = ()
    if X_cov is not None:
        x_arr = np.asarray(X_cov, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] != len(work) or x_arr.shape[1] == 0:
            raise ValueError(f"X_cov shape mismatch: expected ({len(work)}, P > 0), got {x_arr.shape}.")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("X_cov contains non-finite values.")
        names_out = (
            tuple(cov_names)
            if len(cov_names) == x_arr.shape[1]
            else tuple(f"cov_{k}" for k in range(x_arr.shape[1]))
        )

    return IndexedOrdinalDesign(
        entities=entities,
        items=items,
        levels=tuple(levels),
        entity_idx=e_idx,
        item_idx=i_idx,
        y_ord=y_ord,
        X_cov=x_arr,
        cov_names=names_out,
    )


def build_ordinal_midas_model(
    design: IndexedOrdinalDesign,
    *,
    sigma_entity_prior_sd: float = 1.0,
    sigma_item_prior_sd: float = 1.0,
    item_parameterization: str = "non_centered",
    cov_prior_sd: float = 1.0,
):
    """Build PyMC 6 cumulative Ordered Logistic model with zero-sum crossed random intercepts."""
    import pymc as pm
    import pytensor.tensor as pt

    if item_parameterization not in ("non_centered", "centered"):
        raise ValueError("item_parameterization must be 'non_centered' or 'centered'.")

    n_cuts = len(design.levels) - 1
    # Empirical cumulative logits for well-conditioned cutpoint prior centering
    counts = np.bincount(design.y_ord, minlength=len(design.levels)).astype(np.float64) + 0.5
    cum_p = np.cumsum(counts)[:-1] / counts.sum()
    init_cuts = np.log(cum_p / (1.0 - cum_p))

    has_entities = len(design.entities) > 1
    has_items = len(design.items) > 1
    has_cov = design.X_cov is not None and design.X_cov.shape[1] > 0

    coords: dict[str, object] = {
        "entity": list(design.entities),
        "item": list(design.items),
        "cutpoint": [f"c_{k}" for k in range(n_cuts)],
    }
    if has_cov:
        coords["cov"] = list(design.cov_names)

    with pm.Model(coords=coords) as model:
        cutpoints = pm.Normal(
            "cutpoints",
            mu=init_cuts,
            sigma=1.5,
            transform=pm.distributions.transforms.ordered,
            initval=init_cuts,
            dims="cutpoint",
        )
        if has_entities:
            sigma_entity = pm.HalfNormal("sigma_entity", sigma=float(sigma_entity_prior_sd))
            z_entity = pm.ZeroSumNormal("z_entity", sigma=1.0, dims="entity")
            u_entity = pm.Deterministic("u_entity", z_entity * sigma_entity, dims="entity")
        else:
            u_entity = pt.zeros(len(design.entities))

        if has_items:
            sigma_item = pm.HalfNormal("sigma_item", sigma=float(sigma_item_prior_sd))
            if item_parameterization == "centered":
                v_item_raw = pm.ZeroSumNormal("v_item_raw", sigma=sigma_item, dims="item")
                v_item = pm.Deterministic("v_item", v_item_raw, dims="item")
            else:
                z_item = pm.ZeroSumNormal("z_item", sigma=1.0, dims="item")
                v_item = pm.Deterministic("v_item", z_item * sigma_item, dims="item")
        else:
            v_item = pt.zeros(len(design.items))

        eta = u_entity[design.entity_idx] + v_item[design.item_idx]
        if has_cov and design.X_cov is not None:
            beta_cov = pm.Normal("beta_cov", mu=0.0, sigma=float(cov_prior_sd), dims="cov")
            eta = eta + pt.dot(design.X_cov, beta_cov)

        pm.OrderedLogistic("y_obs", eta=eta, cutpoints=cutpoints, observed=design.y_ord)

    return model


def fit_ordinal_midas(
    design: IndexedOrdinalDesign,
    *,
    sigma_entity_prior_sd: float = 1.0,
    sigma_item_prior_sd: float = 1.0,
    item_parameterization: str = "non_centered",
    cov_prior_sd: float = 1.0,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.92,
    leave_free_cores: int = 4,
    random_seed: int = 20261207,
):
    """Fit hierarchical Ordered Logistic MIDAS via Rust ``nutpie``."""
    import pymc as pm

    from midas_eval.workflow import RunTier, resolve_mcmc_profile

    profile = resolve_mcmc_profile(
        RunTier.LONG,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=cores,
        target_accept=target_accept,
        leave_free_cores=leave_free_cores,
    )
    model = build_ordinal_midas_model(
        design,
        sigma_entity_prior_sd=sigma_entity_prior_sd,
        sigma_item_prior_sd=sigma_item_prior_sd,
        item_parameterization=item_parameterization,
        cov_prior_sd=cov_prior_sd,
    )
    with model:
        idata = pm.sample(
            draws=profile.draws,
            tune=profile.tune,
            chains=profile.chains,
            cores=profile.cores,
            random_seed=random_seed,
            nuts_sampler="nutpie",
            target_accept=profile.target_accept,
            progressbar=False,
        )
    return model, idata


def predict_ordinal_midas_probs(
    idata,
    train_design: IndexedOrdinalDesign,
    test_df: pd.DataFrame,
    *,
    entity_col: str = "entity",
    item_col: str | None = "item",
    X_cov_test: np.ndarray | None = None,
    seed: int = 20261207,
) -> np.ndarray:
    """Return marginal posterior predictive category probabilities ``(n_test, n_levels)``."""
    post = idata.posterior
    cuts = post["cutpoints"].to_numpy()
    n_draws = int(cuts.shape[0] * cuts.shape[1])
    n_cuts = cuts.shape[-1]
    cuts_flat = cuts.reshape(n_draws, n_cuts)
    n_test = len(test_df)
    rng = np.random.default_rng(seed)

    eta = np.zeros((n_draws, n_test), dtype=np.float64)
    if "u_entity" in post:
        u_flat = post["u_entity"].to_numpy().reshape(n_draws, -1)
        sig_e = post["sigma_entity"].to_numpy().ravel()
        e_map = {k: i for i, k in enumerate(train_design.entities)}
        e_names = test_df[entity_col].astype(str).tolist()
        unseen_e = {nm: rng.normal(0.0, sig_e) for nm in sorted({x for x in e_names if x not in e_map})}
        for i, nm in enumerate(e_names):
            eta[:, i] += u_flat[:, e_map[nm]] if nm in e_map else unseen_e[nm]

    if item_col is not None and item_col in test_df.columns and "v_item" in post:
        v_flat = post["v_item"].to_numpy().reshape(n_draws, -1)
        sig_i = post["sigma_item"].to_numpy().ravel()
        i_map = {k: i for i, k in enumerate(train_design.items)}
        i_names = test_df[item_col].astype(str).tolist()
        unseen_i = {nm: rng.normal(0.0, sig_i) for nm in sorted({x for x in i_names if x not in i_map})}
        for i, nm in enumerate(i_names):
            eta[:, i] += v_flat[:, i_map[nm]] if nm in i_map else unseen_i[nm]

    if X_cov_test is not None and "beta_cov" in post:
        b_flat = post["beta_cov"].to_numpy().reshape(n_draws, -1)
        eta += b_flat @ np.asarray(X_cov_test, dtype=np.float64).T

    # Cumulative probabilities P(Y <= k) = sigmoid(c_k - eta)
    # Shape: (n_draws, n_test, n_cuts)
    cum_p = expit(cuts_flat[:, None, :] - eta[:, :, None])
    zeros = np.zeros((n_draws, n_test, 1), dtype=np.float64)
    ones = np.ones((n_draws, n_test, 1), dtype=np.float64)
    cdf = np.concatenate([zeros, cum_p, ones], axis=2)
    probs_draws = np.clip(np.diff(cdf, axis=2), 1e-12, 1.0)
    probs_draws = probs_draws / probs_draws.sum(axis=2, keepdims=True)
    return probs_draws.mean(axis=0)


# =============================================================================
# 3. Hierarchical Multinomial Competing-Outcome Model (for Competing Risks)
# =============================================================================


def build_categorical_outcome_midas_model(
    group_idx: np.ndarray,
    n_groups: int,
    X_cov: np.ndarray,
    y_cat: np.ndarray,
    n_classes: int,
    *,
    sigma_group_prior_sd: float = 0.75,
    cov_prior_sd: float = 1.0,
):
    """Build hierarchical multinomial logistic model with reference class 0 & zero-sum group offsets."""
    import pymc as pm
    import pytensor.tensor as pt

    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2; got {n_classes}.")
    n_free = n_classes - 1
    n_cov = X_cov.shape[1]

    with pm.Model() as model:
        alpha = pm.Normal("alpha_class", mu=0.0, sigma=1.5, shape=n_free)
        beta = pm.Normal("beta_class", mu=0.0, sigma=float(cov_prior_sd), shape=(n_cov, n_free))
        if n_groups > 1:
            sigma_grp = pm.HalfNormal("sigma_grp_class", sigma=float(sigma_group_prior_sd), shape=n_free)
            z_grp = pm.ZeroSumNormal("z_grp_class", sigma=1.0, shape=(n_free, n_groups), n_zerosum_axes=1)
            u_grp = pm.Deterministic("u_grp_class", (z_grp * sigma_grp[:, None]).T)  # (n_groups, n_free)
            eta_free = alpha[None, :] + pt.dot(X_cov, beta) + u_grp[group_idx]
        else:
            eta_free = alpha[None, :] + pt.dot(X_cov, beta)

        eta_full = pt.concatenate([pt.zeros((len(y_cat), 1)), eta_free], axis=1)
        pm.Categorical("y_cat_obs", logit_p=eta_full, observed=y_cat)

    return model


def predict_categorical_outcome_probs(
    idata,
    group_names_train: tuple[str, ...],
    group_names_test: list[str],
    X_cov_test: np.ndarray,
    *,
    seed: int = 20261207,
) -> np.ndarray:
    """Return marginal posterior predictive class probabilities ``(n_test, n_classes)``."""
    post = idata.posterior
    alpha = post["alpha_class"].to_numpy()
    n_draws = int(alpha.shape[0] * alpha.shape[1])
    n_free = alpha.shape[-1]
    alpha_f = alpha.reshape(n_draws, n_free)
    beta_f = post["beta_class"].to_numpy().reshape(n_draws, X_cov_test.shape[1], n_free)
    n_test = len(group_names_test)
    rng = np.random.default_rng(seed)

    eta_free = alpha_f[:, None, :] + np.einsum("np,spk->snk", X_cov_test, beta_f)
    if "u_grp_class" in post:
        u_f = post["u_grp_class"].to_numpy().reshape(n_draws, len(group_names_train), n_free)
        sig_f = post["sigma_grp_class"].to_numpy().reshape(n_draws, n_free)
        g_map = {k: i for i, k in enumerate(group_names_train)}
        unseen = {nm: rng.normal(0.0, sig_f) for nm in sorted({g for g in group_names_test if g not in g_map})}
        for i, nm in enumerate(group_names_test):
            eta_free[:, i, :] += u_f[:, g_map[nm], :] if nm in g_map else unseen[nm]

    eta_full = np.concatenate([np.zeros((n_draws, n_test, 1)), eta_free], axis=2)
    probs = softmax(eta_full, axis=2)
    return probs.mean(axis=0)
