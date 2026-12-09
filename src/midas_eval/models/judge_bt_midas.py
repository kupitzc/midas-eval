"""Hierarchical Bradley-Terry MIDAS for Pairwise Preference & Judge-Bias Decomposition.

Data -> Artifact Seam (Stage 2: Pairwise Battle Logs -> Debiased Skill & Judge Biases)
--------------------------------------------------------------------------------------
Why this file exists:
    Raw pairwise win rates and Elo leaderboards blend genuine model quality with
    evaluator artifacts (slot-order preference, verbosity/formatting rewards,
    judge self-preference, and sharper vs. noisier raters). Adapting the
    sign-selective vs. additive bias decomposition from Kupitz (2020), this model
    separates latent Bradley-Terry skill from judge-specific biases and inverse
    temperature (sharpness):

        logit P(A > B | j, q) = kappa_j * (theta_A - theta_B)
                              + beta_pos[j]                                # Position bias (A vs B)
                              + beta_len[j] * log((len_A + 1)/(len_B + 1)) # Length association
                              + beta_fmt[j] * (fmt_A - fmt_B)              # Markdown formatting
                              + beta_self[j] * I_self(j, A, B)             # Judge self-preference
                              + u_judge_model[j, A] - u_judge_model[j, B]

    Latent skill ``theta`` maps directly onto the standard Chatbot Arena Elo scale
    (``Elo = 1000 + (400 / ln 10) * theta``) for direct comparison against raw Elo.

Where to look first:
    - ``extract_style_features``: deterministic length and formatting features.
    - ``build_pairwise_design``: validates battle logs and constructs factor indices.
    - ``build_judge_bt_midas_model`` / ``fit_judge_bt_midas``: PyMC model + NUTS fit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

ELO_SCALE = 400.0 / np.log(10.0)  # ~173.7178 Elo points per 1.0 logit unit

_MD_HEADER_RE = re.compile(r"(?m)^#{1,6}\s")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s")
_MD_BOLD_RE = re.compile(r"\*\*[^*]+\*\*")
_MD_CODE_RE = re.compile(r"```")


def extract_style_features(text: str) -> tuple[int, float]:
    """Compute character length and a compact markdown-formatting score for one response."""
    if not isinstance(text, str) or not text:
        return 0, 0.0
    n_chars = len(text)
    n_headers = len(_MD_HEADER_RE.findall(text))
    n_bullets = len(_MD_BULLET_RE.findall(text))
    n_bold = len(_MD_BOLD_RE.findall(text))
    n_code = len(_MD_CODE_RE.findall(text)) // 2
    # Log-compressed markdown intensity (prevents single massive list from dominating)
    fmt_score = float(np.log1p(n_headers + n_bullets + n_bold + 2 * n_code))
    return n_chars, fmt_score


@dataclass(frozen=True)
class IndexedPairwiseDesign:
    """Indexed pairwise battle arrays for Hierarchical Bradley-Terry MIDAS."""

    df: pd.DataFrame
    models: tuple[str, ...]
    judges: tuple[str, ...]
    model_a_idx: np.ndarray
    model_b_idx: np.ndarray
    judge_idx: np.ndarray
    y_a_wins: np.ndarray
    delta_log_len: np.ndarray
    delta_fmt: np.ndarray
    self_pref_sign: np.ndarray  # +1 if judge==model_a, -1 if judge==model_b, 0 otherwise


def build_pairwise_design(
    df: pd.DataFrame,
    *,
    judge_col: str = "judge_group",
    self_pref_map: dict[str, set[str]] | None = None,
    require_style_cols: bool = True,
) -> IndexedPairwiseDesign:
    """Standardize decisive pairwise battles (A wins vs B wins) into indexed arrays."""
    required = {"model_a", "model_b", "y_a_wins"}
    if require_style_cols:
        required |= {"len_a", "len_b", "fmt_a", "fmt_b"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Pairwise DataFrame missing columns: {sorted(missing)}")

    work = df.copy().reset_index(drop=True)
    if judge_col not in work.columns:
        work[judge_col] = "human"

    models = tuple(sorted(set(work["model_a"].astype(str)) | set(work["model_b"].astype(str))))
    judges = tuple(sorted(work[judge_col].astype(str).unique().tolist()))
    m_map = {k: i for i, k in enumerate(models)}
    j_map = {k: i for i, k in enumerate(judges)}

    if {"len_a", "len_b"}.issubset(work.columns):
        len_a = np.maximum(work["len_a"].to_numpy(dtype=np.float64), 1.0)
        len_b = np.maximum(work["len_b"].to_numpy(dtype=np.float64), 1.0)
        delta_log_len = np.log(len_a) - np.log(len_b)
    else:
        delta_log_len = np.zeros(len(work), dtype=np.float64)

    if {"fmt_a", "fmt_b"}.issubset(work.columns):
        delta_fmt = work["fmt_a"].to_numpy(dtype=np.float64) - work["fmt_b"].to_numpy(dtype=np.float64)
    else:
        delta_fmt = np.zeros(len(work), dtype=np.float64)

    self_sign = np.zeros(len(work), dtype=np.float64)
    if self_pref_map:
        for i, row in enumerate(work.itertuples(index=False)):
            j_name = str(getattr(row, judge_col))
            favs = self_pref_map.get(j_name)
            if favs:
                a_match = str(row.model_a) in favs
                b_match = str(row.model_b) in favs
                if a_match and not b_match:
                    self_sign[i] = 1.0
                elif b_match and not a_match:
                    self_sign[i] = -1.0

    raw_y = pd.to_numeric(work["y_a_wins"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw_y)) or not np.all((raw_y == 0.0) | (raw_y == 1.0)):
        bad = sorted({float(v) for v in raw_y if not np.isfinite(v) or v not in (0.0, 1.0)})[:5]
        raise ValueError(
            f"Pairwise `y_a_wins` must contain strictly binary {{0, 1}} outcomes (no ties or "
            f"fractional scores); found invalid values {bad}. Resolve ties explicitly before fitting."
        )

    return IndexedPairwiseDesign(
        df=work,
        models=models,
        judges=judges,
        model_a_idx=work["model_a"].astype(str).map(m_map).to_numpy(dtype=int),
        model_b_idx=work["model_b"].astype(str).map(m_map).to_numpy(dtype=int),
        judge_idx=work[judge_col].astype(str).map(j_map).to_numpy(dtype=int),
        y_a_wins=raw_y.astype(int),
        delta_log_len=delta_log_len,
        delta_fmt=delta_fmt,
        self_pref_sign=self_sign,
    )


def build_judge_bt_midas_model(
    design: IndexedPairwiseDesign,
    *,
    include_style_covariates: bool = True,
    include_position_bias: bool = True,
    include_self_preference: bool = False,
    include_judge_temperature: bool = True,
    kappa_identifiability: str = "anchor",
    use_binomial_aggregation: bool = False,
    component_zero_sum: bool = False,
    theta_parameterization: str = "non_centered",
    sigma_theta_prior_sd: float = 1.5,
):
    """Build PyMC 6 Hierarchical Bradley-Terry MIDAS model (raw or style/judge-debiased).

    Parameters
    ----------
    kappa_identifiability : {"anchor", "zero_sum"}, default "anchor"
        Identifiability constraint for judge sharpness `kappa_judge` when
        `include_judge_temperature=True` and `n_judges > 1`. `"anchor"` pins the
        `"human"` (or first) judge to `kappa=1.0`; `"zero_sum"` places a
        `ZeroSumNormal` prior on `log(kappa_judge)` so geometric-mean sharpness equals
        1.0, reducing `sigma_theta * kappa_judge` scale-ridge autocorrelation on large
        multi-judge panels.
    use_binomial_aggregation : bool, default False
        When True, collapses repeated `(model_a, model_b, judge)` (and `self_pref_sign`
        when active) rows into exact sufficient-statistic `pm.Binomial(n, p)` cells,
        yielding identical log-likelihood differences and gradients up to an additive
        combinatorial constant with ~10-20x speedup on multi-ballot panels. Raises
        ValueError if enabled alongside non-zero varying style covariates.
    component_zero_sum : bool, default False
        When True, detects connected components of the undirected `(model_a, model_b)`
        comparison graph and places an independent `ZeroSumNormal` identifiability
        constraint on each component of size >= 2. Eliminates the (C - 1)-dimensional
        unidentified between-component mean nullspace on disconnected multi-year or
        multi-discipline panels (e.g., Eurovision contest years or figure skating disciplines).
    theta_parameterization : {"non_centered", "centered"}, default "non_centered"
        Parameterization of latent skill `theta` relative to `sigma_theta`. `"centered"`
        often mixes substantially better when pairwise counts per entity are large.
    sigma_theta_prior_sd : float, default 1.5
        Scale parameter of the HalfNormal prior on `sigma_theta`.
    """
    import pymc as pm
    import pytensor.tensor as pt
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if kappa_identifiability not in ("anchor", "zero_sum"):
        raise ValueError("kappa_identifiability must be 'anchor' or 'zero_sum'.")
    if theta_parameterization not in ("non_centered", "centered"):
        raise ValueError("theta_parameterization must be 'non_centered' or 'centered'.")
    if not np.isfinite(sigma_theta_prior_sd) or sigma_theta_prior_sd <= 0.0:
        raise ValueError(f"sigma_theta_prior_sd must be finite and > 0; got {sigma_theta_prior_sd}.")

    use_self = bool(include_self_preference and np.any(design.self_pref_sign != 0.0))
    if (
        use_binomial_aggregation
        and include_style_covariates
        and (np.any(design.delta_log_len != 0.0) or np.any(design.delta_fmt != 0.0))
    ):
        raise ValueError(
            "use_binomial_aggregation=True cannot be combined with non-zero varying style "
            "covariates (breaks sufficient-statistic equivalence); disable style covariates "
            "or set use_binomial_aggregation=False."
        )

    n_models = len(design.models)
    n_judges = len(design.judges)
    coords = {
        "model": list(design.models),
        "judge": list(design.judges),
    }

    with pm.Model(coords=coords) as model:
        # Zero-sum latent model skill (identifiable anchor: mean Elo = 1000)
        sigma_theta = pm.HalfNormal("sigma_theta", sigma=float(sigma_theta_prior_sd))

        comp_members: list[np.ndarray] | None = None
        if component_zero_sum and n_models >= 2 and len(design.model_a_idx) > 0:
            rows_e = np.concatenate([design.model_a_idx, design.model_b_idx])
            cols_e = np.concatenate([design.model_b_idx, design.model_a_idx])
            adj = csr_matrix(
                (np.ones(len(rows_e), dtype=np.int8), (rows_e, cols_e)),
                shape=(n_models, n_models),
            )
            n_comp, comp_labels = connected_components(adj, directed=False)
            if n_comp > 1:
                comp_members = [np.flatnonzero(comp_labels == c) for c in range(n_comp)]

        if comp_members is not None:
            parts_t = []
            order_idx = []
            for c_id, idx_c in enumerate(comp_members):
                order_idx.append(idx_c)
                if len(idx_c) == 1:
                    parts_t.append(pt.zeros(1))
                elif theta_parameterization == "centered":
                    parts_t.append(pm.ZeroSumNormal(f"theta_comp_{c_id}", sigma=sigma_theta, shape=len(idx_c)))
                else:
                    parts_t.append(pm.ZeroSumNormal(f"theta_raw_comp_{c_id}", sigma=1.0, shape=len(idx_c)))
            inv_perm = np.argsort(np.concatenate(order_idx))
            assembled = pt.concatenate(parts_t)[inv_perm]
            if theta_parameterization == "centered":
                theta = pm.Deterministic("theta", assembled, dims="model")
            else:
                theta = pm.Deterministic("theta", assembled * sigma_theta, dims="model")
        else:
            if theta_parameterization == "centered":
                theta_raw = pm.ZeroSumNormal("theta_raw", sigma=sigma_theta, dims="model")
                theta = pm.Deterministic("theta", theta_raw, dims="model")
            else:
                theta_raw = pm.ZeroSumNormal("theta_raw", sigma=1.0, dims="model")
                theta = pm.Deterministic("theta", theta_raw * sigma_theta, dims="model")
        pm.Deterministic("elo", 1000.0 + ELO_SCALE * theta, dims="model")

        # Judge-specific inverse-temperature / sharpness scale
        # Prevents sharper judges on asymmetric A/B slots from leaking into spurious position bias!
        if include_judge_temperature and n_judges > 1:
            if kappa_identifiability == "zero_sum":
                log_kappa = pm.ZeroSumNormal("log_kappa_raw", sigma=0.7, dims="judge")
                kappa_judge = pm.Deterministic("kappa_judge", pt.exp(log_kappa), dims="judge")
            else:
                anchor_idx = design.judges.index("human") if "human" in design.judges else 0
                log_kappa_free = pm.Normal("log_kappa_free", mu=0.0, sigma=0.7, shape=n_judges - 1)
                parts = []
                free_i = 0
                for j in range(n_judges):
                    if j == anchor_idx:
                        parts.append(pt.zeros(1))
                    else:
                        parts.append(log_kappa_free[free_i : free_i + 1])
                        free_i += 1
                kappa_judge = pm.Deterministic("kappa_judge", pt.exp(pt.concatenate(parts)), dims="judge")
        else:
            kappa_judge = None

        beta_pos = pm.Normal("beta_pos", mu=0.0, sigma=0.5, dims="judge") if include_position_bias else None
        if include_style_covariates:
            beta_len = pm.Normal("beta_len", mu=0.0, sigma=1.0, dims="judge")
            beta_fmt = pm.Normal("beta_fmt", mu=0.0, sigma=1.0, dims="judge")
        else:
            beta_len = None
            beta_fmt = None
        beta_self = pm.Normal("beta_self", mu=0.0, sigma=1.0) if use_self else None

        if use_binomial_aggregation:
            s_vals = design.self_pref_sign if use_self else np.zeros_like(design.self_pref_sign)
            if not np.all(np.isfinite(s_vals)):
                raise ValueError("self_pref_sign must be finite when use_binomial_aggregation=True.")
            cell_df = pd.DataFrame(
                {
                    "a": design.model_a_idx,
                    "b": design.model_b_idx,
                    "j": design.judge_idx,
                    "s": s_vals,
                    "y": design.y_a_wins,
                }
            )
            agg = (
                cell_df.groupby(["a", "b", "j", "s"], sort=False, as_index=False, dropna=False)
                .agg(n=("y", "size"), k=("y", "sum"))
            )
            a_c = agg["a"].to_numpy(dtype=int)
            b_c = agg["b"].to_numpy(dtype=int)
            j_c = agg["j"].to_numpy(dtype=int)
            eta = (
                kappa_judge[j_c] * (theta[a_c] - theta[b_c])
                if kappa_judge is not None
                else theta[a_c] - theta[b_c]
            )
            if beta_pos is not None:
                eta = eta + beta_pos[j_c]
            if beta_self is not None:
                eta = eta + beta_self * agg["s"].to_numpy(dtype=np.float64)
            pm.Binomial(
                "y_obs",
                n=agg["n"].to_numpy(dtype=int),
                p=pm.math.sigmoid(eta),
                observed=agg["k"].to_numpy(dtype=int),
            )
        else:
            eta = (
                kappa_judge[design.judge_idx] * (theta[design.model_a_idx] - theta[design.model_b_idx])
                if kappa_judge is not None
                else theta[design.model_a_idx] - theta[design.model_b_idx]
            )
            if beta_pos is not None:
                eta = eta + beta_pos[design.judge_idx]
            if beta_len is not None and beta_fmt is not None:
                eta = (
                    eta
                    + beta_len[design.judge_idx] * design.delta_log_len
                    + beta_fmt[design.judge_idx] * design.delta_fmt
                )
            if beta_self is not None:
                eta = eta + beta_self * design.self_pref_sign
            pm.Bernoulli("y_obs", p=pm.math.sigmoid(eta), observed=design.y_a_wins)

        _ = n_judges
        _ = pt

    return model


def fit_judge_bt_midas(
    design: IndexedPairwiseDesign,
    *,
    include_style_covariates: bool = True,
    include_position_bias: bool = True,
    include_self_preference: bool = False,
    include_judge_temperature: bool = True,
    kappa_identifiability: str = "anchor",
    use_binomial_aggregation: bool = False,
    component_zero_sum: bool = False,
    theta_parameterization: str = "non_centered",
    sigma_theta_prior_sd: float = 1.5,
    draws: int = 600,
    tune: int = 600,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.90,
    run_tier: str | None = None,
    leave_free_cores: int = 4,
    random_seed: int = 20261205,
):
    """Fit Bradley-Terry MIDAS via Rust `nutpie` NUTS with optional ``run_tier`` budgeting."""
    import pymc as pm

    from midas_eval.workflow import RunTier, resolve_mcmc_profile

    if run_tier is not None:
        profile = resolve_mcmc_profile(
            run_tier,
            cores=cores,
            leave_free_cores=leave_free_cores,
        )
    else:
        profile = resolve_mcmc_profile(
            RunTier.LONG,
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            leave_free_cores=leave_free_cores,
        )

    model = build_judge_bt_midas_model(
        design,
        include_style_covariates=include_style_covariates,
        include_position_bias=include_position_bias,
        include_self_preference=include_self_preference,
        include_judge_temperature=include_judge_temperature,
        kappa_identifiability=kappa_identifiability,
        use_binomial_aggregation=use_binomial_aggregation,
        component_zero_sum=component_zero_sum,
        theta_parameterization=theta_parameterization,
        sigma_theta_prior_sd=sigma_theta_prior_sd,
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
    idata.attrs["midas_run_tier"] = str(run_tier) if run_tier is not None else "custom"
    idata.attrs["midas_cores"] = profile.cores
    return model, idata
