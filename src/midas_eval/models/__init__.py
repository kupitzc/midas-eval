"""Hierarchical Bayesian measurement models for Track A and Track B."""

from midas_eval.models.agent_midas import (
    AgentMidasConfig,
    build_agent_midas_model,
    compute_naive_baselines,
    fit_agent_midas,
    summarize_agent_posteriors,
)
from midas_eval.models.human_ai_wdm import (
    HumanAiWdmSpec,
    WdmTrialParameters,
    wiener_fpt_logpdf,
)
from midas_eval.models.marginalization import (
    CompressedNormalCells,
    audit_gauss_hermite_accuracy,
    compress_uncensored_lognormal_cells,
    compressed_normal_logp_numpy,
    compressed_normal_logp_pytensor,
    exact_1d_binary_marginal_logp_quad,
    gauss_hermite_standard_normal_rule,
    gaussian_intercept_marginal_logp_numpy,
    gaussian_intercept_marginal_logp_pytensor,
    gh_binary_intercept_marginal_logp_numpy,
    gh_binary_intercept_marginal_logp_pytensor,
    predict_censored_normal_group_marginal_lpd,
    predict_gh_binary_posterior_probs,
    sample_gaussian_group_intercepts_posterior,
)
from midas_eval.models.residual_stacking import (
    CrossFittedGbdtResult,
    ResidualStackingFit,
    build_residual_stacking_model,
    evaluate_by_support_bucket,
    fit_and_predict_residual_stacking,
    fit_cross_fitted_gbdt_offset,
)

__all__ = [
    "AgentMidasConfig",
    "CompressedNormalCells",
    "CrossFittedGbdtResult",
    "HumanAiWdmSpec",
    "ResidualStackingFit",
    "WdmTrialParameters",
    "audit_gauss_hermite_accuracy",
    "build_agent_midas_model",
    "build_residual_stacking_model",
    "compress_uncensored_lognormal_cells",
    "compressed_normal_logp_numpy",
    "compressed_normal_logp_pytensor",
    "compute_naive_baselines",
    "evaluate_by_support_bucket",
    "exact_1d_binary_marginal_logp_quad",
    "fit_agent_midas",
    "fit_and_predict_residual_stacking",
    "fit_cross_fitted_gbdt_offset",
    "gauss_hermite_standard_normal_rule",
    "gaussian_intercept_marginal_logp_numpy",
    "gaussian_intercept_marginal_logp_pytensor",
    "gh_binary_intercept_marginal_logp_numpy",
    "gh_binary_intercept_marginal_logp_pytensor",
    "predict_censored_normal_group_marginal_lpd",
    "predict_gh_binary_posterior_probs",
    "sample_gaussian_group_intercepts_posterior",
    "summarize_agent_posteriors",
    "wiener_fpt_logpdf",
]
