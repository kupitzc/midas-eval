"""MIDAS-Eval: Hierarchical Bayesian Measurement for AI Agents and Human-AI Systems."""

from midas_eval.design import DesignAudit, IndexedAgentDesign, build_agent_design
from midas_eval.schema import (
    CANONICAL_AGENT_COLUMNS,
    METR_TIME_HORIZON_1_1_URL,
    load_metr_runs_jsonl,
    validate_agent_trials,
)
from midas_eval.simulate import SimulatedAgentStudy, simulate_agent_study
from midas_eval.workflow import (
    ConvergenceAudit,
    MCMCProfile,
    ParameterConvergence,
    RunTier,
    artifact_stem,
    audit_idata_convergence,
    resolve_mcmc_profile,
    subsample_trials,
)

__all__ = [
    "CANONICAL_AGENT_COLUMNS",
    "METR_TIME_HORIZON_1_1_URL",
    "ConvergenceAudit",
    "DesignAudit",
    "IndexedAgentDesign",
    "MCMCProfile",
    "ParameterConvergence",
    "RunTier",
    "SimulatedAgentStudy",
    "artifact_stem",
    "audit_idata_convergence",
    "build_agent_design",
    "load_metr_runs_jsonl",
    "resolve_mcmc_profile",
    "simulate_agent_study",
    "subsample_trials",
    "validate_agent_trials",
]

__version__ = "0.1.0"
