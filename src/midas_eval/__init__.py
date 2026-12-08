"""MIDAS-Eval: Hierarchical Bayesian Measurement for AI Agents and Human-AI Systems.

Architecture at a Glance (Data -> Artifact Seams)
-------------------------------------------------
1. **Ingest & Validate** (``schema``, ``adapters``): normalize raw evaluation logs
   (METR JSONL, UK AISI Inspect AI ``.eval``, EleutherAI ``lm-eval``) into one
   canonical trial table with explicit censoring and infrastructure-error flags.
2. **Audit Design & Index** (``design``): check bipartite overlap across models,
   scaffolds, suites, and tasks *before* sampling so unidentifiable contrasts fail
   loudly rather than silently leaning on priors.
3. **Fit Generative Process Models** (``models``): joint IRT + right-censored
   compute (``agent_midas``), cross-suite LKJ manifolds (``unified_manifold``),
   temperature-adjusted pairwise judge models (``judge_bt_midas``), fused Numba
   Wiener diffusion models (``wiener_fpt``, ``human_ai_wdm``), domain-transfer
   sports models (``sports_midas``), and exact compression / marginalization
   helpers (``marginalization``, ``residual_stacking``).
4. **Escalate, Diagnose & Present** (``workflow``, ``palette``): 5-tier MCMC
   compute ladder, exception-first convergence triage, synthetic parameter
   recovery (``simulate``), and the shared Orange-Teal-Lavender figure palette.
"""

from midas_eval.design import DesignAudit, IndexedAgentDesign, build_agent_design
from midas_eval.palette import BRAND_CYCLE, PALETTE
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
    "BRAND_CYCLE",
    "CANONICAL_AGENT_COLUMNS",
    "METR_TIME_HORIZON_1_1_URL",
    "PALETTE",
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
