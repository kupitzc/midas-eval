"""MIDAS-Eval: Hierarchical Bayesian Measurement for AI Agents and Human-AI Systems."""

from midas_eval.design import DesignAudit, IndexedAgentDesign, build_agent_design
from midas_eval.schema import (
    CANONICAL_AGENT_COLUMNS,
    METR_TIME_HORIZON_1_1_URL,
    load_metr_runs_jsonl,
    validate_agent_trials,
)
from midas_eval.simulate import SimulatedAgentStudy, simulate_agent_study

__all__ = [
    "CANONICAL_AGENT_COLUMNS",
    "METR_TIME_HORIZON_1_1_URL",
    "DesignAudit",
    "IndexedAgentDesign",
    "SimulatedAgentStudy",
    "build_agent_design",
    "load_metr_runs_jsonl",
    "simulate_agent_study",
    "validate_agent_trials",
]

__version__ = "0.1.0"
