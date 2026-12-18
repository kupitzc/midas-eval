"""hibayes-midas: midas-eval methods as HiBayES plugins.

Importing this package registers every component with HiBayES's registry.
In a config, point any section's ``path:`` at ``hibayes_midas_plugin.py``
(next to this package's ``pyproject.toml``) or at the file printed by
``python -m hibayes_midas``; one import registers everything for all stages.

Components
----------
extractors     limit_extractor, error_extractor, scaffold_extractor
processors     classify_run_outcome, drop_run_outcomes, prepare_time_to_event,
               extract_time_to_event_features, extract_censored_compute_features,
               audit_design_connectedness
checkers       design_connectedness (before fit)
models         crossed_irt_binomial, time_to_success_lognormal,
               censored_lognormal_compute, joint_accuracy_censored_compute
communicators  run_outcome_table, success_within_budget_table, judge_agreement_table
"""

from hibayes_midas import checkers, communicators, extractors, models, processors  # noqa: F401
from hibayes_midas.design import ConnectednessReport, audit_codes, audit_pair  # noqa: F401
from hibayes_midas.judge_agreement import JudgeAgreement, judge_agreement  # noqa: F401

__version__ = "0.1.0"
