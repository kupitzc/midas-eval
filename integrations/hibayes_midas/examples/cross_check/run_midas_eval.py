"""midas-eval side of the cross-check: same Inspect logs, PyMC + nutpie fits.

Run in the midas-eval environment (PyMC 6 and HiBayES cannot share one env:
they pin incompatible arviz/rich versions):

    cd <midas-eval repo>
    uv run python integrations/hibayes_midas/examples/cross_check/run_midas_eval.py LOGS OUT_DIR [--tier quick]

LOGS must hold JSON copies of the logs (``make_logs.py LOGS --json``, or
``inspect log convert --to json``): current Inspect ``.eval`` files use zstd
entries that Python < 3.14 ``zipfile`` cannot read.

Writes OUT_DIR/midas_eval_models.csv: per model, posterior mean and 90%
interval of ability (accuracy-only fit) and median compute (joint fit).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from midas_eval.adapters.inspect_log import load_inspect_eval_logs
from midas_eval.design import audit_design_overlap, build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, fit_agent_midas


def _per_model(idata, var: str, models: tuple[str, ...], prefix: str) -> pd.DataFrame:
    draws = idata.posterior[var].values.reshape(-1, len(models))
    return pd.DataFrame(
        {
            "model": [m.split("/")[-1] for m in models],
            f"{prefix}_mean": draws.mean(0),
            f"{prefix}_q05": np.quantile(draws, 0.05, axis=0),
            f"{prefix}_q95": np.quantile(draws, 0.95, axis=0),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs")
    ap.add_argument("out")
    ap.add_argument("--tier", default="quick", help="midas-eval run tier: dry|quick|long|ultra|final")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    trials = load_inspect_eval_logs(args.logs, pattern="*.json", drop_fatal_errors=True)
    print(audit_design_overlap(trials).format_report())
    design = build_agent_design(trials)

    acc_cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=False,
        include_suite_effects=False,
        include_task_family_effects=False,
    )
    joint_cfg = AgentMidasConfig(
        include_model_horizon_slopes=False,
        include_scaffold_effects=False,
        include_suite_effects=False,
        include_task_family_effects=False,
    )
    _, acc = fit_agent_midas(design, config=acc_cfg, run_tier=args.tier)
    _, joint = fit_agent_midas(design, config=joint_cfg, run_tier=args.tier)
    for name, idata in (("accuracy", acc), ("joint", joint)):  # noqa: B007
        print(name, "posterior vars:", sorted(idata.posterior.data_vars)[:40])

    ability_var = next(v for v in ("theta_centered", "theta", "theta_model") if v in acc.posterior)
    table = _per_model(acc, ability_var, design.models, "ability")
    compute_var = next((v for v in ("psi_centered", "psi", "psi_model") if v in joint.posterior), None)
    if compute_var is not None:
        table = table.merge(_per_model(joint, compute_var, design.models, "compute_level"), on="model")
    table.to_csv(out / "midas_eval_models.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
