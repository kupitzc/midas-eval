"""midas-eval side of the cross-check: same Inspect logs, PyMC + nutpie fits.

Run in the midas-eval environment (PyMC 6 and HiBayES cannot share one env:
they pin incompatible arviz/rich versions):

    cd <midas-eval repo>
    uv run python integrations/hibayes_midas/examples/cross_check/run_midas_eval.py LOGS OUT_DIR [--tier quick]

LOGS must hold JSON copies of the logs (``make_logs.py LOGS --json``, or
``inspect log convert --to json``): current Inspect ``.eval`` files use zstd
entries that the standard-library ``zipfile`` cannot read.

Censoring matches the HiBayES side: only runs with a recorded Inspect limit
stop are censored (``censor_fraction=None`` turns off midas-eval's near-limit
heuristic for older logs).

Writes OUT_DIR/midas_eval_models.csv (per model: posterior mean and 90%
interval of ability from the accuracy-only fit and compute level from the
joint fit), OUT_DIR/midas_eval_rows.csv (the row keys used) and
OUT_DIR/midas_eval_diagnostics.csv (max r-hat, min bulk ESS per fit).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from midas_eval.adapters.inspect_log import load_inspect_eval_logs
from midas_eval.design import audit_design_overlap, build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, fit_agent_midas


def _short_names(models: tuple[str, ...]) -> list[str]:
    short = [m.split("/")[-1] for m in models]
    if len(set(short)) != len(short):
        raise ValueError(f"model names collide after dropping the provider prefix: {models}")
    return short


def _per_model(idata, var: str, models: tuple[str, ...], prefix: str) -> pd.DataFrame:
    draws = idata.posterior[var].values.reshape(-1, len(models))
    return pd.DataFrame(
        {
            "model": _short_names(models),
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

    trials = load_inspect_eval_logs(
        args.logs, pattern="*.json", drop_fatal_errors=True, censor_fraction=None
    )
    trials.to_csv(out / "midas_eval_rows.csv", index=False)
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
    diag = []
    for name, idata, var in (("accuracy", acc, "theta_centered"), ("joint", joint, "psi_centered")):
        summ = az.summary(idata, kind="diagnostics")
        worst = summ["r_hat"].idxmax()
        comp = summ.loc[[i for i in summ.index if i.startswith(var)]]
        diag.append(
            {
                "fit": name,
                "max_r_hat": float(summ["r_hat"].max()),
                "worst_param": str(worst),
                "min_ess_bulk": float(summ["ess_bulk"].min()),
                "compared_var": var,
                "compared_max_r_hat": float(comp["r_hat"].max()) if len(comp) else float("nan"),
                "compared_min_ess_bulk": float(comp["ess_bulk"].min()) if len(comp) else float("nan"),
            }
        )
    pd.DataFrame(diag).to_csv(out / "midas_eval_diagnostics.csv", index=False)
    print(pd.DataFrame(diag).round(3).to_string(index=False))

    ability_var = next(v for v in ("theta_centered", "theta", "theta_model") if v in acc.posterior)
    table = _per_model(acc, ability_var, design.models, "ability")
    compute_var = next((v for v in ("psi_centered", "psi", "psi_model") if v in joint.posterior), None)
    if compute_var is not None:
        table = table.merge(_per_model(joint, compute_var, design.models, "compute_level"), on="model")
    table.to_csv(out / "midas_eval_models.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
