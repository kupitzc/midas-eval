"""End to end: synthetic Inspect logs -> HiBayES pipeline with hibayes_midas plugins."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from hibayes.analysis_state import AnalysisState
from hibayes.load.extractors import base_extractor
from inspect_ai.log import read_eval_log

from hibayes_midas.extractors import error_extractor, limit_extractor, scaffold_extractor
from hibayes_midas.processors import audit_design_connectedness, classify_run_outcome
from hibayes_midas.synthetic import SyntheticTruth, make_synthetic_logs

PLUGIN = Path(__file__).resolve().parents[1] / "hibayes_midas_plugin.py"


def _frame(files):
    ex = [base_extractor(), limit_extractor(), error_extractor(), scaffold_extractor()]
    rows = []
    for f in files:
        log = read_eval_log(f)
        for s in log.samples:
            row = {}
            for e in ex:
                row.update(e(s, log))
            rows.append(row)
    return pd.DataFrame(rows)


def test_synthetic_logs_round_trip(tmp_path):
    truth = make_synthetic_logs(tmp_path, n_models=3, n_tasks=6, epochs=1)
    df = _frame(truth.files)
    assert set(df.columns) >= {"score", "hit_limit", "has_error", "scaffold", "total_tokens"}
    s = classify_run_outcome()(AnalysisState(data=df))
    assert set(s.processed_data["run_outcome"].astype(str)) <= {"success", "limit", "early_failure", "error"}


def test_disconnected_design_is_stopped_before_fitting(tmp_path):
    truth = make_synthetic_logs(tmp_path, n_models=4, n_tasks=8, epochs=1, disconnected=True)
    s = AnalysisState(data=_frame(truth.files))
    with pytest.raises(ValueError, match="disconnected"):
        audit_design_connectedness(pairs=[["model", "task"]], on_disconnected="raise")(s)


@pytest.mark.slow
def test_full_cli_recovers_success_within_budget(tmp_path):
    logs = tmp_path / "logs"
    make_synthetic_logs(logs)
    budgets = [30_000.0, 60_000.0, 100_000.0, 150_000.0]
    fit = {"samples": 1000, "warmup": 1000, "chains": 2, "seed": 0}
    cfg = {
        "data_loader": {
            "paths": {"files_to_process": [str(logs)]},
            "extractors": {
                "path": str(PLUGIN),
                "enabled": ["base_extractor", "limit_extractor", "error_extractor", "scaffold_extractor"],
            },
        },
        "data_process": {
            "processors": [
                "classify_run_outcome",
                {"drop_run_outcomes": {"outcomes": ["error"]}},
                {"prepare_time_to_event": {"time_column": "total_tokens", "early_failure": "competing"}},
                {"audit_design_connectedness": {"pairs": [["model", "task"]], "on_disconnected": "raise"}},
                {"extract_features": {"categorical_features": ["model", "task"]}},
                "extract_time_to_event_features",
            ]
        },
        "model": {
            "models": [
                {"name": "time_to_success_lognormal",
                 "config": {"tag": "competing", "competing": True, "budgets": budgets, "fit": fit}},
            ]
        },
        "check": {"checkers": ["design_connectedness", "divergences"]},
        "communicate": {"communicators": ["run_outcome_table", "success_within_budget_table"]},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    exe = shutil.which("hibayes-full", path=str(Path(sys.executable).parent))
    res = subprocess.run(
        [exe, "--config", str(cfg_path), "--out", str(tmp_path / "out"), "--no-tui"],
        check=False, capture_output=True, text=True, timeout=900,
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]

    table = pd.read_csv(next((tmp_path / "out" / "communicate").glob("*success_within_budget.csv")))
    t = SyntheticTruth(**json.loads((logs / "truth.json").read_text()))
    inside = total = 0
    table = table[table["summary"] == "average over tasks"]
    for b in budgets:
        tv = t.p_success_by_budget(b, competing=True, over_tasks=True)
        for _, r in table[table.budget == b].iterrows():
            v = tv[t.models.index("synthetic/" + r.model)]
            inside += r["q0.050"] <= v <= r["q0.950"]
            total += 1
    # 90% intervals: expect ~21.6 of 24; fail only on clear miscalibration
    assert inside >= 18, f"{inside}/{total} truths inside 90% intervals"
