"""Regression tests for Inspect logs written by current inspect_ai (zstd .eval entries)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from midas_eval.adapters.inspect_log import load_inspect_log

FIX = Path(__file__).parent / "fixtures"
HAS_INSPECT = importlib.util.find_spec("inspect_ai") is not None


def test_json_copy_loads():
    rows = load_inspect_log(FIX / "inspect_zstd_small.json")
    assert len(rows) == 4


@pytest.mark.skipif(HAS_INSPECT, reason="inspect_ai installed; the fallback reader is used")
def test_zstd_eval_without_inspect_explains_conversion():
    with pytest.raises(ValueError, match="inspect log convert"):
        load_inspect_log(FIX / "inspect_zstd_small.eval")


@pytest.mark.skipif(not HAS_INSPECT, reason="needs inspect_ai")
def test_zstd_eval_matches_json_copy():
    a = load_inspect_log(FIX / "inspect_zstd_small.eval").sort_values("task_id").reset_index(drop=True)
    b = load_inspect_log(FIX / "inspect_zstd_small.json").sort_values("task_id").reset_index(drop=True)
    assert a.equals(b)


def test_censor_fraction_none_only_counts_recorded_limits():
    default = load_inspect_log(FIX / "inspect_zstd_small.json")
    strict = load_inspect_log(FIX / "inspect_zstd_small.json", censor_fraction=None)
    assert strict["is_right_censored"].sum() <= default["is_right_censored"].sum()
    assert np.all(strict["is_right_censored"] <= default["is_right_censored"])


def test_time_limit_does_not_become_a_token_cap(tmp_path):
    """A run stopped by a time limit is censored at the tokens it used, not the token limit."""
    import json

    log = json.loads((FIX / "inspect_zstd_small.json").read_text(encoding="utf-8"))
    log["samples"][1]["limit"] = {"type": "time", "limit": 600}
    log["samples"][2]["limit"] = {"type": "token", "limit": 150000}
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(log), encoding="utf-8")
    rows = load_inspect_log(path, censor_fraction=None).reset_index(drop=True)
    assert list(rows["is_right_censored"]) == [False, True, True, False]
    assert rows.loc[1, "compute_cap"] == rows.loc[1, "tokens_count"]
    assert rows.loc[2, "compute_cap"] == 150000.0


def test_wall_clock_limit_is_not_a_working_time_cap(tmp_path):
    """A 600 s wall-clock stop with 375 s of working time is censored at 375 s of working time."""
    import json

    log = json.loads((FIX / "inspect_zstd_small.json").read_text(encoding="utf-8"))
    s1, s2 = log["samples"][1], log["samples"][2]
    s1["limit"], s1["working_time"], s1["total_time"] = {"type": "time", "limit": 600}, 375.0, 600.0
    s2["limit"], s2["working_time"], s2["total_time"] = {"type": "working", "limit": 400}, 399.0, 700.0
    path = tmp_path / "clocks.json"
    path.write_text(json.dumps(log), encoding="utf-8")
    rows = load_inspect_log(path, compute_metric="working_time", censor_fraction=None).reset_index(drop=True)
    assert rows.loc[1, "compute_cap"] == 375.0
    assert rows.loc[2, "compute_cap"] == 400.0
