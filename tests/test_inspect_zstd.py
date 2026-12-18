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
