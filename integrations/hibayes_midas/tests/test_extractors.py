import math

from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalError,
    EvalLog,
    EvalPlan,
    EvalPlanStep,
    EvalSample,
    EvalSampleLimit,
    EvalSpec,
)
from inspect_ai.model import ModelUsage
from inspect_ai.scorer import Score

from hibayes_midas.extractors import error_extractor, limit_extractor, scaffold_extractor


def _log(token_limit=100_000, working_limit=None, steps=("react",)):
    return EvalLog(
        status="success",
        eval=EvalSpec(
            created="2026-12-18T00:00:00+00:00",
            task="t",
            dataset=EvalDataset(name="d"),
            model="prov/m",
            config=EvalConfig(token_limit=token_limit, working_limit=working_limit),
        ),
        plan=EvalPlan(steps=[EvalPlanStep(solver=s) for s in steps]),
    )


def _sample(tokens=None, limit=None, error=None, working=10.0, usage_total=True):
    usage = {}
    if tokens is not None:
        usage = {
            "m": ModelUsage(total_tokens=tokens)
            if usage_total
            else ModelUsage(input_tokens=tokens - 10, output_tokens=10)
        }
    return EvalSample(
        id="x/1",
        epoch=1,
        input="q",
        target="a",
        scores={"s": Score(value="I")},
        model_usage=usage,
        working_time=working,
        total_time=working + 1,
        limit=limit,
        error=error,
    )


def test_explicit_limit_is_recorded():
    row = limit_extractor()(_sample(tokens=100_000, limit=EvalSampleLimit(type="token", limit=100_000)), _log())
    assert row["hit_limit"] and row["limit_type"] == "token" and row["limit_value"] == 100_000
    assert not row["limit_inferred"] and row["total_tokens"] == 100_000
    assert row["token_limit"] == 100_000


def test_no_limit_by_default_even_when_near():
    row = limit_extractor()(_sample(tokens=99_500), _log())
    assert not row["hit_limit"] and row["limit_type"] == "none" and math.isnan(row["limit_value"])


def test_near_limit_inference_is_opt_in():
    row = limit_extractor(near_limit_fraction=0.98)(_sample(tokens=99_500), _log())
    assert row["hit_limit"] and row["limit_inferred"] and row["limit_type"] == "token"
    row = limit_extractor(near_limit_fraction=0.98)(_sample(tokens=50_000, working=99.0), _log(working_limit=100))
    assert row["hit_limit"] and row["limit_type"] == "working"


def test_tokens_from_input_plus_output():
    row = limit_extractor()(_sample(tokens=1_000, usage_total=False), _log())
    assert row["total_tokens"] == 1_000


def test_missing_usage_is_nan():
    assert math.isnan(limit_extractor()(_sample(), _log())["total_tokens"])


def test_error_extractor():
    err = EvalError(message="container died " * 40, traceback="", traceback_ansi="")
    row = error_extractor(include_message=True, max_message_chars=50)(_sample(error=err), _log())
    assert error_extractor()(_sample(error=err), _log())["error_message"] == ""
    assert row["has_error"] and len(row["error_message"]) == 50 and row["error_retries"] == 0
    assert error_extractor()(_sample(), _log())["has_error"] is False


def test_scaffold_extractor():
    assert scaffold_extractor()(_sample(), _log(steps=("plan", "react")))["scaffold"] == "plan,react"
    assert scaffold_extractor()(_sample(), _log(steps=()))["scaffold"] == "unspecified"
