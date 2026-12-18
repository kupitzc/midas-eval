import numpy as np
import pandas as pd
import pytest
from hibayes.analysis_state import AnalysisState

from hibayes_midas.processors import (
    audit_design_connectedness,
    classify_run_outcome,
    drop_run_outcomes,
    extract_censored_compute_features,
    extract_time_to_event_features,
    prepare_time_to_event,
)


def _runs():
    return pd.DataFrame(
        {
            "model": ["a", "a", "a", "b", "b", "b"],
            "task": ["t1", "t2", "t3", "t1", "t2", "t3"],
            "score": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "hit_limit": [False, True, False, False, False, True],
            "has_error": [False, False, False, True, False, False],
            "total_tokens": [1_000.0, 90_000.0, 5_000.0, np.nan, 2_000.0, 80_000.0],
            "limit_value": [np.nan, 100_000.0, np.nan, np.nan, np.nan, 100_000.0],
        }
    )


def _state(df=None):
    return AnalysisState(data=_runs() if df is None else df)


def test_classify_precedence():
    s = classify_run_outcome()(_state())
    assert list(s.processed_data["run_outcome"].astype(str)) == [
        "success", "limit", "early_failure", "error", "success", "limit"
    ]


def test_prepare_requires_errors_dropped():
    s = classify_run_outcome()(_state())
    with pytest.raises(ValueError, match="drop_run_outcomes"):
        prepare_time_to_event()(s)


@pytest.mark.parametrize(
    "mode, n_rows, censored, give_up",
    [
        ("competing", 5, [0, 1, 1, 0, 1], [0, 0, 1, 0, 0]),
        ("censor", 5, [0, 1, 1, 0, 1], [0, 0, 0, 0, 0]),
        ("drop", 4, [0, 1, 0, 1], [0, 0, 0, 0]),
    ],
)
def test_prepare_modes(mode, n_rows, censored, give_up):
    s = drop_run_outcomes()(classify_run_outcome()(_state()))
    s = prepare_time_to_event(early_failure=mode)(s)
    df = s.processed_data
    assert len(df) == n_rows
    assert list(df["success_censored"]) == censored
    assert list(df["give_up_event"]) == give_up
    # limit stops censored at the limit value, not the (smaller) recorded use
    assert df.loc[df.run_outcome == "limit", "event_time"].tolist() == [100_000.0, 100_000.0]


def test_time_features_have_log_frame():
    s = drop_run_outcomes()(classify_run_outcome()(_state()))
    s = extract_time_to_event_features()(prepare_time_to_event()(s))
    f = s.features
    assert f["obs"].shape == (5,) and f["censored"].dtype == np.int32
    assert f["log_time_center"] == pytest.approx(np.median(np.log(s.processed_data["event_time"])))
    assert f["log_time_scale"] > 0


def test_time_features_reject_bad_times():
    s = classify_run_outcome()(_state())
    s.processed_data["event_time"] = s.processed_data["total_tokens"]
    s.processed_data["success_censored"] = 0
    with pytest.raises(ValueError, match="finite and positive"):
        extract_time_to_event_features()(s)


def test_censored_compute_features_mask():
    s = extract_censored_compute_features()(_state())
    f = s.features
    assert list(np.asarray(f["compute_mask"])) == [True, True, True, False, True, True]
    assert list(np.asarray(f["compute_censored"])) == [0, 1, 0, 0, 0, 1]
    assert float(f["compute_obs"][1]) == 100_000.0


def _disconnected():
    return pd.DataFrame(
        {"model": ["a", "a", "b", "c", "c"], "task": ["t1", "t2", "t1", "t9", "t9"], "score": [1, 0, 1, 1, 0]}
    )


def test_audit_raise_and_table():
    s = _state(_disconnected())
    with pytest.raises(ValueError, match="disconnected"):
        audit_design_connectedness(on_disconnected="raise")(s)


def test_audit_warn_keeps_rows_and_records_table():
    s = audit_design_connectedness()(_state(_disconnected()))
    assert len(s.processed_data) == 5
    table = s.communicate["design_connectedness"]
    assert table.loc[0, "components"] == 2 and not table.loc[0, "connected"]
    assert "design_components_model_x_task" in s.communicate


def test_audit_keep_largest():
    s = audit_design_connectedness(on_disconnected="keep_largest")(_state(_disconnected()))
    assert set(s.processed_data["model"]) == {"a", "b"}
