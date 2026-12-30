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
            "limit_type": ["none", "token", "none", "none", "none", "token"],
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
    with pytest.warns(UserWarning, match="cannot separate"):
        s = audit_design_connectedness()(_state(_disconnected()))
    assert len(s.processed_data) == 5
    table = s.communicate["design_connectedness"]
    assert table.loc[0, "components"] == 2 and not table.loc[0, "connected"]
    assert "design_components_model_x_task" in s.communicate


def test_audit_keep_largest():
    s = audit_design_connectedness(on_disconnected="keep_largest")(_state(_disconnected()))
    assert set(s.processed_data["model"]) == {"a", "b"}


def test_limit_value_only_used_in_matching_units():
    """A 100,000-token limit must not turn a 12-second run into 100,000 seconds."""
    df = pd.DataFrame(
        {
            "model": ["a", "a"], "task": ["t1", "t2"], "score": [0.0, 0.0],
            "hit_limit": [True, True], "has_error": [False, False],
            "limit_type": ["token", "token"], "limit_value": [100_000.0, 100_000.0],
            "total_time": [12.0, np.nan], "total_tokens": [99_000.0, np.nan],
        }
    )
    s = drop_run_outcomes()(classify_run_outcome()(_state(df)))
    by_time = prepare_time_to_event(time_column="total_time")(s).processed_data
    assert list(by_time["event_time"]) == [12.0]  # missing time stays missing (row dropped)
    s = drop_run_outcomes()(classify_run_outcome()(_state(df)))
    by_tokens = prepare_time_to_event(time_column="total_tokens")(s).processed_data
    assert list(by_tokens["event_time"]) == [100_000.0, 100_000.0]


def test_missing_score_is_not_silently_a_failure():
    df = _runs()
    df.loc[2, "score"] = np.nan
    with pytest.raises(ValueError, match="on_missing_score"):
        classify_run_outcome()(_state(df))
    s = classify_run_outcome(on_missing_score="label")(_state(df.copy()))
    assert s.processed_data["run_outcome"].astype(str)[2] == "missing_score"


def test_keep_largest_rechecks_every_pair():
    # model x task: m3 only on t9 (disconnected). model x scaffold is connected
    # before filtering, but only m3 ran scaffold s2 with anything else...
    df = pd.DataFrame(
        {
            "model": ["m1", "m1", "m2", "m2", "m3", "m2"],
            "task": ["t1", "t2", "t1", "t2", "t9", "t1"],
            "scaffold": ["s1", "s1", "s1", "s1", "s2", "s3"],
        }
    )
    df.loc[len(df)] = ["m3", "t9", "s3"]  # s3 links m2 and m3 in model x scaffold
    s = audit_design_connectedness(
        pairs=[["model", "scaffold"], ["model", "task"]], on_disconnected="keep_largest"
    )(_state(df))
    out = s.processed_data
    from hibayes_midas.design import audit_pair

    assert audit_pair(out, "model", "task").is_connected
    assert audit_pair(out, "model", "scaffold").is_connected
    assert "m3" not in set(out["model"])


def test_audit_warn_uses_logger_warning_when_display_given():
    class _Logger:
        def __init__(self):
            self.warnings, self.infos = [], []

        def warning(self, msg):
            self.warnings.append(msg)

        def info(self, msg):
            self.infos.append(msg)

    class _Display:
        logger = _Logger()

    display = _Display()
    audit_design_connectedness()(_state(_disconnected()), display)
    assert any("cannot separate" in m for m in display.logger.warnings)


def test_audit_keeps_number_and_text_levels_apart():
    # 1 and "1" are different models; merging them would bridge t1 and t2.
    df = pd.DataFrame({"model": [1, 1, "1", "1"], "task": ["t1", "t1", "t2", "t2"]})
    s = _state(df)
    with pytest.raises(ValueError, match="disconnected"):
        audit_design_connectedness(on_disconnected="raise")(s)


def test_audit_checks_training_rows_only():
    # The only bridge between the a/t1 and b/t2 blocks is a held-out row.
    df = pd.DataFrame(
        {
            "model": ["a", "a", "b", "b", "a"],
            "task": ["t1", "t1", "t2", "t2", "t2"],
            "is_test": [False, False, False, False, True],
        }
    )
    audit_design_connectedness(on_disconnected="raise")(_state(df))  # connected with the test row
    with pytest.raises(ValueError, match="disconnected"):
        audit_design_connectedness(on_disconnected="raise", test="is_test")(_state(df))


def test_keep_largest_with_test_drops_held_out_rows_outside_component():
    df = pd.DataFrame(
        {
            "model": ["a", "a", "a", "b", "c", "a", "c"],
            "task": ["t1", "t2", "t1", "t2", "t9", "t2", "t9"],
            "is_test": [False, False, False, False, False, True, True],
        }
    )
    s = audit_design_connectedness(on_disconnected="keep_largest", test="is_test")(_state(df))
    out = s.processed_data
    assert set(out["model"]) == {"a", "b"}
    assert out["is_test"].sum() == 1  # a/t2 held-out row kept, c/t9 dropped


def test_audit_missing_test_column_raises():
    with pytest.raises(ValueError, match="test column"):
        audit_design_connectedness(test="nope")(_state(_disconnected()))


def test_audit_rejects_bad_pairs():
    with pytest.raises(ValueError, match="two different column names"):
        audit_design_connectedness(pairs=[["model", "model"]])
    with pytest.raises(ValueError, match="two different column names"):
        audit_design_connectedness(pairs=[["model"]])
