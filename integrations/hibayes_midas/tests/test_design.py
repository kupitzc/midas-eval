import numpy as np
import pandas as pd

from hibayes_midas.design import audit_codes, audit_pair, largest_component_mask


def test_connected_grid():
    rep = audit_codes(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]), "model", "task")
    assert rep.is_connected and rep.n_components == 1
    assert rep.n_cells_observed == 4


def test_two_components_and_sizes():
    # models 0,1 only on tasks 0,1; models 2,3 only on tasks 2,3
    r = np.array([0, 1, 0, 1, 2, 3, 2, 3])
    c = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    rep = audit_codes(r, c, "model", "task")
    assert not rep.is_connected and rep.n_components == 2
    assert sorted(rep.component_sizes) == [(2, 2), (2, 2)]
    assert "cannot separate cross-component differences" in rep.message()
    assert "pooling assumptions and priors" in rep.message()


def test_bridge_model_connects():
    r = np.array([0, 1, 1, 2])
    c = np.array([0, 0, 1, 1])  # model 1 bridges task 0 and task 1
    assert audit_codes(r, c, "model", "task").is_connected


def test_unobserved_levels_are_not_components():
    rep = audit_codes(np.array([0, 0]), np.array([0, 1]), "model", "task", n_rows=3, n_cols=2)
    assert rep.n_components == 1
    assert rep.row_component["1"] == -1 and rep.row_component["2"] == -1


def test_audit_pair_and_largest_component():
    df = pd.DataFrame(
        {
            "model": ["a", "a", "b", "c", "c", "c"],
            "task": ["t1", "t2", "t1", "t9", "t9", "t8"],
        }
    )
    rep = audit_pair(df, "model", "task")
    assert rep.n_components == 2
    mask = largest_component_mask(df, rep)
    # component {c: t8, t9} has 3 rows, {a, b: t1, t2} has 3 rows -> tie broken deterministically
    assert mask.sum() == 3
    assert set(df.loc[mask, "model"]) in ({"c"}, {"a", "b"})


def test_audit_pair_keeps_number_and_text_apart():
    df = pd.DataFrame({"model": [1, "1"], "task": ["t1", "t2"]})
    rep = audit_pair(df, "model", "task")
    assert rep.n_rows == 2 and rep.n_components == 2
    assert set(rep.row_component) == {"1", "'1'"}


def test_largest_component_mask_matches_raw_levels():
    from hibayes_midas.design import largest_component_mask

    df = pd.DataFrame({"model": [1, 1, 1, "1"], "task": ["t1", "t2", "t1", "t3"]})
    rep = audit_pair(df, "model", "task")
    assert largest_component_mask(df, rep).tolist() == [True, True, True, False]
