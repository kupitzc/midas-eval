import pandas as pd

from midas_eval.design import audit_entity_item_graph


def test_number_and_text_entities_stay_distinct():
    # Merging 1 and "1" would bridge t1 and t2 into one component.
    df = pd.DataFrame({"model": [1, 1, "1", "1"], "task_id": ["t1", "t1", "t2", "t2"]})
    audit = audit_entity_item_graph(df)
    assert audit.n_entities == 2
    assert audit.n_components == 2
    assert not audit.is_connected
    assert set(audit.entity_to_component) == {"1", "'1'"}


def test_plain_string_levels_unchanged():
    df = pd.DataFrame({"model": ["a", "a", "b"], "task_id": ["t1", "t2", "t2"]})
    audit = audit_entity_item_graph(df)
    assert audit.is_connected
    assert set(audit.entity_to_component) == {"a", "b"}
