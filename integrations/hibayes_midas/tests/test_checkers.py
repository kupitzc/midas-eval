import jax.numpy as jnp
from hibayes.analysis_state import ModelAnalysisState
from hibayes.model.model_config import ModelConfig

from hibayes_midas.checkers import design_connectedness
from hibayes_midas.models import crossed_irt_binomial


def _state(model_idx, task_idx):
    feats = {
        "obs": jnp.ones(len(model_idx)),
        "model_index": jnp.asarray(model_idx),
        "task_index": jnp.asarray(task_idx),
        "num_model": max(model_idx) + 1,
        "num_task": max(task_idx) + 1,
    }
    return ModelAnalysisState(
        model=crossed_irt_binomial(), model_config=ModelConfig.from_dict({}), features=feats
    )


def test_passes_when_connected():
    s, out = design_connectedness()(_state([0, 0, 1], [0, 1, 1]))
    assert out == "pass" and s.diagnostics["design_components_model_x_task"] == 1


def test_fails_when_disconnected():
    s, out = design_connectedness()(_state([0, 1, 2, 3], [0, 0, 1, 1]))
    assert out == "fail" and s.diagnostics["design_components_model_x_task"] == 2


def test_na_without_index_features():
    _, out = design_connectedness(pairs=[["model", "scaffold"]])(_state([0, 1], [0, 1]))
    assert out == "NA"
