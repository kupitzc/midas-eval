"""Synthetic agentic Inspect logs with known truth: successes, limit stops, give-ups, errors.

Writes real ``.eval`` files with ``inspect_ai.log.write_eval_log`` so the whole
HiBayES pipeline (load -> process -> model -> check -> communicate) can run
offline, and parameter recovery can be tested against the truth returned.

Generative story (one run = one model on one task, one epoch):
  log T_success = log(base) + speed[model] + length[task] + sigma_s * e1
  log T_give_up = log(base) + give_up_bias + quit[model] + sigma_g * e2
  outcome = success      if T_success < min(T_give_up, limit)   (tokens = T_success)
            early_failure if T_give_up < min(T_success, limit)   (tokens = T_give_up)
            limit         otherwise                              (tokens = limit)
  A small share of runs are replaced by infrastructure errors.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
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
    write_eval_log,
)
from inspect_ai.model import ModelUsage
from inspect_ai.scorer import Score


@dataclass
class SyntheticTruth:
    models: list[str]
    tasks: list[str]
    families: list[str]
    scaffolds: list[str]
    design: dict[str, list[str]]  # scaffold -> models run on it
    base_tokens: float
    token_limit: float
    speed: list[float]  # per model, natural-log scale
    length: list[float]  # per task
    quit: list[float]  # per model
    give_up_bias: float
    sigma_s: float
    sigma_g: float
    error_rate: float
    epochs: int
    seed: int
    files: list[str] = field(default_factory=list)

    def p_success_by_budget(
        self,
        budget: float,
        *,
        competing: bool = True,
        task_length: float | None = None,
        over_tasks: bool = False,
        n_mc: int = 200_000,
        seed: int = 0,
    ) -> list[float]:
        """Monte Carlo truth per model.

        ``over_tasks=True`` averages success over every drawn task with equal
        weight, matching the models' ``p_success_by_budget``. Otherwise it is
        success at one task length: ``task_length`` defaults to the *sample
        mean* of the drawn task lengths, matching
        ``p_success_by_budget_at_average_task``.
        ``competing=True`` gives the cumulative incidence P(T_s <= B, T_s < T_g);
        ``competing=False`` gives the net P(T_s <= B), which is what a model that
        censors early stops estimates.
        """
        if over_tasks:
            per_task = [
                self.p_success_by_budget(budget, competing=competing, task_length=L, n_mc=n_mc // 10 or 1, seed=seed + k)
                for k, L in enumerate(self.length)
            ]
            return [float(v) for v in np.mean(np.asarray(per_task), axis=0)]
        rng = np.random.default_rng(seed)
        length = float(np.mean(self.length)) if task_length is None else task_length
        out = []
        for m in range(len(self.models)):
            ts = np.exp(
                np.log(self.base_tokens) + self.speed[m] + length + self.sigma_s * rng.standard_normal(n_mc)
            )
            if not competing:
                out.append(float(np.mean(ts <= budget)))
                continue
            tg = np.exp(
                np.log(self.base_tokens) + self.give_up_bias + self.quit[m] + self.sigma_g * rng.standard_normal(n_mc)
            )
            out.append(float(np.mean((ts <= budget) & (ts < tg))))
        return out


def make_synthetic_logs(
    out_dir: str | Path,
    *,
    n_models: int = 6,
    n_tasks: int = 30,
    n_families: int = 5,
    epochs: int = 2,
    base_tokens: float = 60_000.0,
    token_limit: float = 150_000.0,
    sigma_s: float = 0.6,
    sigma_g: float = 0.5,
    give_up_bias: float = 0.6,
    error_rate: float = 0.02,
    disconnected: bool = False,
    seed: int = 7,
    also_json: bool = False,
) -> SyntheticTruth:
    """Write one ``.eval`` per (model, scaffold) run set into ``out_dir``; return the truth.

    Scaffolds ``react`` and ``triframe``: by default the first two-thirds of
    models run ``react`` and the last two-thirds run ``triframe``, overlapping
    in the middle third (connected). ``disconnected=True`` removes the overlap,
    and gives each scaffold its own half of the tasks, so model x task splits
    into two components. ``also_json`` writes a ``.json`` copy of every log to ``<out_dir>_json``
    (for readers without zstd support, e.g. Python < 3.14 ``zipfile``).
    """
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    models = [f"synthetic/agent-{chr(97 + i)}" for i in range(n_models)]
    families = [f"fam{j}" for j in range(n_families)]
    tasks = [f"{families[t % n_families]}/task{t:02d}" for t in range(n_tasks)]
    speed = rng.normal(0, 0.5, n_models)
    length = rng.normal(0, 0.6, n_tasks)
    quit_ = rng.normal(0, 0.4, n_models)

    third = max(n_models // 3, 1)
    if disconnected:
        half = n_models // 2
        design = {"react": models[:half], "triframe": models[half:]}
        task_sets = {"react": tasks[: n_tasks // 2], "triframe": tasks[n_tasks // 2 :]}
    else:
        design = {"react": models[: n_models - third], "triframe": models[third:]}
        task_sets = {"react": tasks, "triframe": tasks}

    truth = SyntheticTruth(
        models=models,
        tasks=tasks,
        families=families,
        scaffolds=list(design),
        design=design,
        base_tokens=base_tokens,
        token_limit=token_limit,
        speed=speed.tolist(),
        length=length.tolist(),
        quit=quit_.tolist(),
        give_up_bias=give_up_bias,
        sigma_s=sigma_s,
        sigma_g=sigma_g,
        error_rate=error_rate,
        epochs=epochs,
        seed=seed,
    )
    created = datetime(2026, 12, 18, tzinfo=UTC).isoformat()

    for scaffold, run_models in design.items():
        for model in run_models:
            m = models.index(model)
            samples = []
            for task in task_sets[scaffold]:
                t = tasks.index(task)
                for epoch in range(1, epochs + 1):
                    ts = np.exp(np.log(base_tokens) + speed[m] + length[t] + sigma_s * rng.standard_normal())
                    tg = np.exp(np.log(base_tokens) + give_up_bias + quit_[m] + sigma_g * rng.standard_normal())
                    limit = None
                    if ts < min(tg, token_limit):
                        value, tokens = "C", ts
                    elif tg < min(ts, token_limit):
                        value, tokens = "I", tg
                    else:
                        value, tokens = "I", token_limit
                        limit = EvalSampleLimit(type="token", limit=int(token_limit))
                    error = None
                    if rng.random() < error_rate:
                        value, limit = "I", None
                        error = EvalError(message="sandbox container exited", traceback="", traceback_ansi="")
                    tokens = round(tokens)
                    samples.append(
                        EvalSample(
                            id=task,
                            epoch=epoch,
                            input=f"Solve {task}",
                            target="pass",
                            scores={"accuracy": Score(value=value)},
                            model_usage={
                                model: ModelUsage(
                                    input_tokens=int(tokens * 0.8),
                                    output_tokens=tokens - int(tokens * 0.8),
                                    total_tokens=tokens,
                                )
                            },
                            working_time=float(tokens) / 500.0,
                            total_time=float(tokens) / 450.0,
                            limit=limit,
                            error=error,
                            metadata={"task_family": task.split("/")[0]},
                        )
                    )
            log = EvalLog(
                status="success",
                eval=EvalSpec(
                    created=created,
                    task="synthetic_agentic",
                    dataset=EvalDataset(name="synthetic_agentic", samples=len(task_sets[scaffold])),
                    model=model,
                    config=EvalConfig(token_limit=int(token_limit), epochs=epochs),
                ),
                plan=EvalPlan(name=scaffold, steps=[EvalPlanStep(solver=scaffold)]),
                samples=samples,
            )
            path = out / f"{model.split('/')[-1]}_{scaffold}.eval"
            write_eval_log(log, str(path))
            truth.files.append(str(path))
            if also_json:  # separate folder, so a loader pointed at out_dir never sees duplicates
                json_dir = out.parent / f"{out.name}_json"
                json_dir.mkdir(exist_ok=True)
                write_eval_log(log, str(json_dir / f"{path.stem}.json"), format="json")

    (out / "truth.json").write_text(json.dumps(asdict(truth), indent=2))
    return truth
