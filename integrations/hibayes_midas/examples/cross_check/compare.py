"""Line up HiBayES and midas-eval per-model estimates from the cross-check.

    python compare.py HIBAYES_OUT MIDAS_OUT

Agreement criteria are fixed here, before any real-log run:
  * ability: Spearman rank correlation of posterior means >= 0.9, and the
    centred posterior means differ by less than 0.25 logits for every model;
  * censoring: report, per model, how much the joint model's median compute
    moves relative to the naive median of finished runs (no pass/fail; this is
    the effect the cross-check exists to show).
"""

from __future__ import annotations

import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def hibayes_abilities(out: Path, tag: str = "crossed") -> pd.DataFrame:
    path = next((out / "models").glob(f"*_{tag}")) / "inference_data.nc"
    post = az.from_netcdf(path).posterior["model_effects"]
    mean = post.mean(("chain", "draw"))
    centred = mean - mean.mean()
    return pd.DataFrame({"model": [str(m) for m in post["model"].values], "hibayes_ability": centred.values})


def hibayes_compute_levels(out: Path, tag: str = "joint") -> pd.DataFrame:
    path = next((out / "models").glob(f"*_{tag}")) / "inference_data.nc"
    post = az.from_netcdf(path).posterior["median_compute"]
    log_level = np.log(post).mean(("chain", "draw"))
    return pd.DataFrame(
        {"model": [str(m) for m in post["model"].values], "hibayes_log_compute": (log_level - log_level.mean()).values}
    )


def main() -> None:
    hb_out, me_out = Path(sys.argv[1]), Path(sys.argv[2])
    hb = hibayes_abilities(hb_out)
    me = pd.read_csv(me_out / "midas_eval_models.csv")
    me["midas_ability"] = me["ability_mean"] - me["ability_mean"].mean()
    t = hb.merge(me[["model", "midas_ability"]], on="model")
    t["diff"] = t["hibayes_ability"] - t["midas_ability"]
    rho = spearmanr(t["hibayes_ability"], t["midas_ability"]).statistic
    print(t.round(3).to_string(index=False))
    ok = rho >= 0.9 and np.all(np.abs(t["diff"]) < 0.25)
    print(f"Spearman rho = {rho:.3f}; max |diff| = {np.abs(t['diff']).max():.3f} logits -> {'AGREE' if ok else 'DISAGREE'}")

    if "compute_level_mean" in me:
        c = hibayes_compute_levels(hb_out).merge(me[["model", "compute_level_mean"]], on="model")
        c["midas_log_compute"] = c["compute_level_mean"] - c["compute_level_mean"].mean()
        c["diff"] = c["hibayes_log_compute"] - c["midas_log_compute"]
        print("\nPer-model compute level (centred natural-log units; report only):")
        print(c.drop(columns="compute_level_mean").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
