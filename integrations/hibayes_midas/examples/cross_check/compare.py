"""Line up HiBayES and midas-eval per-model estimates from the cross-check.

    python compare.py HIBAYES_OUT MIDAS_OUT

Exits 0 on AGREE, 1 on DISAGREE, 2 if the two sides did not fit the same
data (so CI can gate on it).

Before comparing estimates it checks, run by run (model, scaffold, task,
epoch), that both sides saw the same runs with the same raw scores, censor
flags, token counts and censoring points, and that the model sets match one
to one.

Agreement criteria, fixed before any real-log run (descriptive screening,
not a test of equivalence):
  * ability: Spearman rank correlation of centred posterior means >= 0.9,
    and centred posterior means differ by less than 0.25 logits for every
    model;
  * convergence: max r-hat <= 1.01 on the compared quantity on both sides
    (HiBayES ``model_effects``, midas-eval ``theta_centered``). The worst
    r-hat over all parameters is printed beside it, never hidden.
Compute levels are reported alongside, with intervals, without pass/fail.

The two sides use different priors (HiBayES plugin defaults versus
midas-eval defaults), so small differences are expected; the screen is
whether those differences matter for the conclusions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _idata(out: Path, tag: str):
    matches = list((out / "models").glob(f"*_{tag}"))
    if len(matches) != 1:
        raise SystemExit(f"expected one HiBayES model tagged {tag!r} in {out}, found {len(matches)}")
    return az.from_netcdf(matches[0] / "inference_data.nc")


def _summarise(draws, models, prefix: str, transform=None) -> pd.DataFrame:
    x = draws if transform is None else transform(draws)
    x = x - x.mean("model")  # centre within each draw
    flat = x.stack(s=("chain", "draw")).transpose("model", "s").values
    return pd.DataFrame(
        {
            "model": [str(m) for m in models],
            f"{prefix}": flat.mean(1),
            f"{prefix}_q05": np.quantile(flat, 0.05, axis=1),
            f"{prefix}_q95": np.quantile(flat, 0.95, axis=1),
        }
    )


def _one_to_one(a: pd.DataFrame, b: pd.DataFrame, what: str) -> pd.DataFrame:
    for name, df in (("HiBayES", a), ("midas-eval", b)):
        if df["model"].duplicated().any():
            raise SystemExit(f"{what}: duplicate model names on the {name} side")
    if set(a["model"]) != set(b["model"]):
        raise SystemExit(
            f"{what}: model sets differ. HiBayES only: {sorted(set(a['model']) - set(b['model']))}; "
            f"midas-eval only: {sorted(set(b['model']) - set(a['model']))}"
        )
    return a.merge(b, on="model", validate="one_to_one", suffixes=("_hibayes", "_midas"))


def _same_data(hb_out: Path, me_out: Path) -> bool:
    """Row-by-row: same runs (model, scaffold, task, epoch), scores, censor flags and tokens."""
    hb_path, me_path = hb_out / "processed_data.parquet", me_out / "midas_eval_rows.csv"
    if not (hb_path.exists() and me_path.exists()):
        raise SystemExit(f"row files missing: {hb_path} / {me_path}")
    hb = pd.read_parquet(hb_path)
    me = pd.read_csv(me_path)
    keys = ["model", "scaffold", "task", "epoch"]
    h = pd.DataFrame(
        {
            "model": hb["model"].astype(str).str.split("/").str[-1],
            "scaffold": hb["scaffold"].astype(str),
            "task": hb["task"].astype(str),
            "epoch": hb["epoch"].astype(int),
            # raw score: both models here take binary outcomes, so 0.75 is a mismatch, not a 1
            "success": hb["score"].astype(float),
            "censored": hb["hit_limit"].astype(bool),
            "tokens": hb["total_tokens"].astype(float),
            # where the compute likelihood is censored (same rule as extract_censored_compute_features)
            "cap": np.where(
                hb["hit_limit"].astype(bool) & (hb["limit_type"].astype(str) == "token"),
                np.fmax(hb["total_tokens"].astype(float).fillna(0), hb["limit_value"].astype(float)),
                np.where(hb["hit_limit"].astype(bool), hb["total_tokens"].astype(float), np.nan),
            ),
        }
    )
    m = pd.DataFrame(
        {
            "model": me["model"].astype(str).str.split("/").str[-1],
            "scaffold": me["scaffold"].astype(str),
            "task": me["task_id"].astype(str),
            "epoch": me["run_id"].astype(str).str.extract(r"__e(\d+)$")[0].astype(int),
            "success": me["score_binarized"].astype(float),
            "censored": me["is_right_censored"].astype(bool),
            "tokens": me["tokens_count"].astype(float),
            "cap": np.where(me["is_right_censored"].astype(bool), me["compute_cap"].astype(float), np.nan),
        }
    )
    for name, df in (("HiBayES", h), ("midas-eval", m)):
        if df.duplicated(keys).any():
            raise SystemExit(f"duplicate run keys on the {name} side")
    j = h.merge(m, on=keys, how="outer", suffixes=("_hb", "_me"), indicator=True)
    only = j["_merge"] != "both"
    both = j.loc[~only]
    diffs = {
        "runs on one side only": int(only.sum()),
        "score differs": int((both["success_hb"] != both["success_me"]).sum()),
        "censor flag differs": int((both["censored_hb"] != both["censored_me"]).sum()),
        "tokens differ": int((~np.isclose(both["tokens_hb"], both["tokens_me"], rtol=1e-6)).sum()),
        "censoring point differs": int(
            (~np.isclose(both["cap_hb"], both["cap_me"], rtol=1e-6, equal_nan=True)).sum()
        ),
    }
    ok = not any(diffs.values())
    print(
        f"row check: {len(h)} vs {len(m)} runs, {int(h['censored'].sum())} vs {int(m['censored'].sum())} censored; "
        + ", ".join(f"{k}: {v}" for k, v in diffs.items())
        + f" -> {'SAME' if ok else 'DIFFERENT'}"
    )
    return ok


def main() -> int:
    hb_out, me_out = Path(sys.argv[1]), Path(sys.argv[2])
    same = _same_data(hb_out, me_out)

    crossed = _idata(hb_out, "crossed")
    post = crossed.posterior["model_effects"]
    hb = _summarise(post, post["model"].values, "ability")
    me = pd.read_csv(me_out / "midas_eval_models.csv")
    me_c = me[["model", "ability_mean"]].rename(columns={"ability_mean": "ability"})
    me_c["ability"] -= me_c["ability"].mean()
    t = _one_to_one(hb[["model", "ability", "ability_q05", "ability_q95"]], me_c, "ability")
    t["diff"] = t["ability_hibayes"] - t["ability_midas"]
    rho = spearmanr(t["ability_hibayes"], t["ability_midas"]).statistic
    print("\nPer-model ability (centred logits; HiBayES 90% interval shown):")
    print(t.round(3).to_string(index=False))

    hb_all = az.summary(crossed, kind="diagnostics")
    hb_rhat = float(az.summary(crossed, var_names=["model_effects"], kind="diagnostics")["r_hat"].max())
    diag_path = me_out / "midas_eval_diagnostics.csv"
    if not diag_path.exists():
        raise SystemExit("midas_eval_diagnostics.csv missing: rerun run_midas_eval.py")
    md = pd.read_csv(diag_path).set_index("fit").loc["accuracy"]
    me_rhat = float(md["compared_max_r_hat"])
    converged = hb_rhat <= 1.01 and me_rhat <= 1.01
    print(
        f"r-hat on compared abilities: HiBayES {hb_rhat:.3f}, midas-eval {me_rhat:.3f}\n"
        f"worst r-hat, any parameter:  HiBayES {hb_all['r_hat'].max():.3f} ({hb_all['r_hat'].idxmax()}), "
        f"midas-eval {md['max_r_hat']:.3f} ({md['worst_param']})"
    )

    ok = rho >= 0.9 and bool(np.all(np.abs(t["diff"]) < 0.25)) and converged
    print(f"Spearman rho = {rho:.3f}; max |diff| = {np.abs(t['diff']).max():.3f} logits -> {'AGREE' if ok else 'DISAGREE'}")

    if "compute_level_mean" in me:
        joint = _idata(hb_out, "joint").posterior["median_compute"]
        hc = _summarise(joint, joint["model"].values, "log_compute", transform=np.log)
        mc = me[["model", "compute_level_mean"]].rename(columns={"compute_level_mean": "log_compute"})
        mc["log_compute"] -= mc["log_compute"].mean()
        c = _one_to_one(hc, mc, "compute")
        c["diff"] = c["log_compute_hibayes"] - c["log_compute_midas"]
        print("\nPer-model compute level (centred natural-log units; report only):")
        print(c.round(3).to_string(index=False))

    if not same:
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
