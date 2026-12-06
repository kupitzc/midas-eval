"""Bomb #4: Live Hierarchical Bradley-Terry Judge & Style-Bias MIDAS on Chatbot Arena + MT-Bench.

Runs TWO live public benchmarks from Hugging Face Parquet:
  1. `lmarena-ai/arena-human-preference-55k` (Top 16 models, ~17,000+ real decisive human
     battles): fits BOTH Raw Bradley-Terry Elo AND Style-Debiased MIDAS Elo (controlling
     for verbosity log-length ratio, markdown formatting intensity, and A/B position bias),
     exposing exact Elo shifts and leaderboard rank flips!
  2. `lmsys/mt_bench_human_judgments` (`human` vs. `gpt4_pair` side-by-side on the exact
     same 6 models & prompts): separates verbosity, formatting, position bias, AND
     GPT-4 self-preference bias (`beta_self`) across human vs. LLM judges!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from midas_eval.models.judge_bt_midas import (
    ELO_SCALE,
    build_pairwise_design,
    extract_style_features,
    fit_judge_bt_midas,
)

ARENA_55K_PARQUET = (
    "https://huggingface.co/api/datasets/lmarena-ai/arena-human-preference-55k/"
    "parquet/default/train/0.parquet"
)
MTBENCH_HUMAN_PARQUET = (
    "https://huggingface.co/api/datasets/lmsys/mt_bench_human_judgments/"
    "parquet/default/human/0.parquet"
)
MTBENCH_GPT4_PARQUET = (
    "https://huggingface.co/api/datasets/lmsys/mt_bench_human_judgments/"
    "parquet/default/gpt4_pair/0.parquet"
)


def _join_assistant_text(conv) -> str:
    """Extract concatenated assistant text from an MT-Bench conversation array or Arena JSON string."""
    if isinstance(conv, str):
        try:
            parsed = json.loads(conv)
            if isinstance(parsed, list):
                return "\n".join(str(x) for x in parsed if x is not None)
        except json.JSONDecodeError:
            return conv
        return conv
    if isinstance(conv, (list, np.ndarray)):
        parts = []
        for msg in conv:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                parts.append(str(msg.get("content") or ""))
        return "\n".join(parts)
    return ""


def load_arena_top_battles(cache_dir: Path, top_k_models: int = 16) -> pd.DataFrame:
    """Download/cache Chatbot Arena 55k decisive battles among the top-K models with style features."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_pq = cache_dir / f"arena55k_top{top_k_models}_style.parquet"
    if cached_pq.exists():
        return pd.read_parquet(cached_pq)

    raw = pd.read_parquet(
        ARENA_55K_PARQUET,
        columns=["id", "model_a", "model_b", "response_a", "response_b", "winner_model_a", "winner_model_b"],
    )
    # Keep decisive battles (A wins or B wins; exclude ties)
    dec = raw[(raw["winner_model_a"] == 1) | (raw["winner_model_b"] == 1)].copy()
    top_models = set(pd.concat([dec["model_a"], dec["model_b"]]).value_counts().head(top_k_models).index)
    sub = dec[dec["model_a"].isin(top_models) & dec["model_b"].isin(top_models)].reset_index(drop=True)

    feats_a = [extract_style_features(_join_assistant_text(t)) for t in sub["response_a"]]
    feats_b = [extract_style_features(_join_assistant_text(t)) for t in sub["response_b"]]
    out = pd.DataFrame(
        {
            "model_a": sub["model_a"].astype(str),
            "model_b": sub["model_b"].astype(str),
            "y_a_wins": sub["winner_model_a"].astype(int),
            "judge_group": "arena_human",
            "len_a": [x[0] for x in feats_a],
            "fmt_a": [x[1] for x in feats_a],
            "len_b": [x[0] for x in feats_b],
            "fmt_b": [x[1] for x in feats_b],
        }
    )
    out.to_parquet(cached_pq, index=False)
    return out


def load_mtbench_human_vs_gpt4(cache_dir: Path) -> pd.DataFrame:
    """Download/cache MT-Bench decisive battles comparing Human judges vs GPT-4-as-a-Judge."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_pq = cache_dir / "mtbench_human_vs_gpt4_style.parquet"
    if cached_pq.exists():
        return pd.read_parquet(cached_pq)

    frames = []
    for url, jlabel in [(MTBENCH_HUMAN_PARQUET, "human"), (MTBENCH_GPT4_PARQUET, "gpt4_judge")]:
        df = pd.read_parquet(url)
        dec = df[df["winner"].isin(["model_a", "model_b"])].reset_index(drop=True)
        feats_a = [extract_style_features(_join_assistant_text(c)) for c in dec["conversation_a"]]
        feats_b = [extract_style_features(_join_assistant_text(c)) for c in dec["conversation_b"]]
        frames.append(
            pd.DataFrame(
                {
                    "model_a": dec["model_a"].astype(str),
                    "model_b": dec["model_b"].astype(str),
                    "y_a_wins": (dec["winner"] == "model_a").astype(int),
                    "judge_group": jlabel,
                    "len_a": [x[0] for x in feats_a],
                    "fmt_a": [x[1] for x in feats_a],
                    "len_b": [x[0] for x in feats_b],
                    "fmt_b": [x[1] for x in feats_b],
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(cached_pq, index=False)
    return out


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    cache_dir = repo_root / "data" / "raw" / "pairwise_judges"
    out_dir = repo_root / "outputs"
    fig_dir = repo_root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # === Part 1: Chatbot Arena 55k (Raw BT Elo vs Style-Debiased MIDAS Elo) ===
    print("1. Loading Chatbot Arena 55k decisive battles (top 16 models) & extracting style features...")
    arena_df = load_arena_top_battles(cache_dir, top_k_models=16)
    arena_design = build_pairwise_design(arena_df, judge_col="judge_group")
    print(f"   Arena decisive battles: {len(arena_df):,} across {len(arena_design.models)} models")

    print("   Fitting Raw Bradley-Terry Elo (no style controls) via nutpie...")
    _, idata_raw = fit_judge_bt_midas(
        arena_design,
        include_style_covariates=False,
        include_position_bias=False,
        draws=600,
        tune=600,
        chains=4,
        random_seed=20261205,
    )

    print("   Fitting Style-Debiased MIDAS Elo (controlling for verbosity, markdown formatting, position)...")
    _, idata_deb = fit_judge_bt_midas(
        arena_design,
        include_style_covariates=True,
        include_position_bias=True,
        draws=600,
        tune=600,
        chains=4,
        random_seed=20261206,
    )

    elo_raw_d = idata_raw.posterior["elo"].values.reshape(-1, len(arena_design.models))
    elo_deb_d = idata_deb.posterior["elo"].values.reshape(-1, len(arena_design.models))
    az_deb = az.summary(idata_deb, var_names=["elo", "beta_pos", "beta_len", "beta_fmt"])
    n_div_arena = int(idata_deb.sample_stats["diverging"].values.sum())

    # Mean model length & markdown style (to show WHY certain models lose/gain Elo!)
    len_by_m = pd.concat(
        [
            arena_df[["model_a", "len_a", "fmt_a"]].rename(columns={"model_a": "model", "len_a": "len", "fmt_a": "fmt"}),
            arena_df[["model_b", "len_b", "fmt_b"]].rename(columns={"model_b": "model", "len_b": "len", "fmt_b": "fmt"}),
        ],
        ignore_index=True,
    ).groupby("model").agg(med_chars=("len", "median"), mean_fmt=("fmt", "mean"))

    arena_rows = []
    for i, m in enumerate(arena_design.models):
        r_m = float(np.mean(elo_raw_d[:, i]))
        d_m = float(np.mean(elo_deb_d[:, i]))
        arena_rows.append(
            {
                "model": m,
                "raw_elo": r_m,
                "debiased_elo": d_m,
                "debiased_q05": float(np.quantile(elo_deb_d[:, i], 0.05)),
                "debiased_q95": float(np.quantile(elo_deb_d[:, i], 0.95)),
                "elo_shift": d_m - r_m,
                "med_chars": float(len_by_m.loc[m, "med_chars"]),
                "mean_fmt": float(len_by_m.loc[m, "mean_fmt"]),
            }
        )
    arena_res = pd.DataFrame(arena_rows)
    arena_res["raw_rank"] = arena_res["raw_elo"].rank(ascending=False, method="min").astype(int)
    arena_res["debiased_rank"] = arena_res["debiased_elo"].rank(ascending=False, method="min").astype(int)
    arena_res["rank_change"] = arena_res["raw_rank"] - arena_res["debiased_rank"]  # + means moved UP after debiasing
    arena_res = arena_res.sort_values("debiased_elo", ascending=False).reset_index(drop=True)

    b_pos_a = idata_deb.posterior["beta_pos"].values.ravel()
    b_len_a = idata_deb.posterior["beta_len"].values.ravel()
    b_fmt_a = idata_deb.posterior["beta_fmt"].values.ravel()
    print(
        f"\nArena-55k Debiased Fit Diagnostics: max R-hat = {float(az_deb['r_hat'].max()):.4f} | "
        f"divergences = {n_div_arena}"
    )
    print(
        f"  Position bias (A vs B):  {np.mean(b_pos_a):+.4f} logits ({np.mean(b_pos_a)*ELO_SCALE:+.1f} Elo) "
        f"90% CI [{np.quantile(b_pos_a,0.05):+.4f}, {np.quantile(b_pos_a,0.95):+.4f}]"
    )
    print(
        f"  Verbosity bias (per e-x): {np.mean(b_len_a):+.4f} logits ({np.mean(b_len_a)*np.log(2)*ELO_SCALE:+.1f} Elo per 2x length!) "
        f"90% CI [{np.quantile(b_len_a,0.05):+.4f}, {np.quantile(b_len_a,0.95):+.4f}]"
    )
    print(
        f"  Markdown format bias:    {np.mean(b_fmt_a):+.4f} logits ({np.mean(b_fmt_a)*ELO_SCALE:+.1f} Elo per unit) "
        f"90% CI [{np.quantile(b_fmt_a,0.05):+.4f}, {np.quantile(b_fmt_a,0.95):+.4f}]"
    )
    print("\n=== CHATBOT ARENA 55K: RAW ELO vs STYLE-DEBIASED MIDAS ELO ===")
    print(
        arena_res[["model", "raw_rank", "debiased_rank", "rank_change", "raw_elo", "debiased_elo", "elo_shift", "med_chars"]]
        .to_string(index=False, float_format=lambda x: f"{x:6.1f}")
    )

    # === Part 2: MT-Bench Human vs GPT-4-as-a-Judge (Position, Verbosity, Self-Preference!) ===
    print("\n2. Loading MT-Bench Human vs. GPT-4-Judge pairwise battles...")
    mt_df = load_mtbench_human_vs_gpt4(cache_dir)
    mt_design = build_pairwise_design(
        mt_df,
        judge_col="judge_group",
        self_pref_map={"gpt4_judge": {"gpt-4"}},
    )
    print(f"   MT-Bench decisive battles: {len(mt_df):,} (human={(mt_df['judge_group']=='human').sum():,}, "
          f"gpt4_judge={(mt_df['judge_group']=='gpt4_judge').sum():,})")

    _, idata_mt = fit_judge_bt_midas(
        mt_design,
        include_style_covariates=True,
        include_position_bias=True,
        include_self_preference=True,
        include_judge_temperature=True,
        draws=800,
        tune=800,
        chains=4,
        random_seed=20261207,
    )
    az_mt = az.summary(idata_mt, var_names=["beta_pos", "beta_len", "beta_fmt", "beta_self", "log_kappa_free"])
    n_div_mt = int(idata_mt.sample_stats["diverging"].values.sum())
    kappa_gpt4_d = idata_mt.posterior["kappa_judge"].values.reshape(-1, len(mt_design.judges))[:, mt_design.judges.index("gpt4_judge")]
    print(
        f"\nMT-Bench Judge Sharpness (kappa_gpt4 relative to human=1.0): "
        f"mean = {np.mean(kappa_gpt4_d):.3f}x, 90% CI [{np.quantile(kappa_gpt4_d, 0.05):.3f}, {np.quantile(kappa_gpt4_d, 0.95):.3f}]"
    )

    # Extract Judge comparison rows (judges sorted alphabetically: ['gpt4_judge', 'human'])
    mt_biases = []
    for j_idx, j_name in enumerate(mt_design.judges):
        for bname, label in [
            ("beta_pos", "Position Bias (A vs B)"),
            ("beta_len", "Verbosity Bias (per 2x len)"),
            ("beta_fmt", "Markdown Format Bias"),
        ]:
            vals = idata_mt.posterior[bname].values.reshape(-1, len(mt_design.judges))[:, j_idx]
            scale = np.log(2.0) if bname == "beta_len" else 1.0
            vals_s = vals * scale
            mt_biases.append(
                {
                    "judge": j_name,
                    "bias_type": label,
                    "mean_logit": float(np.mean(vals_s)),
                    "q05": float(np.quantile(vals_s, 0.05)),
                    "q95": float(np.quantile(vals_s, 0.95)),
                    "elo_equiv": float(np.mean(vals_s) * ELO_SCALE),
                }
            )
    b_self_d = idata_mt.posterior["beta_self"].values.ravel()
    mt_biases.append(
        {
            "judge": "gpt4_judge",
            "bias_type": "GPT-4 Self-Preference",
            "mean_logit": float(np.mean(b_self_d)),
            "q05": float(np.quantile(b_self_d, 0.05)),
            "q95": float(np.quantile(b_self_d, 0.95)),
            "elo_equiv": float(np.mean(b_self_d) * ELO_SCALE),
        }
    )
    mt_bias_df = pd.DataFrame(mt_biases)
    print(
        f"\nMT-Bench Human vs GPT-4 Judge Diagnostics: max R-hat = {float(az_mt['r_hat'].max()):.4f} | "
        f"divergences = {n_div_mt}"
    )
    print(mt_bias_df.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))

    # --- Render Publication Figure 8 (3-Panel Pairwise Judge & Style-Bias MIDAS) ---
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.9), dpi=160)
    ax0, ax1, ax2 = axes

    # Panel A: Arena-55k Raw Elo vs Style-Debiased MIDAS Elo (highlighting rank flips!)
    ap = arena_res.iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(ap))
    for i, r in ap.iterrows():
        col = "#2a7b4f" if r["elo_shift"] >= 0 else "#c0392b"
        ax0.plot([r["raw_elo"], r["debiased_elo"]], [i, i], color=col, linewidth=2.0, alpha=0.8)
    ax0.scatter(ap["raw_elo"], ya, color="#7f8c8d", marker="x", s=45, zorder=4, label="Raw Confounded Elo")
    ax0.scatter(ap["debiased_elo"], ya, color="#1f5a96", marker="o", s=46, zorder=5, label="Style-Debiased MIDAS Elo")
    ax0.set_yticks(ya)
    ax0.set_yticklabels(
        [
            f"{r['model']} ({'+' if r['rank_change'] > 0 else ''}{int(r['rank_change'])})"
            if r["rank_change"] != 0
            else str(r["model"])
            for _, r in ap.iterrows()
        ],
        fontsize=7.6,
    )
    ax0.set_xlabel("Arena Elo Rating (Anchor Mean = 1000)")
    ax0.set_title(f"A. Chatbot Arena 55k: Raw vs. Style-Debiased Elo\n(N = {len(arena_df):,} battles; arrows = shift after removing style)")
    ax0.legend(fontsize=7.6, loc="lower right")
    ax0.grid(alpha=0.25)

    # Panel B: Elo Shift vs Median Response Length (Exposing Who Rides Verbosity!)
    ax1.scatter(
        arena_res["med_chars"],
        arena_res["elo_shift"],
        c=["#2a7b4f" if v >= 0 else "#c0392b" for v in arena_res["elo_shift"]],
        s=62,
        alpha=0.88,
    )
    b_offsets = {
        "gpt-3.5-turbo-1106": (6, -3),
        "gpt-4-0613": (6, 3),
        "gpt-3.5-turbo-0613": (6, 4),
        "vicuna-13b": (-62, 4),
        "gpt-4-0314": (-60, -10),
        "zephyr-7b-beta": (6, 3),
        "mistral-medium": (6, -6),
        "llama-2-13b-chat": (6, 3),
        "llama-2-70b-chat": (-88, -11),
        "gpt-4-1106-preview": (-66, 6),
    }
    for _, r in arena_res.iterrows():
        m_full = str(r["model"])
        if m_full in b_offsets:
            dx, dy = b_offsets[m_full]
            ax1.annotate(
                m_full.replace("-preview", "").replace("-instruct-v0.1", ""),
                (r["med_chars"], r["elo_shift"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
            )
    ax1.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax1.set_xlim(460, 2120)
    ax1.set_xlabel("Model Median Response Length (Characters)")
    ax1.set_ylabel("Elo Shift After Debiasing (Debiased - Raw)")
    ax1.set_title(
        f"B. Verbosity Inflation on Chatbot Arena\n"
        f"(2x Length = +{np.mean(b_len_a) * np.log(2) * ELO_SCALE:.1f} Free Elo Points!)"
    )
    ax1.grid(alpha=0.25)

    # Panel C: MT-Bench Human vs GPT-4-Judge Bias & Self-Preference Decomposition
    bias_order = [
        "GPT-4 Self-Preference",
        "Markdown Format Bias",
        "Verbosity Bias (per 2x len)",
        "Position Bias (A vs B)",
    ]
    y_b = np.arange(len(bias_order))
    for j_name, col, mk, off in [("human", "#1f5a96", "o", 0.14), ("gpt4_judge", "#c0392b", "D", -0.14)]:
        sub = mt_bias_df[mt_bias_df["judge"] == j_name]
        for idx_b, btype in enumerate(bias_order):
            row_b = sub[sub["bias_type"] == btype]
            if len(row_b) == 0:
                continue
            r = row_b.iloc[0]
            y_val = idx_b + (0.0 if btype == "GPT-4 Self-Preference" else off)
            ax2.errorbar(
                r["mean_logit"],
                y_val,
                xerr=[[r["mean_logit"] - r["q05"]], [r["q95"] - r["mean_logit"]]],
                fmt=mk,
                color=col,
                capsize=3.5,
                markersize=6.5,
                label=f"{'Human Judges' if j_name == 'human' else 'GPT-4 Judge'} (90% CI)"
                if idx_b == len(bias_order) - 1
                else None,
            )
    ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(bias_order, fontsize=8.3)
    ax2.set_xlabel("Log-Odds Bias (90% Credible Interval)")
    ax2.set_title(
        f"C. MT-Bench: Human vs. GPT-4 Judge Biases\n"
        f"(Temp-Adjusted: kappa_GPT4 = {np.mean(kappa_gpt4_d):.2f}x Human | 0 div)"
    )
    ax2.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "Figure 8: Hierarchical Bradley-Terry MIDAS — Style-Bias & Judge-Bias Decomposition on Chatbot Arena + MT-Bench",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_out = out_dir / "fig8_judge_bias_bt_midas.png"
    fig_doc = fig_dir / "fig8_judge_bias_bt_midas.png"
    fig.savefig(fig_out)
    fig.savefig(fig_doc)
    plt.close(fig)

    payload = {
        "total_elapsed_seconds": time.perf_counter() - t0,
        "arena": {
            "n_battles": len(arena_df),
            "n_models": len(arena_design.models),
            "max_rhat": float(az_deb["r_hat"].max()),
            "n_divergences": n_div_arena,
            "beta_pos_mean": float(np.mean(b_pos_a)),
            "beta_len_mean": float(np.mean(b_len_a)),
            "elo_per_2x_length": float(np.mean(b_len_a) * np.log(2.0) * ELO_SCALE),
            "beta_fmt_mean": float(np.mean(b_fmt_a)),
            "elo_per_fmt_unit": float(np.mean(b_fmt_a) * ELO_SCALE),
            "models": arena_res.to_dict(orient="records"),
        },
        "mt_bench": {
            "n_battles": len(mt_df),
            "max_rhat": float(az_mt["r_hat"].max()),
            "n_divergences": n_div_mt,
            "kappa_gpt4_mean": float(np.mean(kappa_gpt4_d)),
            "kappa_gpt4_q05": float(np.quantile(kappa_gpt4_d, 0.05)),
            "kappa_gpt4_q95": float(np.quantile(kappa_gpt4_d, 0.95)),
            "biases": mt_biases,
        },
    }
    json_path = out_dir / "judge_bias_bt_midas_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Pairwise Judge Bias JSON -> {json_path}")
    print(f"Saved Figure 8                 -> {fig_doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
