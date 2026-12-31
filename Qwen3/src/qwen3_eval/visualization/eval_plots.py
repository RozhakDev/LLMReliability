"""Membuat grafik akurasi, slot posisi, kappa, dan validitas."""

import logging
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from qwen3_eval.metrics.artifacts import EvaluationArtifacts
from qwen3_eval.metrics.statistics import compute_proportion_ci_errors
from qwen3_eval.visualization.common import annotate_bars, export_panels, plot_bars


def _extract_prompt_pair_counts(df_metrics: pd.DataFrame, df_pos_bias: pd.DataFrame) -> List[int]:
    """Mengambil jumlah pasangan AB-BA tiap variasi prompt."""
    pair_map: Dict[str, int] = {}
    if not df_pos_bias.empty and {"Scope", "Pairs"}.issubset(set(df_pos_bias.columns)):
        pair_map = {str(scope): int(pairs) for scope, pairs in zip(df_pos_bias["Scope"], df_pos_bias["Pairs"])}
    return [pair_map.get(str(prompt), 0) for prompt in df_metrics["Prompt"]]


def _draw_accuracy_panel(ax: plt.Axes, df_valid: pd.DataFrame, prompts: List[str]) -> None:
    """Menggambar batang akurasi model beserta 95% CI."""
    acc_s = (
        df_valid.assign(ok=(df_valid["logical_decision"] == df_valid["logical_human"]) * 100)
        .groupby("prompt_id")["ok"]
        .agg(["mean", "count"])
        .reindex(prompts)
        .fillna(0)
    )
    acc_err = compute_proportion_ci_errors(acc_s["mean"].tolist(), acc_s["count"].astype(int).tolist())
    plot_bars(
        ax,
        prompts,
        acc_s["mean"].tolist(),
        "Blues_d",
        "A. Model Accuracy against Human Preference (Pooled AB & BA)",
        "Prompt Strategy",
        "Accuracy (%)",
        yerr=acc_err,
    )
    ax.axhline(50.0, color="gray", ls="--", lw=1.5, zorder=1, label="Chance Baseline (50%)")
    ax.legend(loc="upper right")


def _draw_slot_selection_panel(ax: plt.Axes, df_valid: pd.DataFrame) -> None:
    """Menggambar proporsi pemilihan slot A dan B per urutan."""
    df_pos = (
        df_valid.groupby(["position", "parsed_decision"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["A", "B"], fill_value=0)
    )
    df_pos = (
        (df_pos.div(df_pos.sum(axis=1).replace(0, float("nan")), axis=0) * 100)
        .fillna(0)
        .reset_index()
        .melt(id_vars="position", var_name="Slot", value_name="Pct")
    )
    df_pos["Slot"] = df_pos["Slot"].map({"A": "Position A (1st)", "B": "Position B (2nd)"})
    if not df_pos.empty:
        sns.barplot(
            data=df_pos,
            x="Slot",
            y="Pct",
            hue="position",
            ax=ax,
            palette="Set2",
            edgecolor="black",
            alpha=0.85,
        )
        ax.axhline(50.0, color="gray", ls="--", lw=1.5, zorder=1, label="Ideal Unbiased Split (50%)")
        ax.legend(title="Presentation Order", loc="upper right")
        annotate_bars(ax, fmt="{:.2f}%")
    else:
        ax.text(0.5, 0.5, "No valid predictions", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Displayed Position Slot", ylabel="Selection Proportion (%)", ylim=(0, 100))
    ax.set_title("B. Positional Slot Selection Distribution (Pooled P1-P3)", fontweight="bold", pad=10)


def _draw_parsing_donut_panel(ax: plt.Axes, valid_count: int, invalid_count: int) -> None:
    """Menggambar donut chart rasio output valid vs invalid."""
    total = valid_count + invalid_count
    v_pct = (valid_count / total) * 100.0 if total > 0 else 0.0
    i_pct = (invalid_count / total) * 100.0 if total > 0 else 0.0
    if total > 0:
        ax.pie(
            [valid_count, invalid_count] if invalid_count > 0 else [valid_count],
            colors=["#27ae60", "#e74c3c"] if invalid_count > 0 else ["#27ae60"],
            startangle=90,
            wedgeprops=dict(width=0.4, edgecolor="white", lw=2),
        )
    ax.text(0, 0, f"{v_pct:.2f}%\nValid\n(N={total:,})", ha="center", va="center", fontweight="bold", fontsize=11.5)
    ax.set_title("A. Decision Format Parsing Success Ratio", fontweight="bold", pad=10)
    ax.legend(
        handles=[
            Patch(facecolor="#27ae60", label=f"Valid (A/B): {valid_count:,} ({v_pct:.2f}%)"),
            Patch(facecolor="#e74c3c", label=f"Invalid: {invalid_count:,} ({i_pct:.2f}%)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
        fontsize=9,
    )


def _draw_domain_accuracy_panel(ax: plt.Axes, df_valid: pd.DataFrame, df_dom: pd.DataFrame) -> None:
    """Menggambar batang akurasi horizontal lintas domain."""
    mean_acc = float(df_valid["is_correct"].mean()) if not df_valid.empty else 0.0
    if not df_dom.empty:
        bars = ax.barh(
            df_dom["domain"],
            df_dom["accuracy_pct"],
            color=sns.color_palette("viridis", len(df_dom)),
            edgecolor="black",
            alpha=0.85,
        )
        ax.axvline(mean_acc, color="red", ls="--", lw=1.5, zorder=1, label=f"Overall Mean ({mean_acc:.2f}%)")
        ax.legend(loc="lower right", fontsize=9)
        annotate_bars(ax, bars=bars, fmt="{:.2f}%", horizontal=True)
    else:
        ax.text(0.5, 0.5, "No valid predictions", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Accuracy Rate (%)", ylabel="Topical Domain", xlim=(0, 108))
    ax.set_title("B. Evaluator Accuracy across Domains (Pooled AB & BA)", fontweight="bold", pad=10)


def plot_accuracy_and_slots(
    artifacts: EvaluationArtifacts,
    prompts: List[str],
    logger: logging.Logger,
    dpi: int,
    show_inline: bool,
) -> None:
    """Mengekspor panel akurasi model dan distribusi slot.

    Args:
        artifacts (EvaluationArtifacts): Artefak hasil evaluasi.
        prompts (List[str]): Urutan ID prompt yang diplot.
        logger (logging.Logger): Logger untuk mencatat ekspor.
        dpi (int): Resolusi gambar PNG.
        show_inline (bool): Tampilkan grafik setelah ekspor.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    _draw_accuracy_panel(axes[0], artifacts.df_valid, prompts)
    _draw_slot_selection_panel(axes[1], artifacts.df_valid)
    export_panels(
        fig,
        axes,
        ["plot_model_accuracy", "plot_slot_selection_distribution"],
        artifacts.results_dir,
        logger,
        dpi,
        show_inline,
    )


def plot_positional_and_kappa(
    artifacts: EvaluationArtifacts,
    logger: logging.Logger,
    dpi: int,
    show_inline: bool,
) -> None:
    """Mengekspor panel konsistensi, flip rate, dan Cohen's kappa.

    Args:
        artifacts (EvaluationArtifacts): Artefak hasil evaluasi.
        logger (logging.Logger): Logger untuk mencatat ekspor.
        dpi (int): Resolusi gambar PNG.
        show_inline (bool): Tampilkan grafik setelah ekspor.
    """
    df_m = artifacts.df_metrics_table
    if df_m.empty:
        logger.warning("plot_skip | figure=positional_and_kappa | reason=empty_metrics")
        return
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.6))
    ci = df_m["Kappa 95% CI"].str.strip("[]").str.split(",", expand=True).astype(float)
    k_vals = df_m["Cohen Kappa"].astype(float)
    k_err = [(k_vals - ci[0]).clip(lower=0).tolist(), (ci[1] - k_vals).clip(lower=0).tolist()]
    pair_counts = _extract_prompt_pair_counts(df_m, artifacts.df_positional_bias)
    cons_err = compute_proportion_ci_errors(df_m["Position Consistency (%)"].tolist(), pair_counts)
    flip_err = compute_proportion_ci_errors(df_m["Preference Flip Rate (%)"].tolist(), pair_counts)

    plot_bars(
        axes[0],
        df_m["Prompt"].tolist(),
        df_m["Position Consistency (%)"].tolist(),
        "Blues_d",
        "A. Position Consistency (Higher is Better, 95% CI)",
        "Prompt Strategy",
        "Position Consistency (%)",
        yerr=cons_err,
    )
    plot_bars(
        axes[1],
        df_m["Prompt"].tolist(),
        df_m["Preference Flip Rate (%)"].tolist(),
        "Reds_d",
        "B. Preference Flip Rate (Lower is Better, 95% CI)",
        "Prompt Strategy",
        "Preference Flip Rate (%)",
        yerr=flip_err,
    )
    plot_bars(
        axes[2],
        df_m["Prompt"].tolist(),
        k_vals.tolist(),
        "Greens_d",
        "C. Cohen's Kappa Agreement (Pooled AB & BA)",
        "Prompt Strategy",
        "Cohen's Kappa Coefficient",
        ylim=(0.0, 1.15),
        yerr=k_err,
        fmt="{:.3f}",
    )
    axes[2].axhline(0.40, color="darkgreen", ls=":", lw=1.5, zorder=1, label="Moderate Agreement (0.40)")
    axes[2].axhline(0.60, color="navy", ls="--", lw=1.2, zorder=1, label="Substantial Agreement (0.60)")
    axes[2].legend(loc="upper right", fontsize=9)
    export_panels(
        fig,
        axes,
        ["plot_positional_consistency", "plot_positional_flip_rate", "plot_cohen_kappa"],
        artifacts.results_dir,
        logger,
        dpi,
        show_inline,
    )


def plot_parsing_and_domains(
    artifacts: EvaluationArtifacts,
    logger: logging.Logger,
    dpi: int,
    show_inline: bool,
) -> None:
    """Mengekspor panel rasio parsing dan akurasi per domain.

    Args:
        artifacts (EvaluationArtifacts): Artefak hasil evaluasi.
        logger (logging.Logger): Logger untuk mencatat ekspor.
        dpi (int): Resolusi gambar PNG.
        show_inline (bool): Tampilkan grafik setelah ekspor.
    """
    df_dom = artifacts.df_domain_accuracy.sort_values("accuracy_pct", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})
    _draw_parsing_donut_panel(axes[0], len(artifacts.df_valid), artifacts.invalid_count)
    _draw_domain_accuracy_panel(axes[1], artifacts.df_valid, df_dom)
    export_panels(
        fig,
        axes,
        ["plot_parsing_success_ratio", "plot_domain_accuracy"],
        artifacts.results_dir,
        logger,
        dpi,
        show_inline,
    )
