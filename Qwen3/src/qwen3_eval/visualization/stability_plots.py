"""Membuat heatmap kontingensi posisi dan stabilitas prompt."""

import logging
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from qwen3_eval.metrics.artifacts import EvaluationArtifacts
from qwen3_eval.metrics.contingency import (
    build_paired_positional_frame,
    compute_position_consistency,
)
from qwen3_eval.metrics.statistics import (
    compute_prompt_stability_rates,
    compute_proportion_ci_errors,
)
from qwen3_eval.visualization.common import export_panels, plot_bars

_PERCENT_YLIM_PADDED = (0.0, 106.0)
_PERCENT_YTICKS = [0, 20, 40, 60, 80, 100]


def plot_positional_heatmaps(
    artifacts: EvaluationArtifacts,
    prompts: List[str],
    logger: logging.Logger,
    dpi: int,
    show_inline: bool,
) -> None:
    """Mengekspor heatmap matriks kontingensi AB-BA per prompt.

    Args:
        artifacts (EvaluationArtifacts): Artefak hasil evaluasi.
        prompts (List[str]): Daftar ID prompt yang digambar.
        logger (logging.Logger): Logger untuk mencatat ekspor.
        dpi (int): Resolusi gambar PNG.
        show_inline (bool): Tampilkan grafik setelah ekspor.
    """
    if not prompts:
        logger.warning("plot_skip | figure=positional_heatmaps | reason=empty_prompts")
        return
    fig, axes = plt.subplots(1, len(prompts), figsize=(16.5, 4.6))
    for ax, p_id in zip(np.atleast_1d(axes), prompts):
        sub = artifacts.df_valid[artifacts.df_valid["prompt_id"] == p_id]
        paired = build_paired_positional_frame(sub)
        ct = pd.crosstab(paired["AB"], paired["BA"]).reindex(index=[1, 2], columns=[1, 2], fill_value=0)
        ct.index = ct.columns = ["Resp. 1", "Resp. 2"]
        n_pair = max(len(paired), 1)
        annot = [[f"{v}\n({v / n_pair * 100:.2f}%)" for v in row] for row in ct.to_numpy()]
        cons = compute_position_consistency(paired)
        sns.heatmap(
            ct,
            annot=annot,
            fmt="",
            cmap="Blues",
            ax=ax,
            cbar=False,
            square=True,
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            linewidths=1,
            linecolor="gray",
        )
        ax.set(xlabel="Choice in BA Order (Reversed)", ylabel="Choice in AB Order (Standard)")
        ax.set_title(f"{p_id}: Positional Matrix (Consistent: {cons:.2f}%)", fontweight="bold", pad=10)
        ax.tick_params(axis="y", rotation=0)
    export_panels(
        fig,
        axes,
        [f"plot_positional_heatmap_{p.lower()}" for p in prompts],
        artifacts.results_dir,
        logger,
        dpi,
        show_inline,
    )


def plot_prompt_stability(
    artifacts: EvaluationArtifacts,
    prompts: List[str],
    logger: logging.Logger,
    dpi: int,
    show_inline: bool,
) -> None:
    """Mengekspor grafik konsistensi dan flip rate lintas prompt.

    Grafik menampilkan perbandingan 3-way dan berpasangan pada
    urutan posisi utama beserta error bar 95% CI.

    Args:
        artifacts (EvaluationArtifacts): Artefak hasil evaluasi.
        prompts (List[str]): Daftar ID prompt yang dibandingkan.
        logger (logging.Logger): Logger untuk mencatat ekspor.
        dpi (int): Resolusi gambar PNG.
        show_inline (bool): Tampilkan grafik setelah ekspor.
    """
    df_stab = artifacts.df_prompt_stab
    entries = compute_prompt_stability_rates(df_stab, prompts)
    if not entries:
        return
    labels = [short_label for short_label, _, _ in entries]
    cons_rates = [cons_pct for _, _, cons_pct in entries]
    flip_rates = [100.0 - c for c in cons_rates]
    counts = [len(df_stab)] * len(entries)
    cons_err = compute_proportion_ci_errors(cons_rates, counts)
    flip_err = compute_proportion_ci_errors(flip_rates, counts)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    plot_bars(
        axes[0],
        labels,
        cons_rates,
        "Blues_d",
        "A. Prompt Consistency (AB Order, 95% CI)",
        "Prompt Comparison",
        "Prompt Consistency (%)",
        ylim=_PERCENT_YLIM_PADDED,
        yerr=cons_err,
    )
    axes[0].set_yticks(_PERCENT_YTICKS)
    plot_bars(
        axes[1],
        labels,
        flip_rates,
        "Reds_d",
        "B. Prompt Flip Rate (AB Order, 95% CI)",
        "Prompt Comparison",
        "Prompt Flip Rate (%)",
        ylim=_PERCENT_YLIM_PADDED,
        yerr=flip_err,
    )
    axes[1].set_yticks(_PERCENT_YTICKS)
    export_panels(
        fig,
        axes,
        ["plot_prompt_consistency", "plot_prompt_flip_rate"],
        artifacts.results_dir,
        logger,
        dpi,
        show_inline,
    )
