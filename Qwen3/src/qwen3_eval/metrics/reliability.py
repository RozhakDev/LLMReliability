"""Menjalankan alur evaluasi reliabilitas dan ekspor tabel."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from qwen3_eval.config import ExperimentConfig, ExperimentPaths, ModelSpec
from qwen3_eval.config.io_utils import atomic_write_csv, atomic_write_parquet
from qwen3_eval.config.schemas import ArtifactsConfig
from qwen3_eval.metrics.artifacts import EvaluationArtifacts
from qwen3_eval.metrics.breakdowns import (
    compute_domain_reliability_table,
    compute_order_comparison_table,
    compute_positional_bias_by_prompt,
)
from qwen3_eval.metrics.parser import load_and_parse_results
from qwen3_eval.metrics.qualitative import (
    compute_verbosity_analysis_table,
    extract_flip_case_examples,
)
from qwen3_eval.metrics.statistics import (
    AgreementSummary,
    compute_agreement_summary,
    compute_positional_metrics,
    compute_prompt_metrics_table,
    compute_prompt_stability,
    format_ci_interval,
)


@dataclass(frozen=True)
class _ExecutiveKpiContext:
    """Menampung ringkasan metrik pembentuk tabel KPI utama."""

    spec: ModelSpec
    dataset_name: str
    cohort_size: int
    total_count: int
    valid_count: int
    invalid_count: int
    overall_summary: AgreementSummary
    pos_cons: float
    pos_flip: float
    first_pos: float
    cons_acc: Optional[float]
    flip_acc: Optional[float]
    mcnemar_stat: float
    mcnemar_p: float
    is_sig: bool
    alpha: float
    cons_3way: float
    flip_3way: float
    primary_prompt: str
    primary_position: str
    base_summary: Optional[AgreementSummary]


def _format_agreement_value(summary: AgreementSummary) -> str:
    """Memformat ringkasan akurasi, kappa, dan interval 95% CI."""
    acc_ci = format_ci_interval(summary.acc_ci_low, summary.acc_ci_high, decimals=2)
    kappa_ci = format_ci_interval(summary.kappa_ci_low, summary.kappa_ci_high, decimals=3)
    return f"Accuracy = {summary.accuracy:.2f}% {acc_ci} | Kappa = {summary.kappa:.3f} {kappa_ci}"


def _build_executive_kpi(ctx: _ExecutiveKpiContext) -> pd.DataFrame:
    """Menyusun tabel ringkasan indikator utama evaluasi."""
    invalid_pct = (ctx.invalid_count / ctx.total_count * 100.0) if ctx.total_count > 0 else 0.0
    rows: List[Dict[str, str]] = [
        {
            "Metric Category": "Model Evaluator",
            "Specification": f"{ctx.spec.display_name} ({ctx.spec.hf_id})",
            "Value": "16-bit BF16",
        },
        {
            "Metric Category": "Cohort Population",
            "Specification": f"{ctx.dataset_name} Unique Prompts",
            "Value": f"{ctx.cohort_size} samples ({ctx.valid_count:,} valid / {ctx.total_count:,} total)",
        },
        {
            "Metric Category": "Format Validity",
            "Specification": "Invalid Output Rate",
            "Value": f"{ctx.invalid_count:,} / {ctx.total_count:,} ({invalid_pct:.2f}%)",
        },
        {
            "Metric Category": "Overall Agreement",
            "Specification": "All Conditions Pooled (AB + BA)",
            "Value": _format_agreement_value(ctx.overall_summary),
        },
        {
            "Metric Category": "Positional Reliability",
            "Specification": "Position Consistency (AB == BA)",
            "Value": f"{ctx.pos_cons:.2f}%",
        },
        {
            "Metric Category": "Positional Reliability",
            "Specification": "Preference Flip Rate",
            "Value": f"{ctx.pos_flip:.2f}%",
        },
        {
            "Metric Category": "Positional Reliability",
            "Specification": "First-Position Preference Rate",
            "Value": f"{ctx.first_pos:.2f}%",
        },
    ]
    if ctx.cons_acc is not None and ctx.flip_acc is not None:
        rows.append(
            {
                "Metric Category": "Positional Reliability",
                "Specification": "Accuracy (Consistent vs Flipped Pairs)",
                "Value": f"Consistent = {ctx.cons_acc:.2f}% | Flipped = {ctx.flip_acc:.2f}%",
            }
        )
    rows.extend(
        [
            {
                "Metric Category": "Positional Bias Test",
                "Specification": f"McNemar Test (alpha={ctx.alpha})",
                "Value": (
                    f"chi2 = {ctx.mcnemar_stat:.4f} | p = {ctx.mcnemar_p:.2e}"
                    f" ({'Significant' if ctx.is_sig else 'Not Significant'})"
                ),
            },
            {
                "Metric Category": "Prompt Stability",
                "Specification": f"Simultaneous 3-Way Consistency ({ctx.primary_position})",
                "Value": f"{ctx.cons_3way:.2f}%",
            },
            {
                "Metric Category": "Prompt Stability",
                "Specification": f"Simultaneous 3-Way Flip Rate ({ctx.primary_position})",
                "Value": f"{ctx.flip_3way:.2f}%",
            },
        ]
    )
    if ctx.base_summary is not None:
        rows.append(
            {
                "Metric Category": "Baseline Performance",
                "Specification": f"{ctx.primary_prompt}_{ctx.primary_position} Condition",
                "Value": _format_agreement_value(ctx.base_summary),
            }
        )
    return pd.DataFrame(rows)


def _persist_evaluation_tables(
    results_dir: Path,
    art: ArtifactsConfig,
    artifacts: EvaluationArtifacts,
) -> None:
    """Menyimpan seluruh tabel evaluasi ke CSV dan Parquet."""
    csv_exports: Tuple[Tuple[str, pd.DataFrame, bool], ...] = (
        (art.metrics_summary_csv, artifacts.df_metrics_table, False),
        (art.order_comparison_csv, artifacts.df_order_comparison, False),
        (art.positional_bias_csv, artifacts.df_positional_bias, False),
        (art.domain_accuracy_csv, artifacts.df_domain_accuracy, False),
        (art.prompt_stability_csv, artifacts.df_prompt_stability_summary, True),
        (art.verbosity_analysis_csv, artifacts.df_verbosity_analysis, False),
        (art.flip_cases_csv, artifacts.df_flip_cases, False),
        (art.executive_summary_csv, artifacts.df_executive_summary, False),
    )
    for filename, frame, skip_if_empty in csv_exports:
        if skip_if_empty and frame.empty:
            continue
        atomic_write_csv(results_dir / filename, frame)

    atomic_write_parquet(results_dir / art.metrics_summary_parquet, artifacts.df_metrics_table)
    atomic_write_parquet(results_dir / art.detailed_results_parquet, artifacts.df_valid)


def evaluate_model(
    spec: ModelSpec,
    paths: ExperimentPaths,
    logger: logging.Logger,
    df_eval: Optional[pd.DataFrame] = None,
    config: Optional[ExperimentConfig] = None,
) -> EvaluationArtifacts:
    """Menjalankan evaluasi lengkap dan menyimpan tabel hasil.

    Tahapan mencakup parsing JSONL, perhitungan kesepakatan, bias posisi, uji McNemar, stabilitas lintas
    prompt, rincian domain, analisis panjang respons, dan ekstraksi kasus flip.

    Args:
        spec (ModelSpec): Spesifikasi model yang dievaluasi.
        paths (ExperimentPaths): Lokasi direktori hasil.
        logger (logging.Logger): Logger untuk mencatat ringkasan.
        df_eval (Optional[pd.DataFrame]): Dataset evaluasi untuk rekonsiliasi label dan analisis kualitatif.
        config (Optional[ExperimentConfig]): Konfigurasi aktif; memakai ``paths.config`` jika kosong.

    Returns:
        EvaluationArtifacts: Kumpulan lengkap metrik dan tabel hasil evaluasi.
    """
    cfg = config or paths.config
    ev, art = cfg.evaluation, cfg.artifacts
    results_dir = paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    df_all, df_valid, invalid_count = load_and_parse_results(
        results_dir / art.output_jsonl,
        logger=logger,
        df_eval=df_eval,
    )
    df_pos, pos_cons, pos_flip, first_pos, mc_stat, mc_p, is_sig = compute_positional_metrics(
        df_valid,
        alpha=ev.alpha,
    )
    logger.info(
        "pos_metrics | model=%s | cons_pct=%.2f | flip_pct=%.2f | slot_a_pct=%.2f | mcnemar_p=%.5e",
        spec.key,
        pos_cons,
        pos_flip,
        first_pos,
        mc_p,
    )

    df_metrics, base_summary = compute_prompt_metrics_table(
        df_valid,
        df_pos,
        prompts=ev.prompts,
        n_iterations=ev.bootstrap_iterations,
        alpha=ev.alpha,
        seed=ev.random_seed,
    )
    df_order = compute_order_comparison_table(
        df_valid,
        prompts=ev.prompts,
        positions=ev.positions,
        n_iterations=ev.bootstrap_iterations,
        alpha=ev.alpha,
        seed=ev.random_seed,
    )
    df_pos_bias = compute_positional_bias_by_prompt(df_valid, df_pos, prompts=ev.prompts, alpha=ev.alpha)

    df_export = df_valid.copy()
    if df_export.empty:
        df_export["is_correct"] = pd.Series(dtype=int)
    else:
        df_export["is_correct"] = (df_export["logical_decision"] == df_export["logical_human"]).astype(int) * 100
    df_dom = compute_domain_reliability_table(df_export)
    df_stab, df_stab_sum, cons_3, flip_3 = compute_prompt_stability(
        df_valid,
        prompts=ev.prompts,
        positions=ev.positions,
    )
    df_verbosity = compute_verbosity_analysis_table(df_valid, df_eval=df_eval, prompts=ev.prompts)
    df_flip_cases = extract_flip_case_examples(
        df_valid,
        df_eval=df_eval,
        prompts=ev.prompts,
        positions=ev.positions,
    )

    overall_summary = compute_agreement_summary(
        df_valid,
        n_iterations=ev.bootstrap_iterations,
        alpha=ev.alpha,
        seed=ev.random_seed,
    )
    overall_pos_rows = df_pos_bias[df_pos_bias["Scope"] == "Overall"]
    cons_acc = float(overall_pos_rows["Consistent Accuracy (%)"].iloc[0]) if not overall_pos_rows.empty else None
    flip_acc = float(overall_pos_rows["Flipped Accuracy (%)"].iloc[0]) if not overall_pos_rows.empty else None

    kpi_ctx = _ExecutiveKpiContext(
        spec=spec,
        dataset_name=cfg.dataset.hf_id.split("/")[-1],
        cohort_size=len(df_eval) if df_eval is not None else int(df_all["sample_id"].nunique()),
        total_count=len(df_all),
        valid_count=len(df_valid),
        invalid_count=invalid_count,
        overall_summary=overall_summary,
        pos_cons=pos_cons,
        pos_flip=pos_flip,
        first_pos=first_pos,
        cons_acc=cons_acc,
        flip_acc=flip_acc,
        mcnemar_stat=mc_stat,
        mcnemar_p=mc_p,
        is_sig=is_sig,
        alpha=ev.alpha,
        cons_3way=cons_3,
        flip_3way=flip_3,
        primary_prompt=ev.prompts[0],
        primary_position=ev.positions[0],
        base_summary=base_summary,
    )
    df_kpi = _build_executive_kpi(kpi_ctx)

    artifacts = EvaluationArtifacts(
        model_key=spec.key,
        df_all=df_all,
        df_valid=df_export,
        invalid_count=invalid_count,
        df_metrics_table=df_metrics,
        df_order_comparison=df_order,
        df_positional_bias=df_pos_bias,
        df_prompt_stability_summary=df_stab_sum,
        df_executive_summary=df_kpi,
        df_domain_accuracy=df_dom,
        df_verbosity_analysis=df_verbosity,
        df_flip_cases=df_flip_cases,
        df_prompt_stab=df_stab,
        position_consistency=pos_cons,
        position_flip=pos_flip,
        first_pos_rate=first_pos,
        mcnemar_stat=mc_stat,
        mcnemar_pvalue=mc_p,
        is_significant=is_sig,
        prompt_consistency_3way=cons_3,
        prompt_flip_3way=flip_3,
        results_dir=results_dir,
    )
    _persist_evaluation_tables(results_dir, art, artifacts)
    logger.info("eval_tables_saved | model=%s | path=%s", spec.key, results_dir)
    return artifacts
