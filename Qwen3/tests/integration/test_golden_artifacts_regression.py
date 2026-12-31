"""Menguji regresi metrik dan berkas terhadap artefak final."""

import logging
import shutil
from pathlib import Path

import pandas as pd
import pytest

from qwen3_eval.config import ExperimentConfig, ExperimentPaths, load_model_spec
from qwen3_eval.metrics.reliability import evaluate_model

pytestmark = [pytest.mark.integration, pytest.mark.golden, pytest.mark.statsmodels]


def test_golden_metrics_tables_and_figures_match_frozen_artifacts(
    artifacts_dir: Path,
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    test_logger: logging.Logger,
) -> None:
    """Memastikan hasil evaluasi ulang identik dengan artefak."""
    frozen_results = artifacts_dir / "results"
    frozen_jsonl = frozen_results / qwen3_config.artifacts.output_jsonl
    frozen_eval_pq = artifacts_dir / "data" / "processed" / qwen3_config.dataset.eval_filename

    assert frozen_jsonl.is_file(), f"Missing frozen JSONL: {frozen_jsonl}"
    assert frozen_eval_pq.is_file(), f"Missing frozen Silver parquet: {frozen_eval_pq}"

    copied_jsonl = qwen3_paths.results_dir / qwen3_config.artifacts.output_jsonl
    shutil.copy2(frozen_jsonl, copied_jsonl)
    df_eval = pd.read_parquet(frozen_eval_pq)
    spec = load_model_spec(qwen3_config.model_config_path)

    artifacts = evaluate_model(
        spec=spec,
        paths=qwen3_paths,
        logger=test_logger,
        df_eval=df_eval,
        config=qwen3_config,
    )

    assert len(artifacts.df_all) == 3114
    assert len(artifacts.df_valid) == 3114
    assert artifacts.invalid_count == 0
    assert artifacts.position_consistency == pytest.approx(67.0520, abs=0.01)
    assert artifacts.position_flip == pytest.approx(32.9480, abs=0.01)
    assert artifacts.first_pos_rate == pytest.approx(65.7675, abs=0.01)
    assert artifacts.mcnemar_stat == pytest.approx(468.0312, abs=0.001)
    assert artifacts.prompt_consistency_3way == pytest.approx(84.2004, abs=0.01)

    art = qwen3_config.artifacts
    csv_names = (
        art.metrics_summary_csv,
        art.order_comparison_csv,
        art.positional_bias_csv,
        art.domain_accuracy_csv,
        art.prompt_stability_csv,
        art.verbosity_analysis_csv,
        art.flip_cases_csv,
        art.executive_summary_csv,
    )
    for csv_name in csv_names:
        actual = pd.read_csv(qwen3_paths.results_dir / csv_name)
        expected = pd.read_csv(frozen_results / csv_name)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    df_pos = pd.read_csv(frozen_results / art.positional_bias_csv)
    overall_pos = df_pos[df_pos["Scope"] == "Overall"].iloc[0]
    assert int(overall_pos["Slot-A Bias (b)"]) == 502
    assert int(overall_pos["Slot-B Bias (c)"]) == 11

    expected_plots = (
        "plot_dataset_domain_distribution",
        "plot_dataset_preference_balance",
        "plot_model_accuracy",
        "plot_slot_selection_distribution",
        "plot_positional_consistency",
        "plot_positional_flip_rate",
        "plot_cohen_kappa",
        "plot_parsing_success_ratio",
        "plot_domain_accuracy",
        "plot_positional_heatmap_p1",
        "plot_positional_heatmap_p2",
        "plot_positional_heatmap_p3",
        "plot_prompt_consistency",
        "plot_prompt_flip_rate",
    )
    for stem in expected_plots:
        assert (frozen_results / f"{stem}.png").is_file()
        pdf_path = frozen_results / f"{stem}.pdf"
        assert pdf_path.is_file()
        raw_pdf = pdf_path.read_bytes()
        assert raw_pdf.startswith(b"%PDF-")
        assert b"/FontFile2" in raw_pdf
        assert b"/Subtype /Type3" not in raw_pdf
