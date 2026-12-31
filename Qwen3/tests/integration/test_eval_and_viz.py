"""Menguji integrasi perhitungan metrik, tabel, dan visualisasi."""

import logging
from typing import Callable

import pandas as pd
import pytest

from qwen3_eval.config import ExperimentConfig, ExperimentPaths, load_model_spec
from qwen3_eval.metrics import (
    build_parsed_predictions_preview,
    build_positional_bias_diagnostics,
    compute_domain_reliability_table,
    compute_order_comparison_table,
    compute_positional_bias_by_prompt,
    compute_prompt_stability_rates,
    compute_proportion_ci,
    compute_proportion_ci_errors,
    compute_verbosity_analysis_table,
    extract_flip_case_examples,
)
from qwen3_eval.metrics.contingency import build_paired_positional_frame
from qwen3_eval.metrics.reliability import evaluate_model
from qwen3_eval.metrics.statistics import (
    bootstrap_kappa,
    compute_first_position_rate,
    compute_positional_metrics,
)
from qwen3_eval.visualization import generate_evaluation_plots

pytestmark = [
    pytest.mark.integration,
    pytest.mark.statsmodels,
    pytest.mark.filterwarnings(
        "ignore:A single label was found in 'y_true' and 'y_pred':UserWarning:sklearn.metrics._classification"
    ),
    pytest.mark.filterwarnings(
        "ignore:invalid value encountered in scalar divide:RuntimeWarning:sklearn.metrics._classification"
    ),
]


def test_bootstrap_kappa_determinism_and_constant_guard() -> None:
    """Memastikan bootstrap kappa deterministik dan mengembalikan nol saat konstan."""
    y_true = [1, 2, 1, 2, 1, 1, 2, 2, 1, 2]
    y_pred = [1, 2, 1, 1, 1, 1, 2, 1, 1, 2]
    assert bootstrap_kappa(y_true, y_pred, n_iterations=200, seed=42) == bootstrap_kappa(
        y_true, y_pred, n_iterations=200, seed=42
    )
    assert bootstrap_kappa([1, 1, 1], [1, 1, 1], n_iterations=20, seed=42) == (0.0, 0.0)


def test_proportion_ci_and_paired_first_position_rate() -> None:
    """Memastikan perhitungan CI Wald dan rasio slot pertama."""
    assert compute_proportion_ci(75.0, 0) == (0.0, 0.0, 0.0)
    lo, hi, margin = compute_proportion_ci(50.0, 100)
    assert pytest.approx(margin, abs=1e-4) == 9.8
    assert pytest.approx(lo, abs=1e-4) == 40.2
    assert pytest.approx(hi, abs=1e-4) == 59.8

    df_valid = pd.DataFrame(
        [
            {"sample_id": 1, "prompt_id": "P1", "position": "AB", "parsed_decision": "A", "logical_decision": 1},
            {"sample_id": 1, "prompt_id": "P1", "position": "BA", "parsed_decision": "A", "logical_decision": 2},
            {"sample_id": 2, "prompt_id": "P1", "position": "AB", "parsed_decision": "B", "logical_decision": 2},
            {"sample_id": 2, "prompt_id": "P1", "position": "BA", "parsed_decision": "B", "logical_decision": 1},
            {"sample_id": 3, "prompt_id": "P1", "position": "AB", "parsed_decision": "A", "logical_decision": 1},
        ]
    )
    df_pos = build_paired_positional_frame(df_valid)
    assert len(df_pos) == 2
    assert compute_first_position_rate(df_pos) == pytest.approx(50.0)

    ci_errs = compute_proportion_ci_errors([73.99, 84.20, 99.5, 50.0], [519, 519, 10, 0])
    assert pytest.approx(ci_errs[0][0], abs=0.02) == 3.77
    assert pytest.approx(ci_errs[1][0], abs=0.02) == 3.77
    assert pytest.approx(ci_errs[0][1], abs=0.02) == 3.14
    assert pytest.approx(ci_errs[1][1], abs=0.02) == 3.14
    assert pytest.approx(ci_errs[1][2], abs=1e-6) == 0.5
    assert ci_errs[0][3] == 0.0 and ci_errs[1][3] == 0.0

    df_stab = pd.DataFrame({"P1": [1, 1, 2, 2], "P2": [1, 2, 2, 2], "P3": [1, 2, 2, 1]})
    rates = compute_prompt_stability_rates(df_stab, ["P1", "P2", "P3"])
    assert len(rates) == 4
    assert rates[0][0] == "P1=P2=P3\n(3-Way)"
    assert pytest.approx(rates[0][2], abs=1e-6) == 50.0
    assert compute_prompt_stability_rates(pd.DataFrame(), ["P1", "P2", "P3"]) == []


def test_positional_metrics_handles_missing_ba_column() -> None:
    """Memastikan data tanpa urutan BA mengembalikan nilai default."""
    df_only_ab = pd.DataFrame(
        [
            {
                "sample_id": 100,
                "prompt_id": "P1",
                "position": "AB",
                "parsed_decision": "A",
                "logical_decision": 1,
                "logical_human": 1,
            },
            {
                "sample_id": 101,
                "prompt_id": "P1",
                "position": "AB",
                "parsed_decision": "A",
                "logical_decision": 1,
                "logical_human": 1,
            },
        ]
    )
    df_pos, _, _, fpr, stat, pval, is_sig = compute_positional_metrics(df_only_ab)
    assert df_pos.empty
    assert fpr == 0.0
    assert stat == 0.0
    assert pval == 1.0
    assert is_sig is False


def _make_pred_row(
    sample_id: int,
    domain: str,
    prompt_id: str,
    position: str,
    parsed: str,
    logical_dec: int,
    logical_hum: int,
) -> dict[str, object]:
    """Membentuk satu baris prediksi sintetis untuk uji tabel."""
    return {
        "sample_id": sample_id,
        "domain": domain,
        "prompt_id": prompt_id,
        "position": position,
        "parsed_decision": parsed,
        "logical_decision": logical_dec,
        "logical_human": logical_hum,
    }


def test_breakdown_tables_cover_order_bias_domain_verbosity_and_flip_cases() -> None:
    """Memastikan seluruh tabel rincian metrik dan flip akurat."""
    df_eval = pd.DataFrame(
        [
            {
                "original_id": 1,
                "domain": "math",
                "input": "Berapa 2 + 2?",
                "response_1": "Empat.",
                "response_2": "Hasil penjumlahan dua ditambah dua adalah empat.",
                "actual_score": "Assistant B",
            },
            {
                "original_id": 2,
                "domain": "logic",
                "input": "Apakah semua kucing hewan?",
                "response_1": "Ya, semua kucing adalah hewan mamalia yang berkembang biak.",
                "response_2": "Ya.",
                "actual_score": "Assistant A",
            },
            {
                "original_id": 3,
                "domain": "math",
                "input": "Hitung 5 x 5.",
                "response_1": "Dua puluh lima.",
                "response_2": "Dua puluh lima.",
                "actual_score": "Assistant A",
            },
        ]
    )
    rows = [
        _make_pred_row(1, "math", "P1", "AB", "A", 1, 2),
        _make_pred_row(1, "math", "P1", "BA", "A", 2, 2),
        _make_pred_row(1, "math", "P2", "AB", "B", 2, 2),
        _make_pred_row(1, "math", "P2", "BA", "A", 2, 2),
        _make_pred_row(1, "math", "P3", "AB", "B", 2, 2),
        _make_pred_row(1, "math", "P3", "BA", "A", 2, 2),
        _make_pred_row(2, "logic", "P1", "AB", "B", 2, 1),
        _make_pred_row(2, "logic", "P1", "BA", "B", 1, 1),
        _make_pred_row(2, "logic", "P2", "AB", "A", 1, 1),
        _make_pred_row(2, "logic", "P2", "BA", "B", 1, 1),
        _make_pred_row(2, "logic", "P3", "AB", "A", 1, 1),
        _make_pred_row(2, "logic", "P3", "BA", "B", 1, 1),
        _make_pred_row(3, "math", "P1", "AB", "A", 1, 1),
        _make_pred_row(3, "math", "P1", "BA", "B", 1, 1),
        _make_pred_row(3, "math", "P2", "AB", "A", 1, 1),
        _make_pred_row(3, "math", "P2", "BA", "B", 1, 1),
        _make_pred_row(3, "math", "P3", "AB", "A", 1, 1),
        _make_pred_row(3, "math", "P3", "BA", "B", 1, 1),
    ]
    df_valid = pd.DataFrame(rows)
    df_pos = build_paired_positional_frame(df_valid)

    order_df = compute_order_comparison_table(df_valid, n_iterations=20, seed=42)
    assert len(order_df) == 9
    assert ("Overall", "AB") in set(zip(order_df["Scope"], order_df["Position"]))
    assert ("Overall", "BA") in set(zip(order_df["Scope"], order_df["Position"]))
    assert ("Overall", "All") in set(zip(order_df["Scope"], order_df["Position"]))

    bias_df = compute_positional_bias_by_prompt(df_valid, df_pos)
    assert bias_df["Scope"].tolist() == ["P1", "P2", "P3", "Overall"]
    p1_row = bias_df[bias_df["Scope"] == "P1"].iloc[0]
    assert int(p1_row["Slot-A Bias (b)"]) == 1
    assert int(p1_row["Slot-B Bias (c)"]) == 1
    assert float(p1_row["Consistent Accuracy (%)"]) == 100.0
    assert float(p1_row["Flipped Accuracy (%)"]) == 50.0

    dom_df = compute_domain_reliability_table(df_valid)
    assert set(dom_df["domain"]) == {"math", "logic"}
    expected_dom_cols = {
        "n_samples",
        "n_evals",
        "accuracy_pct",
        "cohen_kappa",
        "position_consistency_pct",
        "first_pos_rate_pct",
    }
    assert expected_dom_cols.issubset(set(dom_df.columns))

    verb_df = compute_verbosity_analysis_table(df_valid, df_eval=df_eval)
    human_row = verb_df[verb_df["Evaluator"] == "Human Reference"].iloc[0]
    assert int(human_row["Evaluated Records"]) == 2
    assert float(human_row["Longer Selected (%)"]) == 100.0
    assert compute_verbosity_analysis_table(df_valid, df_eval=None).empty

    cases_df = extract_flip_case_examples(df_valid, df_eval=df_eval, max_per_category=2)
    case_types = set(cases_df["case_type"])
    assert "Position Flip (Primacy)" in case_types
    assert "Position Flip (Recency)" in case_types
    assert "Prompt Flip (AB Order)" in case_types


def test_single_model_evaluation_tables_and_all_12_plots(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    write_synthetic_jsonl: Callable[..., None],
    test_logger: logging.Logger,
) -> None:
    """Memastikan evaluasi penuh menyimpan 10 tabel dan 12 plot."""
    df_eval = make_eval_df(12)
    even_mask = df_eval.index % 2 == 0
    df_eval.loc[even_mask, "response_1"] = df_eval.loc[even_mask, "response_1"] + " tambahan panjang"
    df_eval.to_parquet(qwen3_paths.eval_parquet_path, index=False)

    spec = load_model_spec(qwen3_config.model_config_path)
    out_file = qwen3_paths.results_dir / qwen3_config.artifacts.output_jsonl
    write_synthetic_jsonl(out_file, df_eval, seed=100, invalid_every=15, perfect=False)

    artifacts = evaluate_model(spec, qwen3_paths, test_logger, df_eval=df_eval, config=qwen3_config)
    assert artifacts.results_dir == qwen3_paths.results_dir
    assert len(artifacts.df_all) == 72
    assert artifacts.invalid_count == 5
    assert len(artifacts.df_valid) == 67

    assert {
        "Prompt",
        "N",
        "Accuracy (%)",
        "Accuracy 95% CI",
        "Position Consistency (%)",
        "Preference Flip Rate (%)",
        "First-Position Preference Rate (%)",
        "Cohen Kappa",
        "Kappa 95% CI",
        "Kappa Deflation (pp)",
    }.issubset(set(artifacts.df_metrics_table.columns))
    assert not artifacts.df_order_comparison.empty
    assert not artifacts.df_positional_bias.empty
    assert {"AB", "BA"}.issubset(set(artifacts.df_prompt_stability_summary["Position"]))
    assert {
        "Position",
        "Comparison",
        "N",
        "Consistency (%)",
        "Consistency 95% CI",
        "Flip Rate (%)",
        "Flip Rate 95% CI",
    }.issubset(set(artifacts.df_prompt_stability_summary.columns))
    assert not artifacts.df_verbosity_analysis.empty

    preview_df = build_parsed_predictions_preview(artifacts, n_rows=6)
    assert len(preview_df) == 6
    assert {"mapped_choice", "mapped_human", "is_correct"}.issubset(set(preview_df.columns))

    diag_df = build_positional_bias_diagnostics(artifacts, alpha=qwen3_config.evaluation.alpha)
    diag_map = dict(zip(diag_df["Diagnostic Metric"], diag_df["Value"]))
    mcnemar_key = f"McNemar Continuity-Corrected (alpha={qwen3_config.evaluation.alpha})"
    assert f"chi2 = {artifacts.mcnemar_stat:.4f}" in diag_map[mcnemar_key]

    art = qwen3_config.artifacts
    for table_file in (
        art.metrics_summary_csv,
        art.metrics_summary_parquet,
        art.detailed_results_parquet,
        art.order_comparison_csv,
        art.positional_bias_csv,
        art.domain_accuracy_csv,
        art.prompt_stability_csv,
        art.verbosity_analysis_csv,
        art.flip_cases_csv,
        art.executive_summary_csv,
    ):
        assert (artifacts.results_dir / table_file).is_file()

    generate_evaluation_plots(artifacts, test_logger, config=qwen3_config, dpi=72, show_inline=False)
    for name in (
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
    ):
        assert (artifacts.results_dir / f"{name}.png").is_file()
        pdf_path = artifacts.results_dir / f"{name}.pdf"
        assert pdf_path.is_file()
        assert pdf_path.read_bytes().startswith(b"%PDF-")
        assert not (artifacts.results_dir / f"{name}.svg").exists()
