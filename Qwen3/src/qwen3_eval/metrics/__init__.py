"""Menyediakan parsing output, metrik reliabilitas, dan audit.

Modul yang memakai ``statsmodels`` baru diimpor saat dibutuhkan agar
parser, tabel kontingensi, dan inspeksi tidak ikut memuatnya.
"""

from typing import Any, Dict

from qwen3_eval.metrics.artifacts import EvaluationArtifacts
from qwen3_eval.metrics.contingency import (
    PositionalContingency,
    build_paired_positional_frame,
    compute_first_position_rate,
    compute_position_consistency,
    summarize_positional_contingency,
)
from qwen3_eval.metrics.inspection import (
    build_parsed_predictions_preview,
    build_positional_bias_diagnostics,
)
from qwen3_eval.metrics.parser import load_and_parse_results, parse_decision
from qwen3_eval.utils.lazy import resolve_lazy_export

_LAZY_EXPORTS: Dict[str, str] = {
    "AgreementSummary": "qwen3_eval.metrics.statistics",
    "compute_domain_reliability_table": "qwen3_eval.metrics.breakdowns",
    "compute_order_comparison_table": "qwen3_eval.metrics.breakdowns",
    "compute_positional_bias_by_prompt": "qwen3_eval.metrics.breakdowns",
    "compute_prompt_stability_rates": "qwen3_eval.metrics.statistics",
    "compute_proportion_ci": "qwen3_eval.metrics.statistics",
    "compute_proportion_ci_errors": "qwen3_eval.metrics.statistics",
    "compute_verbosity_analysis_table": "qwen3_eval.metrics.qualitative",
    "evaluate_model": "qwen3_eval.metrics.reliability",
    "extract_flip_case_examples": "qwen3_eval.metrics.qualitative",
}


def __getattr__(name: str) -> Any:
    """Memuat komponen statistik dan evaluasi secara lazy."""
    return resolve_lazy_export(__name__, name, _LAZY_EXPORTS)


__all__ = [
    "AgreementSummary",
    "EvaluationArtifacts",
    "PositionalContingency",
    "build_paired_positional_frame",
    "build_parsed_predictions_preview",
    "build_positional_bias_diagnostics",
    "compute_domain_reliability_table",
    "compute_first_position_rate",
    "compute_order_comparison_table",
    "compute_position_consistency",
    "compute_positional_bias_by_prompt",
    "compute_prompt_stability_rates",
    "compute_proportion_ci",
    "compute_proportion_ci_errors",
    "compute_verbosity_analysis_table",
    "evaluate_model",
    "extract_flip_case_examples",
    "load_and_parse_results",
    "parse_decision",
    "summarize_positional_contingency",
]
