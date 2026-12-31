"""Menyusun tabel inspeksi dan diagnostik pasca-evaluasi."""

from typing import Dict, List, Optional, Protocol

import pandas as pd

from qwen3_eval.config.settings import load_experiment_config
from qwen3_eval.data.labels import format_logical_response
from qwen3_eval.metrics.contingency import (
    build_paired_positional_frame,
    summarize_positional_contingency,
)


class _ArtifactsProtocol(Protocol):
    """Mendefinisikan antarmuka minimum artefak untuk diagnostik."""

    @property
    def df_all(self) -> pd.DataFrame:
        """Seluruh baris hasil parsing evaluasi."""
        ...

    @property
    def df_valid(self) -> pd.DataFrame:
        """Baris hasil evaluasi yang valid."""
        ...

    @property
    def invalid_count(self) -> int:
        """Jumlah output model yang tidak valid."""
        ...

    @property
    def position_consistency(self) -> float:
        """Persentase konsistensi posisi keseluruhan."""
        ...

    @property
    def position_flip(self) -> float:
        """Persentase perubahan keputusan posisi keseluruhan."""
        ...

    @property
    def first_pos_rate(self) -> float:
        """Persentase pemilihan slot posisi pertama."""
        ...

    @property
    def mcnemar_stat(self) -> float:
        """Nilai statistik uji McNemar."""
        ...

    @property
    def mcnemar_pvalue(self) -> float:
        """Nilai p hasil uji McNemar."""
        ...

    @property
    def is_significant(self) -> bool:
        """Status signifikansi bias posisi."""
        ...


def build_parsed_predictions_preview(
    artifacts: _ArtifactsProtocol,
    n_rows: int = 6,
) -> pd.DataFrame:
    """Menyusun pratinjau hasil parsing prediksi dan label asli.

    Args:
        artifacts (_ArtifactsProtocol): Artefak hasil evaluasi.
        n_rows (int): Jumlah baris pratinjau yang diambil.

    Returns:
        pd.DataFrame: Tabel sampel prediksi terurut dengan kolom pilihan model dan acuan yang mudah dibaca.
    """
    source_df = artifacts.df_valid if not artifacts.df_valid.empty else artifacts.df_all
    if source_df.empty:
        return pd.DataFrame()

    ordered = source_df.sort_values(["sample_id", "prompt_id", "position"]).head(max(n_rows, 1)).copy()
    ordered["mapped_choice"] = ordered["logical_decision"].map(format_logical_response)
    ordered["mapped_human"] = ordered["logical_human"].map(format_logical_response)
    preferred_cols = [
        c
        for c in (
            "sample_id",
            "domain",
            "prompt_id",
            "position",
            "raw_output",
            "parsed_decision",
            "mapped_choice",
            "human_preference",
            "mapped_human",
            "is_correct",
            "output_tokens",
            "runtime_sec",
            "tps",
        )
        if c in ordered.columns
    ]
    return ordered[preferred_cols].reset_index(drop=True)


def _build_runtime_profile_row(df_all: pd.DataFrame) -> Optional[Dict[str, str]]:
    """Menyusun baris ringkasan durasi, latensi, dan TPS."""
    if df_all.empty or not {"runtime_sec", "tps"}.issubset(df_all.columns):
        return None
    rt_series = pd.to_numeric(df_all["runtime_sec"], errors="coerce")
    mean_rt = float(rt_series.mean())
    total_sec = float(rt_series.sum())
    total_min = total_sec / 60.0
    mean_tps = float(pd.to_numeric(df_all["tps"], errors="coerce").mean())
    return {
        "Diagnostic Metric": "Inference Runtime Profile",
        "Value": (
            f"Total = {total_min:.2f} min ({total_sec:,.2f}s) | Mean Latency = {mean_rt:.2f}s"
            f" | Mean TPS = {mean_tps:.2f} tok/s"
        ),
    }


def build_positional_bias_diagnostics(
    artifacts: _ArtifactsProtocol,
    alpha: Optional[float] = None,
) -> pd.DataFrame:
    """Menyusun ringkasan diagnostik validitas dan bias posisi.

    Args:
        artifacts (_ArtifactsProtocol): Artefak hasil evaluasi.
        alpha (Optional[float]): Taraf signifikansi uji yang ditampilkan pada label baris McNemar.

    Returns:
        pd.DataFrame: Tabel metrik diagnostik dan nilainya.
    """
    resolved_alpha = alpha if alpha is not None else load_experiment_config().evaluation.alpha
    total_all = len(artifacts.df_all)
    valid_n = len(artifacts.df_valid)
    invalid_pct = (artifacts.invalid_count / total_all * 100.0) if total_all > 0 else 0.0
    contingency = summarize_positional_contingency(build_paired_positional_frame(artifacts.df_valid))

    conclusion = (
        "Significant Position Bias (p < alpha)"
        if artifacts.is_significant
        else "No Significant Bias (p >= alpha)"
    )

    rows: List[Dict[str, str]] = [
        {
            "Diagnostic Metric": "Format Parsing Validity",
            "Value": (
                f"{valid_n:,} valid / {total_all:,} total"
                f" (invalid={artifacts.invalid_count}, {invalid_pct:.2f}%)"
            ),
        },
        {
            "Diagnostic Metric": "Paired AB-BA Comparisons",
            "Value": (
                f"{contingency.n_pairs:,} pairs"
                f" (Consistent Resp. 1={contingency.consistent_1:,},"
                f" Consistent Resp. 2={contingency.consistent_2:,})"
            ),
        },
        {
            "Diagnostic Metric": "Discordant Pairs (Position Flip)",
            "Value": (
                f"Slot-A Bias b (AB=1, BA=2): {contingency.slot_a_bias_b:,}"
                f" | Slot-B Bias c (AB=2, BA=1): {contingency.slot_b_bias_c:,}"
            ),
        },
        {
            "Diagnostic Metric": "First-Position Preference Rate",
            "Value": f"{artifacts.first_pos_rate:.2f}% selecting Position A (unbiased = 50.00%)",
        },
        {
            "Diagnostic Metric": "Position Consistency and Flip Rate",
            "Value": (
                f"Consistency = {artifacts.position_consistency:.2f}%"
                f" | Flip Rate = {artifacts.position_flip:.2f}%"
            ),
        },
        {
            "Diagnostic Metric": f"McNemar Continuity-Corrected (alpha={resolved_alpha})",
            "Value": f"chi2 = {artifacts.mcnemar_stat:.4f} | p = {artifacts.mcnemar_pvalue:.5e} ({conclusion})",
        },
    ]

    runtime_row = _build_runtime_profile_row(artifacts.df_all)
    if runtime_row is not None:
        rows.append(runtime_row)

    return pd.DataFrame(rows)
