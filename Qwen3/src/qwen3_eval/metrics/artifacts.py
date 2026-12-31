"""Mendefinisikan struktur artefak hasil evaluasi model."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class EvaluationArtifacts:
    """Menyimpan seluruh tabel dan metrik ringkas evaluasi.

    Attributes:
        model_key (str): ID singkat model evaluator.
        df_all (pd.DataFrame): Seluruh baris hasil parsing.
        df_valid (pd.DataFrame): Baris valid disertai kolom ``is_correct``.
        invalid_count (int): Jumlah output tidak valid.
        df_metrics_table (pd.DataFrame): Ringkasan metrik per variasi prompt.
        df_order_comparison (pd.DataFrame): Perbandingan hasil antar urutan posisi.
        df_positional_bias (pd.DataFrame): Rincian bias posisi per prompt dan keseluruhan.
        df_prompt_stability_summary (pd.DataFrame): Ringkasan stabilitas lintas prompt.
        df_executive_summary (pd.DataFrame): Indikator utama ringkasan eksekutif.
        df_domain_accuracy (pd.DataFrame): Metrik reliabilitas per domain.
        df_verbosity_analysis (pd.DataFrame): Analisis kecenderungan pemilihan panjang respons.
        df_flip_cases (pd.DataFrame): Contoh kasus perubahan keputusan akibat posisi atau prompt.
        df_prompt_stab (pd.DataFrame): Matriks pivot keputusan lintas prompt pada posisi utama.
        position_consistency (float): Persentase konsistensi posisi keseluruhan.
        position_flip (float): Persentase perubahan keputusan posisi keseluruhan.
        first_pos_rate (float): Persentase pemilihan slot pertama.
        mcnemar_stat (float): Nilai statistik uji McNemar.
        mcnemar_pvalue (float): Nilai p uji McNemar.
        is_significant (bool): Status signifikansi bias posisi.
        prompt_consistency_3way (float): Konsistensi simultan tiga variasi prompt (persen).
        prompt_flip_3way (float): Tingkat perubahan simultan tiga variasi prompt (persen).
        results_dir (Path): Direktori penyimpanan output.
    """

    model_key: str
    df_all: pd.DataFrame
    df_valid: pd.DataFrame
    invalid_count: int
    df_metrics_table: pd.DataFrame
    df_order_comparison: pd.DataFrame
    df_positional_bias: pd.DataFrame
    df_prompt_stability_summary: pd.DataFrame
    df_executive_summary: pd.DataFrame
    df_domain_accuracy: pd.DataFrame
    df_verbosity_analysis: pd.DataFrame
    df_flip_cases: pd.DataFrame
    df_prompt_stab: pd.DataFrame
    position_consistency: float
    position_flip: float
    first_pos_rate: float
    mcnemar_stat: float
    mcnemar_pvalue: float
    is_significant: bool
    prompt_consistency_3way: float
    prompt_flip_3way: float
    results_dir: Path
