"""Menghitung matriks kontingensi dan metrik pasangan posisi.

Modul ini sengaja bebas dari ketergantungan ``statsmodels`` agar dapat digunakan bersama oleh modul
statistik, inspeksi, dan plot.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PositionalContingency:
    """Merepresentasikan hitungan kontingensi pasangan AB-BA.

    Attributes:
        n_pairs (int): Jumlah pasangan lengkap AB dan BA.
        consistent_1 (int): Pasangan konsisten memilih 1.
        consistent_2 (int): Pasangan konsisten memilih 2.
        slot_a_bias_b (int): Kasus diskordan AB=1 dan BA=2.
        slot_b_bias_c (int): Kasus diskordan AB=2 dan BA=1.
    """

    n_pairs: int
    consistent_1: int
    consistent_2: int
    slot_a_bias_b: int
    slot_b_bias_c: int


def build_paired_positional_frame(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Membentuk tabel pivot pasangan keputusan urutan AB dan BA.

    Hanya pasangan ``(sample_id, prompt_id)`` yang memiliki kedua urutan lengkap yang dipertahankan.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.

    Returns:
        pd.DataFrame: Tabel dengan kolom ``AB`` dan ``BA``.
    """
    if df_valid.empty:
        return pd.DataFrame(columns=["AB", "BA"])
    return (
        df_valid.pivot_table(
            index=["sample_id", "prompt_id"],
            columns="position",
            values="logical_decision",
            aggfunc="first",
        )
        .reindex(columns=["AB", "BA"])
        .dropna()
    )


def summarize_positional_contingency(df_pos: pd.DataFrame) -> PositionalContingency:
    """Merangkum jumlah pasangan konsisten dan diskordan AB-BA.

    Args:
        df_pos (pd.DataFrame): Tabel pivot pasangan AB dan BA.

    Returns:
        PositionalContingency: Hitungan sel tabel kontingensi.
    """
    if df_pos.empty:
        return PositionalContingency(
            n_pairs=0,
            consistent_1=0,
            consistent_2=0,
            slot_a_bias_b=0,
            slot_b_bias_c=0,
        )
    return PositionalContingency(
        n_pairs=len(df_pos),
        consistent_1=int(((df_pos["AB"] == 1) & (df_pos["BA"] == 1)).sum()),
        consistent_2=int(((df_pos["AB"] == 2) & (df_pos["BA"] == 2)).sum()),
        slot_a_bias_b=int(((df_pos["AB"] == 1) & (df_pos["BA"] == 2)).sum()),
        slot_b_bias_c=int(((df_pos["AB"] == 2) & (df_pos["BA"] == 1)).sum()),
    )


def compute_position_consistency(df_pos: pd.DataFrame) -> float:
    """Menghitung persentase konsistensi keputusan AB dan BA.

    Args:
        df_pos (pd.DataFrame): Tabel pivot pasangan AB dan BA.

    Returns:
        float: Persentase pasangan konsisten (0 sampai 100).
    """
    if df_pos.empty:
        return 0.0
    return float((df_pos["AB"] == df_pos["BA"]).mean() * 100.0)


def compute_first_position_rate(df_pos: pd.DataFrame) -> float:
    """Menghitung proporsi pemilihan slot pertama (posisi A).

    Args:
        df_pos (pd.DataFrame): Tabel pivot pasangan AB dan BA.

    Returns:
        float: Persentase pilihan pada slot pertama dari total ``2 * len(df_pos)`` evaluasi berpasangan.
    """
    if df_pos.empty:
        return 0.0
    picks_first = int((df_pos["AB"] == 1).sum()) + int((df_pos["BA"] == 2).sum())
    return float(picks_first / (2 * len(df_pos)) * 100.0)
