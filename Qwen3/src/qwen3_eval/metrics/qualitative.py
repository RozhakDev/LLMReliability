"""Menyediakan analisis panjang respons dan contoh kasus flip."""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from qwen3_eval.data.labels import format_logical_response
from qwen3_eval.metrics.statistics import resolve_eval_params

_VERBOSITY_COLUMNS = [
    "Evaluator",
    "Evaluated Records",
    "Longer Selected (%)",
    "Shorter Selected (%)",
    "Mean Chosen Length (Chars)",
]


def _clean_preview(text: str, max_chars: int = 160) -> str:
    """Merapikan spasi dan memotong teks pratinjau."""
    compact = re.sub(r"\s+", " ", str(text)).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _summarize_length_preference(label: str, sub: pd.DataFrame, choice_col: str) -> Dict[str, object]:
    """Menghitung persentase pemilihan respons panjang dan pendek."""
    longer_pct = float((sub[choice_col] == sub["longer_choice"]).mean() * 100.0)
    chosen_len = np.where(sub[choice_col] == 1, sub["len_1"], sub["len_2"])
    return {
        "Evaluator": label,
        "Evaluated Records": int(len(sub)),
        "Longer Selected (%)": round(longer_pct, 2),
        "Shorter Selected (%)": round(100.0 - longer_pct, 2),
        "Mean Chosen Length (Chars)": round(float(np.mean(chosen_len)), 1),
    }


def compute_verbosity_analysis_table(
    df_valid: pd.DataFrame,
    df_eval: Optional[pd.DataFrame],
    prompts: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Menganalisis kecenderungan memilih jawaban lebih panjang.

    Sampel dengan panjang kedua respons yang sama dikecualikan dari perhitungan.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        df_eval (Optional[pd.DataFrame]): Dataset berisi teks ``response_1`` dan ``response_2``.
        prompts (Optional[Sequence[str]]): Daftar ID prompt.

    Returns:
        pd.DataFrame: Perbandingan preferensi panjang respons untuk acuan manusia, tiap prompt, dan keseluruhan.
    """
    if df_valid.empty or df_eval is None or df_eval.empty:
        return pd.DataFrame(columns=_VERBOSITY_COLUMNS)
    if not {"original_id", "response_1", "response_2"}.issubset(set(df_eval.columns)):
        return pd.DataFrame(columns=_VERBOSITY_COLUMNS)

    params = resolve_eval_params(prompts=prompts)
    lengths = pd.DataFrame(
        {
            "sample_id": df_eval["original_id"].astype(int),
            "len_1": df_eval["response_1"].astype(str).str.len(),
            "len_2": df_eval["response_2"].astype(str).str.len(),
        }
    ).drop_duplicates(subset=["sample_id"], keep="first")
    lengths["longer_choice"] = np.where(
        lengths["len_1"] > lengths["len_2"],
        1,
        np.where(lengths["len_2"] > lengths["len_1"], 2, 0),
    )

    non_tie = df_valid.merge(lengths, on="sample_id", how="inner")
    non_tie = non_tie[non_tie["longer_choice"] != 0].copy()
    if non_tie.empty:
        return pd.DataFrame(columns=_VERBOSITY_COLUMNS)

    human_unique = non_tie.drop_duplicates(subset=["sample_id"], keep="first")
    rows: List[Dict[str, object]] = [_summarize_length_preference("Human Reference", human_unique, "logical_human")]
    slices: List[Tuple[str, pd.DataFrame]] = [
        (p_id, non_tie[non_tie["prompt_id"] == p_id]) for p_id in params.prompts
    ]
    slices.append(("Overall Judge", non_tie))
    for label, sub in slices:
        if not sub.empty:
            rows.append(_summarize_length_preference(label, sub, "logical_decision"))
    return pd.DataFrame(rows, columns=_VERBOSITY_COLUMNS)


def _build_sample_decision_matrix(
    df_valid: pd.DataFrame,
    df_eval: Optional[pd.DataFrame],
    cond_cols: Sequence[str],
) -> pd.DataFrame:
    """Menyusun matriks keputusan per sampel lintas kondisi."""
    work = df_valid.copy()
    work["cond"] = work["prompt_id"].astype(str) + "_" + work["position"].astype(str)
    piv = work.pivot_table(index="sample_id", columns="cond", values="logical_decision", aggfunc="first")
    meta = (
        work.groupby("sample_id", as_index=True)
        .agg(domain=("domain", "first"), human_winner=("logical_human", "first"))
    )
    table = meta.join(piv, how="inner").reset_index()

    required_text_cols = {"original_id", "input", "response_1", "response_2"}
    if df_eval is not None and not df_eval.empty and required_text_cols.issubset(set(df_eval.columns)):
        text_meta = pd.DataFrame(
            {
                "sample_id": df_eval["original_id"].astype(int),
                "input_len": df_eval["input"].astype(str).str.len(),
                "input_preview": df_eval["input"].astype(str).map(_clean_preview),
                "resp1_chars": df_eval["response_1"].astype(str).str.len(),
                "resp2_chars": df_eval["response_2"].astype(str).str.len(),
            }
        ).drop_duplicates(subset=["sample_id"], keep="first")
        table = table.merge(text_meta, on="sample_id", how="left")
    else:
        table["input_len"] = 0
        table["input_preview"] = ""
        table["resp1_chars"] = 0
        table["resp2_chars"] = 0

    for col in cond_cols:
        if col not in table.columns:
            table[col] = np.nan
    return table


def _select_flip_case_groups(
    table: pd.DataFrame,
    prompts: Tuple[str, ...],
    positions: Tuple[str, ...],
    limit: int,
) -> List[Tuple[str, pd.DataFrame]]:
    """Memilih contoh primacy, recency, dan prompt flip terpendek."""
    pos_a = positions[0]
    pos_b = positions[1] if len(positions) > 1 else None
    primacy_hits = pd.Series(0, index=table.index, dtype=int)
    recency_hits = pd.Series(0, index=table.index, dtype=int)
    if pos_b is not None:
        for p_id in prompts:
            col_a, col_b = f"{p_id}_{pos_a}", f"{p_id}_{pos_b}"
            primacy_hits = primacy_hits + ((table[col_a] == 1) & (table[col_b] == 2)).astype(int)
            recency_hits = recency_hits + ((table[col_a] == 2) & (table[col_b] == 1)).astype(int)

    ab_frame = table[[f"{p}_{pos_a}" for p in prompts]]
    prompt_flip_mask = (ab_frame.notna().all(axis=1)) & (ab_frame.nunique(axis=1) > 1)
    scored = table.assign(primacy_hits=primacy_hits, recency_hits=recency_hits)

    return [
        (
            "Position Flip (Primacy)",
            scored[scored["primacy_hits"] > 0]
            .sort_values(["primacy_hits", "input_len", "sample_id"], ascending=[False, True, True])
            .head(limit),
        ),
        (
            "Position Flip (Recency)",
            scored[scored["recency_hits"] > 0]
            .sort_values(["recency_hits", "input_len", "sample_id"], ascending=[False, True, True])
            .head(limit),
        ),
        (
            f"Prompt Flip ({pos_a} Order)",
            scored[prompt_flip_mask]
            .sort_values(["input_len", "sample_id"], ascending=[True, True])
            .head(limit),
        ),
    ]


def _serialize_flip_case_rows(
    selected_groups: Sequence[Tuple[str, pd.DataFrame]],
    cond_cols: Sequence[str],
    columns: Sequence[str],
) -> pd.DataFrame:
    """Memformat kelompok kasus flip menjadi tabel akhir."""
    rows: List[Dict[str, object]] = []
    for case_type, sub in selected_groups:
        for _, rec in sub.iterrows():
            row: Dict[str, object] = {
                "case_type": case_type,
                "sample_id": int(rec["sample_id"]),
                "domain": str(rec["domain"]),
                "human_winner": format_logical_response(rec["human_winner"]),
            }
            for col in cond_cols:
                row[col] = format_logical_response(rec[col])
            row["resp1_chars"] = int(rec["resp1_chars"]) if pd.notna(rec["resp1_chars"]) else 0
            row["resp2_chars"] = int(rec["resp2_chars"]) if pd.notna(rec["resp2_chars"]) else 0
            row["input_preview"] = str(rec["input_preview"]) if pd.notna(rec["input_preview"]) else ""
            rows.append(row)
    return pd.DataFrame(rows, columns=list(columns))


def extract_flip_case_examples(
    df_valid: pd.DataFrame,
    df_eval: Optional[pd.DataFrame],
    prompts: Optional[Sequence[str]] = None,
    positions: Optional[Sequence[str]] = None,
    max_per_category: int = 3,
) -> pd.DataFrame:
    """Mengekstrak contoh kasus dengan teks input terpendek.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        df_eval (Optional[pd.DataFrame]): Dataset berisi teks input dan respons untuk pratinjau.
        prompts (Optional[Sequence[str]]): Daftar ID prompt.
        positions (Optional[Sequence[str]]): Daftar posisi.
        max_per_category (int): Batas contoh per kategori flip.

    Returns:
        pd.DataFrame: Tabel contoh kasus primacy flip, recency flip, dan prompt flip.
    """
    params = resolve_eval_params(prompts=prompts, positions=positions)
    cond_cols = [f"{p}_{pos}" for p in params.prompts for pos in params.positions]
    columns = [
        "case_type",
        "sample_id",
        "domain",
        "human_winner",
        *cond_cols,
        "resp1_chars",
        "resp2_chars",
        "input_preview",
    ]
    if df_valid.empty or not params.prompts or not params.positions:
        return pd.DataFrame(columns=columns)

    table = _build_sample_decision_matrix(df_valid, df_eval, cond_cols)
    selected_groups = _select_flip_case_groups(table, params.prompts, params.positions, max(max_per_category, 1))
    return _serialize_flip_case_rows(selected_groups, cond_cols, columns)
