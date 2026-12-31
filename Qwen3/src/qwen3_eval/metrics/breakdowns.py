"""Menghitung rincian metrik per urutan, prompt, dan domain."""

from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from qwen3_eval.metrics.contingency import (
    build_paired_positional_frame,
    compute_first_position_rate,
    compute_position_consistency,
    summarize_positional_contingency,
)
from qwen3_eval.metrics.statistics import (
    compute_agreement_summary,
    compute_proportion_ci,
    format_ci_interval,
    resolve_eval_params,
    run_mcnemar_test,
    safe_cohen_kappa,
)

_ORDER_COLUMNS = [
    "Scope",
    "Position",
    "N",
    "Accuracy (%)",
    "Accuracy 95% CI",
    "Cohen Kappa",
    "Kappa 95% CI",
    "First-Position Selection (%)",
    "Kappa Deflation (pp)",
]

_POSITIONAL_BIAS_COLUMNS = [
    "Scope",
    "Pairs",
    "Consistent Resp. 1",
    "Consistent Resp. 2",
    "Slot-A Bias (b)",
    "Slot-B Bias (c)",
    "Position Consistency (%)",
    "Consistency 95% CI",
    "Preference Flip Rate (%)",
    "First-Position Preference Rate (%)",
    "Consistent Accuracy (%)",
    "Flipped Accuracy (%)",
    "McNemar chi2",
    "McNemar p-value",
    "Significant",
]

_DOMAIN_COLUMNS = [
    "domain",
    "n_samples",
    "n_evals",
    "accuracy_pct",
    "cohen_kappa",
    "position_consistency_pct",
    "preference_flip_pct",
    "first_pos_rate_pct",
]


def _paired_consistency_accuracies(df_valid: pd.DataFrame, df_pos: pd.DataFrame) -> Tuple[float, float]:
    """Menghitung akurasi pasangan konsisten dan yang berubah."""
    if df_pos.empty or df_valid.empty:
        return 0.0, 0.0
    hum_piv = (
        df_valid.pivot_table(
            index=["sample_id", "prompt_id"],
            columns="position",
            values="logical_human",
            aggfunc="first",
        )
        .reindex(index=df_pos.index, columns=["AB", "BA"])
    )
    cons_mask = df_pos["AB"] == df_pos["BA"]
    flip_mask = ~cons_mask

    cons_acc = (
        float((df_pos.loc[cons_mask, "AB"] == hum_piv.loc[cons_mask, "AB"]).mean() * 100.0)
        if bool(cons_mask.any())
        else 0.0
    )
    if bool(flip_mask.any()):
        ab_ok = (df_pos.loc[flip_mask, "AB"] == hum_piv.loc[flip_mask, "AB"]).astype(float)
        ba_ok = (df_pos.loc[flip_mask, "BA"] == hum_piv.loc[flip_mask, "BA"]).astype(float)
        flip_acc = float(((ab_ok + ba_ok) / 2.0).mean() * 100.0)
    else:
        flip_acc = 0.0
    return cons_acc, flip_acc


def compute_order_comparison_table(
    df_valid: pd.DataFrame,
    prompts: Optional[Sequence[str]] = None,
    positions: Optional[Sequence[str]] = None,
    n_iterations: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Membandingkan akurasi dan kappa per urutan posisi.

    Tabel memuat subset tiap kombinasi prompt-posisi, agregat tiap posisi, serta gabungan keseluruhan.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        prompts (Optional[Sequence[str]]): Daftar ID prompt.
        positions (Optional[Sequence[str]]): Daftar posisi.
        n_iterations (Optional[int]): Jumlah iterasi bootstrap.
        alpha (Optional[float]): Taraf signifikansi CI.
        seed (Optional[int]): Seed acak bootstrap.

    Returns:
        pd.DataFrame: Ringkasan kesepakatan tiap kondisi.
    """
    if df_valid.empty:
        return pd.DataFrame(columns=_ORDER_COLUMNS)

    params = resolve_eval_params(
        prompts=prompts,
        positions=positions,
        n_iterations=n_iterations,
        alpha=alpha,
        seed=seed,
    )
    slices: List[Tuple[str, str, pd.DataFrame]] = [
        (p_id, pos, df_valid[(df_valid["prompt_id"] == p_id) & (df_valid["position"] == pos)])
        for p_id in params.prompts
        for pos in params.positions
    ]
    slices.extend(("Overall", pos, df_valid[df_valid["position"] == pos]) for pos in params.positions)
    slices.append(("Overall", "All", df_valid))

    rows: List[Dict[str, object]] = []
    for scope, pos, sub in slices:
        if sub.empty:
            continue
        summary = compute_agreement_summary(
            sub,
            n_iterations=params.bootstrap_iterations,
            alpha=params.alpha,
            seed=params.random_seed,
        )
        rows.append(
            {
                "Scope": scope,
                "Position": pos,
                "N": summary.n,
                "Accuracy (%)": round(summary.accuracy, 2),
                "Accuracy 95% CI": format_ci_interval(summary.acc_ci_low, summary.acc_ci_high, decimals=2),
                "Cohen Kappa": round(summary.kappa, 3),
                "Kappa 95% CI": format_ci_interval(summary.kappa_ci_low, summary.kappa_ci_high, decimals=3),
                "First-Position Selection (%)": round(summary.slot_a_rate, 2),
                "Kappa Deflation (pp)": round(summary.kappa_deflation_pp, 2),
            }
        )
    return pd.DataFrame(rows, columns=_ORDER_COLUMNS)


def compute_positional_bias_by_prompt(
    df_valid: pd.DataFrame,
    df_pos: pd.DataFrame,
    prompts: Optional[Sequence[str]] = None,
    alpha: Optional[float] = None,
) -> pd.DataFrame:
    """Menghitung metrik bias posisi dan McNemar tiap prompt.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        df_pos (pd.DataFrame): Matriks pasangan posisi AB/BA.
        prompts (Optional[Sequence[str]]): Daftar ID prompt.
        alpha (Optional[float]): Taraf signifikansi uji.

    Returns:
        pd.DataFrame: Tabel kontingensi, konsistensi, CI, akurasi konsisten/flip, dan hasil uji McNemar.
    """
    if df_pos.empty:
        return pd.DataFrame(columns=_POSITIONAL_BIAS_COLUMNS)

    params = resolve_eval_params(prompts=prompts, alpha=alpha)
    prompt_index = df_pos.index.get_level_values("prompt_id")
    scopes: List[Tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for p_id in params.prompts:
        sub_pos = df_pos.loc[prompt_index == p_id]
        if not sub_pos.empty:
            scopes.append((p_id, df_valid[df_valid["prompt_id"] == p_id], sub_pos))
    scopes.append(("Overall", df_valid, df_pos))

    rows: List[Dict[str, object]] = []
    for scope, sub_valid, sub_pos in scopes:
        cont = summarize_positional_contingency(sub_pos)
        cons = compute_position_consistency(sub_pos)
        cons_lo, cons_hi, _ = compute_proportion_ci(cons, cont.n_pairs)
        fpr = compute_first_position_rate(sub_pos)
        cons_acc, flip_acc = _paired_consistency_accuracies(sub_valid, sub_pos)
        stat, pval, sig = run_mcnemar_test(cont.slot_a_bias_b, cont.slot_b_bias_c, alpha=params.alpha)
        rows.append(
            {
                "Scope": scope,
                "Pairs": cont.n_pairs,
                "Consistent Resp. 1": cont.consistent_1,
                "Consistent Resp. 2": cont.consistent_2,
                "Slot-A Bias (b)": cont.slot_a_bias_b,
                "Slot-B Bias (c)": cont.slot_b_bias_c,
                "Position Consistency (%)": round(cons, 2),
                "Consistency 95% CI": format_ci_interval(cons_lo, cons_hi, decimals=2),
                "Preference Flip Rate (%)": round(100.0 - cons, 2),
                "First-Position Preference Rate (%)": round(fpr, 2),
                "Consistent Accuracy (%)": round(cons_acc, 2),
                "Flipped Accuracy (%)": round(flip_acc, 2),
                "McNemar chi2": round(stat, 4),
                "McNemar p-value": f"{pval:.3e}",
                "Significant": "Yes" if sig else "No",
            }
        )
    return pd.DataFrame(rows, columns=_POSITIONAL_BIAS_COLUMNS)


def compute_domain_reliability_table(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Menghitung reliabilitas evaluasi pada tiap domain data.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.

    Returns:
        pd.DataFrame: Tabel metrik per domain yang diurutkan menurun berdasarkan akurasi.
    """
    if df_valid.empty:
        return pd.DataFrame(columns=_DOMAIN_COLUMNS)

    rows: List[Dict[str, object]] = []
    for domain, sub in df_valid.groupby("domain"):
        acc = float((sub["logical_decision"] == sub["logical_human"]).mean() * 100.0)
        kappa = safe_cohen_kappa(
            [int(v) for v in sub["logical_decision"]],
            [int(v) for v in sub["logical_human"]],
        )
        sub_pos = build_paired_positional_frame(sub)
        cons = compute_position_consistency(sub_pos)
        fpr = compute_first_position_rate(sub_pos)
        rows.append(
            {
                "domain": str(domain),
                "n_samples": int(sub["sample_id"].nunique()),
                "n_evals": int(len(sub)),
                "accuracy_pct": round(acc, 2),
                "cohen_kappa": round(kappa, 3),
                "position_consistency_pct": round(cons, 2),
                "preference_flip_pct": round(100.0 - cons, 2),
                "first_pos_rate_pct": round(fpr, 2),
            }
        )
    return (
        pd.DataFrame(rows, columns=_DOMAIN_COLUMNS)
        .sort_values("accuracy_pct", ascending=False)
        .reset_index(drop=True)
    )
