"""Menghitung metrik kesepakatan, interval kepercayaan, dan uji."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar

from qwen3_eval.config.settings import load_experiment_config
from qwen3_eval.metrics.contingency import (
    build_paired_positional_frame,
    compute_first_position_rate,
    compute_position_consistency,
    summarize_positional_contingency,
)


@dataclass(frozen=True)
class EvalParams:
    """Menyimpan parameter evaluasi aktif setelah resolusi.

    Attributes:
        prompts (Tuple[str, ...]): Daftar ID variasi prompt.
        positions (Tuple[str, ...]): Daftar urutan posisi.
        bootstrap_iterations (int): Jumlah iterasi bootstrap.
        alpha (float): Taraf signifikansi statistik.
        random_seed (int): Seed acak untuk bootstrap.
    """

    prompts: Tuple[str, ...]
    positions: Tuple[str, ...]
    bootstrap_iterations: int
    alpha: float
    random_seed: int


@dataclass(frozen=True)
class AgreementSummary:
    """Merangkum akurasi, Cohen's kappa, dan interval 95% CI.

    Attributes:
        n (int): Jumlah sampel valid.
        accuracy (float): Persentase kesesuaian dengan manusia.
        acc_ci_low (float): Batas bawah 95% CI akurasi.
        acc_ci_high (float): Batas atas 95% CI akurasi.
        acc_margin (float): Margin kesalahan akurasi (persen).
        kappa (float): Nilai Cohen's kappa.
        kappa_ci_low (float): Batas bawah CI bootstrap kappa.
        kappa_ci_high (float): Batas atas CI bootstrap kappa.
        kappa_deflation_pp (float): Selisih akurasi dikurangi ``kappa * 100`` dalam poin persentase.
        slot_a_rate (float): Persentase pilihan posisi A.
    """

    n: int
    accuracy: float
    acc_ci_low: float
    acc_ci_high: float
    acc_margin: float
    kappa: float
    kappa_ci_low: float
    kappa_ci_high: float
    kappa_deflation_pp: float
    slot_a_rate: float


def resolve_eval_params(
    prompts: Optional[Sequence[str]] = None,
    positions: Optional[Sequence[str]] = None,
    n_iterations: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> EvalParams:
    """Menggabungkan parameter override dengan konfigurasi aktif.

    Args:
        prompts (Optional[Sequence[str]]): Daftar ID prompt.
        positions (Optional[Sequence[str]]): Daftar posisi.
        n_iterations (Optional[int]): Jumlah iterasi bootstrap.
        alpha (Optional[float]): Taraf signifikansi statistik.
        seed (Optional[int]): Seed acak bootstrap.

    Returns:
        EvalParams: Parameter evaluasi yang telah dilengkapi.
    """
    ev = load_experiment_config().evaluation
    return EvalParams(
        prompts=tuple(prompts) if prompts is not None else ev.prompts,
        positions=tuple(positions) if positions is not None else ev.positions,
        bootstrap_iterations=n_iterations if n_iterations is not None else ev.bootstrap_iterations,
        alpha=alpha if alpha is not None else ev.alpha,
        random_seed=seed if seed is not None else ev.random_seed,
    )


def safe_cohen_kappa(y_dec: Sequence[int], y_hum: Sequence[int]) -> float:
    """Menghitung Cohen's kappa dengan menangani input kosong dan NaN.

    Args:
        y_dec (Sequence[int]): Keputusan model.
        y_hum (Sequence[int]): Label acuan manusia.

    Returns:
        float: Skor Cohen's kappa, atau ``0.0`` jika kosong/NaN.
    """
    if not y_dec or not y_hum:
        return 0.0
    raw = float(cohen_kappa_score(y_dec, y_hum))
    return 0.0 if np.isnan(raw) else raw


def compute_proportion_ci(rate_pct: float, n: int, z_score: float = 1.96) -> Tuple[float, float, float]:
    """Menghitung interval kepercayaan Wald untuk persentase.

    Args:
        rate_pct (float): Nilai proporsi dalam persen (0-100).
        n (int): Ukuran sampel.
        z_score (float): Nilai kritis distribusi normal.

    Returns:
        Tuple[float, float, float]: Batas bawah, batas atas,
            dan margin kesalahan dalam persen.
    """
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = min(max(rate_pct / 100.0, 0.0), 1.0)
    margin = float(z_score * np.sqrt(p * (1.0 - p) / n) * 100.0)
    return max(0.0, rate_pct - margin), min(100.0, rate_pct + margin), margin


def compute_proportion_ci_errors(
    rates: Sequence[float],
    sample_sizes: Sequence[int],
) -> List[List[float]]:
    """Menghitung jarak error bar bawah dan atas untuk grafik.

    Args:
        rates (Sequence[float]): Daftar persentase.
        sample_sizes (Sequence[int]): Jumlah sampel tiap nilai.

    Returns:
        List[List[float]]: Pasangan daftar ``[bawah, atas]``
            sesuai format argumen ``yerr`` matplotlib.
    """
    lo_err: List[float] = []
    hi_err: List[float] = []
    for rate, n_val in zip(rates, sample_sizes):
        val = float(rate)
        n_int = int(n_val)
        if n_int <= 0:
            lo_err.append(0.0)
            hi_err.append(0.0)
            continue
        lo, hi, _ = compute_proportion_ci(val, n_int)
        lo_err.append(max(0.0, val - lo))
        hi_err.append(max(0.0, hi - val))
    return [lo_err, hi_err]


def format_ci_interval(low: float, high: float, decimals: int = 2) -> str:
    """Memformat batas interval kepercayaan ke ``[low, high]``."""
    return f"[{low:.{decimals}f}, {high:.{decimals}f}]"


def run_mcnemar_test(b: int, c: int, alpha: Optional[float] = None) -> Tuple[float, float, bool]:
    """Menjalankan uji McNemar terkoreksi kontinuitas.

    Args:
        b (int): Jumlah pasangan diskordan AB=1 dan BA=2.
        c (int): Jumlah pasangan diskordan AB=2 dan BA=1.
        alpha (Optional[float]): Taraf signifikansi statistik.

    Returns:
        Tuple[float, float, bool]: Nilai chi-square, p-value,
            dan indikator signifikansi.
    """
    params = resolve_eval_params(alpha=alpha)
    if b + c == 0:
        return 0.0, 1.0, False
    res = mcnemar([[0, b], [c, 0]], exact=False, correction=True)
    return float(res.statistic), float(res.pvalue), bool(res.pvalue < params.alpha)


def bootstrap_kappa(
    y_true: List[int],
    y_pred: List[int],
    n_iterations: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[float, float]:
    """Menghitung interval kepercayaan bootstrap Cohen's kappa.

    Args:
        y_true (List[int]): Label acuan manusia.
        y_pred (List[int]): Keputusan model.
        n_iterations (Optional[int]): Jumlah iterasi resampling.
        alpha (Optional[float]): Taraf signifikansi interval.
        seed (Optional[int]): Seed acak untuk reproduksibilitas.

    Returns:
        Tuple[float, float]: Batas bawah dan atas interval
            persentil bootstrap.
    """
    params = resolve_eval_params(n_iterations=n_iterations, alpha=alpha, seed=seed)
    rng = np.random.default_rng(params.random_seed)
    yt, yp = np.array(y_true), np.array(y_pred)
    if len(yt) == 0:
        return 0.0, 0.0

    stats = []
    for _ in range(params.bootstrap_iterations):
        idx = rng.integers(0, len(yt), len(yt))
        score = float(cohen_kappa_score(yt[idx], yp[idx]))
        if not np.isnan(score):
            stats.append(score)

    if not stats:
        return 0.0, 0.0
    low_q = (params.alpha / 2.0) * 100.0
    high_q = (1.0 - params.alpha / 2.0) * 100.0
    return float(np.percentile(stats, low_q)), float(np.percentile(stats, high_q))


def compute_agreement_summary(
    df_sub: pd.DataFrame,
    n_iterations: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> AgreementSummary:
    """Merangkum akurasi, kappa, dan bias slot satu subset data.

    Args:
        df_sub (pd.DataFrame): Subset baris prediksi valid.
        n_iterations (Optional[int]): Jumlah iterasi bootstrap.
        alpha (Optional[float]): Taraf signifikansi interval.
        seed (Optional[int]): Seed acak bootstrap.

    Returns:
        AgreementSummary: Ringkasan statistik kesepakatan.
    """
    if df_sub.empty:
        return AgreementSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    n = len(df_sub)
    acc = float((df_sub["logical_decision"] == df_sub["logical_human"]).mean() * 100.0)
    acc_lo, acc_hi, acc_margin = compute_proportion_ci(acc, n)

    y_dec = [int(v) for v in df_sub["logical_decision"]]
    y_hum = [int(v) for v in df_sub["logical_human"]]
    kappa = safe_cohen_kappa(y_dec, y_hum)
    k_lo, k_hi = bootstrap_kappa(y_hum, y_dec, n_iterations=n_iterations, alpha=alpha, seed=seed)
    slot_a = float((df_sub["parsed_decision"] == "A").mean() * 100.0) if "parsed_decision" in df_sub.columns else 0.0

    return AgreementSummary(
        n=n,
        accuracy=acc,
        acc_ci_low=acc_lo,
        acc_ci_high=acc_hi,
        acc_margin=acc_margin,
        kappa=kappa,
        kappa_ci_low=k_lo,
        kappa_ci_high=k_hi,
        kappa_deflation_pp=acc - (kappa * 100.0),
        slot_a_rate=slot_a,
    )


def compute_positional_metrics(
    df_valid: pd.DataFrame,
    alpha: Optional[float] = None,
) -> Tuple[pd.DataFrame, float, float, float, float, float, bool]:
    """Menghitung metrik konsistensi posisi dan uji McNemar.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        alpha (Optional[float]): Taraf signifikansi uji.

    Returns:
        Tuple[pd.DataFrame, float, float, float, float, float, bool]:
            Tabel pasangan AB/BA, konsistensi, flip rate, rasio
            slot pertama, chi-square, p-value, dan signifikansi.
    """
    df_pos = build_paired_positional_frame(df_valid)
    contingency = summarize_positional_contingency(df_pos)
    pos_cons = compute_position_consistency(df_pos)
    first_pos_rate = compute_first_position_rate(df_pos)
    stat, pval, sig = run_mcnemar_test(contingency.slot_a_bias_b, contingency.slot_b_bias_c, alpha=alpha)
    return df_pos, pos_cons, 100.0 - pos_cons, first_pos_rate, stat, pval, sig


def _empty_prompt_metric_row(prompt_id: str) -> Dict[str, object]:
    """Membentuk baris metrik bernilai nol untuk prompt kosong."""
    return {
        "Prompt": prompt_id,
        "N": 0,
        "Accuracy (%)": 0.0,
        "Accuracy 95% CI": "[0.00, 0.00]",
        "Position Consistency (%)": 0.0,
        "Preference Flip Rate (%)": 100.0,
        "First-Position Preference Rate (%)": 0.0,
        "Cohen Kappa": 0.0,
        "Kappa 95% CI": "[0.000, 0.000]",
        "Kappa Deflation (pp)": 0.0,
    }


def compute_prompt_metrics_table(
    df_valid: pd.DataFrame,
    df_pos: pd.DataFrame,
    prompts: Optional[Sequence[str]] = None,
    n_iterations: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, Optional[AgreementSummary]]:
    """Menyusun tabel metrik utama per variasi prompt.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        df_pos (pd.DataFrame): Matriks pasangan AB/BA.
        prompts (Optional[Sequence[str]]): Daftar ID prompt.
        n_iterations (Optional[int]): Jumlah iterasi bootstrap.
        alpha (Optional[float]): Taraf signifikansi CI.
        seed (Optional[int]): Seed acak bootstrap.

    Returns:
        Tuple[pd.DataFrame, Optional[AgreementSummary]]: Tabel
            metrik tiap prompt dan ringkasan kondisi baseline.
    """
    params = resolve_eval_params(prompts=prompts, n_iterations=n_iterations, alpha=alpha, seed=seed)
    rows: List[Dict[str, object]] = []
    for p_id in params.prompts:
        sub = df_valid[df_valid["prompt_id"] == p_id]
        if sub.empty:
            rows.append(_empty_prompt_metric_row(p_id))
            continue

        summary = compute_agreement_summary(
            sub,
            n_iterations=params.bootstrap_iterations,
            alpha=params.alpha,
            seed=params.random_seed,
        )
        has_prompt_pos = not df_pos.empty and p_id in df_pos.index.get_level_values("prompt_id")
        sub_pos = df_pos.xs(p_id, level="prompt_id") if has_prompt_pos else pd.DataFrame()
        cons = compute_position_consistency(sub_pos)
        fpr = compute_first_position_rate(sub_pos)
        rows.append(
            {
                "Prompt": p_id,
                "N": summary.n,
                "Accuracy (%)": round(summary.accuracy, 2),
                "Accuracy 95% CI": format_ci_interval(summary.acc_ci_low, summary.acc_ci_high, decimals=2),
                "Position Consistency (%)": round(cons, 2),
                "Preference Flip Rate (%)": round(100.0 - cons, 2),
                "First-Position Preference Rate (%)": round(fpr, 2),
                "Cohen Kappa": round(summary.kappa, 3),
                "Kappa 95% CI": format_ci_interval(summary.kappa_ci_low, summary.kappa_ci_high, decimals=3),
                "Kappa Deflation (pp)": round(summary.kappa_deflation_pp, 2),
            }
        )

    base_summary: Optional[AgreementSummary] = None
    if params.prompts and params.positions:
        sub_base = df_valid[
            (df_valid["prompt_id"] == params.prompts[0]) & (df_valid["position"] == params.positions[0])
        ]
        if not sub_base.empty:
            base_summary = compute_agreement_summary(
                sub_base,
                n_iterations=params.bootstrap_iterations,
                alpha=params.alpha,
                seed=params.random_seed,
            )
    return pd.DataFrame(rows), base_summary


def compute_prompt_stability_rates(
    df_stab: pd.DataFrame,
    prompts: Sequence[str],
) -> List[Tuple[str, str, float]]:
    """Menghitung konsistensi 3-way dan berpasangan antar prompt.

    Args:
        df_stab (pd.DataFrame): Tabel pivot keputusan dengan kolom tiap ID prompt.
        prompts (Sequence[str]): Minimal tiga ID variasi prompt.

    Returns:
        List[Tuple[str, str, float]]: Daftar pasangan label
            grafik, label tabel, dan persentase konsistensi.
    """
    if df_stab.empty or len(prompts) < 3 or not set(prompts[:3]).issubset(set(df_stab.columns)):
        return []
    p1, p2, p3 = prompts[:3]
    cons_3 = float(((df_stab[p1] == df_stab[p2]) & (df_stab[p2] == df_stab[p3])).mean() * 100.0)
    entries: List[Tuple[str, str, float]] = [
        (f"{p1}={p2}={p3}\n(3-Way)", f"{p1}={p2}={p3} (Simultaneous 3-Way)", cons_3)
    ]
    for a, b in ((p1, p2), (p1, p3), (p2, p3)):
        cons_pair = float((df_stab[a] == df_stab[b]).mean() * 100.0)
        entries.append((f"{a} vs {b}", f"{a} vs {b} (Pairwise)", cons_pair))
    return entries


def _build_prompt_stability_record(
    position: str,
    comparison: str,
    n_samples: int,
    cons_pct: float,
) -> Dict[str, object]:
    """Menyusun satu baris tabel stabilitas prompt beserta CI."""
    flip_pct = 100.0 - cons_pct
    c_lo, c_hi, _ = compute_proportion_ci(cons_pct, n_samples)
    f_lo, f_hi, _ = compute_proportion_ci(flip_pct, n_samples)
    return {
        "Position": position,
        "Comparison": comparison,
        "N": n_samples,
        "Consistency (%)": round(cons_pct, 2),
        "Consistency 95% CI": format_ci_interval(c_lo, c_hi, decimals=2),
        "Flip Rate (%)": round(flip_pct, 2),
        "Flip Rate 95% CI": format_ci_interval(f_lo, f_hi, decimals=2),
    }


def _compute_position_prompt_stability_rows(
    df_valid: pd.DataFrame,
    position: str,
    p_list: Tuple[str, ...],
) -> Tuple[pd.DataFrame, List[Dict[str, object]], float, float]:
    """Menghitung baris stabilitas prompt pada satu urutan posisi."""
    df_stab = (
        df_valid[df_valid["position"] == position]
        .pivot_table(index="sample_id", columns="prompt_id", values="logical_decision", aggfunc="first")
        .dropna()
    )
    entries = compute_prompt_stability_rates(df_stab, p_list)
    if not entries:
        return df_stab, [], 0.0, 0.0

    n_samples = len(df_stab)
    cons_3 = entries[0][2]
    records = [
        _build_prompt_stability_record(position, table_label, n_samples, cons_pct)
        for _, table_label, cons_pct in entries
    ]
    return df_stab, records, cons_3, 100.0 - cons_3


def compute_prompt_stability(
    df_valid: pd.DataFrame,
    prompts: Optional[Sequence[str]] = None,
    positions: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Menghitung stabilitas keputusan lintas variasi prompt.

    Args:
        df_valid (pd.DataFrame): Baris prediksi valid.
        prompts (Optional[Sequence[str]]): Daftar ID prompt.
        positions (Optional[Sequence[str]]): Daftar urutan posisi yang dievaluasi.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, float, float]: Matriks
            pivot posisi utama, tabel ringkasan lintas posisi,
            konsistensi 3-way, dan flip rate 3-way.
    """
    params = resolve_eval_params(prompts=prompts, positions=positions)
    if not params.positions:
        return pd.DataFrame(), pd.DataFrame(), 0.0, 0.0

    primary_stab, all_records, cons_3, flip_3 = _compute_position_prompt_stability_rows(
        df_valid,
        params.positions[0],
        params.prompts,
    )
    for extra_pos in params.positions[1:]:
        _, extra_records, _, _ = _compute_position_prompt_stability_rows(df_valid, extra_pos, params.prompts)
        all_records.extend(extra_records)
    return primary_stab, pd.DataFrame(all_records), cons_3, flip_3
