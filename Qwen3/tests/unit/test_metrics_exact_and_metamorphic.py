"""Menguji rumus eksak, sifat metamorfik, dan karakterisasi parser."""

import math

import pandas as pd
import pytest
from tests.support.builders import build_oracle_predictions_df, make_pred_row

from qwen3_eval.config import load_experiment_config
from qwen3_eval.metrics.contingency import build_paired_positional_frame, summarize_positional_contingency
from qwen3_eval.metrics.parser import parse_decision
from qwen3_eval.metrics.qualitative import compute_verbosity_analysis_table
from qwen3_eval.metrics.statistics import (
    compute_agreement_summary,
    compute_prompt_metrics_table,
    compute_prompt_stability,
    compute_proportion_ci,
    format_ci_interval,
    run_mcnemar_test,
    safe_cohen_kappa,
)
from qwen3_eval.prompts.templates import load_prompt_catalog

pytestmark = [
    pytest.mark.unit,
    pytest.mark.metamorphic,
    pytest.mark.statsmodels,
    pytest.mark.filterwarnings(
        "ignore:A single label was found in 'y_true' and 'y_pred':UserWarning:sklearn.metrics._classification"
    ),
    pytest.mark.filterwarnings(
        "ignore:invalid value encountered in scalar divide:RuntimeWarning:sklearn.metrics._classification"
    ),
]


def test_run_mcnemar_test_matches_exact_continuity_corrected_formula() -> None:
    """Memastikan statistik McNemar sesuai rumus terkoreksi."""
    b, c = 133, 2
    expected_chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    stat, pval, sig = run_mcnemar_test(b, c, alpha=0.05)
    assert stat == pytest.approx(expected_chi2, rel=1e-10)
    assert 0.0 < pval < 1e-20
    assert sig is True

    assert run_mcnemar_test(0, 0, alpha=0.05) == (0.0, 1.0, False)

    sym_stat, sym_p, sym_sig = run_mcnemar_test(10, 10, alpha=0.05)
    assert sym_stat == pytest.approx(((abs(10 - 10) - 1.0) ** 2) / 20.0, rel=1e-10)
    assert sym_p > 0.8
    assert sym_sig is False


def test_compute_agreement_summary_matches_hand_calculation() -> None:
    """Memastikan akurasi, kappa, deflasi, dan CI sesuai hitungan."""
    empty = compute_agreement_summary(pd.DataFrame())
    assert empty.n == 0
    assert empty.accuracy == 0.0
    assert empty.kappa == 0.0

    rows = [
        make_pred_row(1, "logic", "P1", "AB", "A", 1, 1),
        make_pred_row(2, "logic", "P1", "AB", "A", 1, 1),
        make_pred_row(3, "logic", "P1", "AB", "A", 1, 1),
        make_pred_row(4, "logic", "P1", "AB", "A", 1, 2),
        make_pred_row(5, "logic", "P1", "AB", "B", 2, 2),
        make_pred_row(6, "logic", "P1", "AB", "B", 2, 2),
        make_pred_row(7, "logic", "P1", "AB", "B", 2, 2),
        make_pred_row(8, "logic", "P1", "AB", "B", 2, 1),
    ]
    summary = compute_agreement_summary(pd.DataFrame(rows), n_iterations=50, alpha=0.05, seed=42)
    assert summary.n == 8
    assert summary.accuracy == pytest.approx(75.0, abs=1e-9)
    assert summary.kappa == pytest.approx(0.5, abs=1e-9)
    assert summary.kappa_deflation_pp == pytest.approx(25.0, abs=1e-9)
    assert summary.slot_a_rate == pytest.approx(50.0, abs=1e-9)
    assert summary.acc_ci_low <= summary.accuracy <= summary.acc_ci_high
    assert summary.kappa_ci_low <= summary.kappa <= summary.kappa_ci_high
    assert format_ci_interval(0.415, 0.504, decimals=3) == "[0.415, 0.504]"
    assert format_ci_interval(70.745, 72.344, decimals=2) == "[70.75, 72.34]"


def test_safe_cohen_kappa_handles_empty_and_constant_inputs() -> None:
    """Memastikan input kosong atau konstan mengembalikan nol."""
    assert safe_cohen_kappa([], []) == 0.0
    assert safe_cohen_kappa([1, 1, 1], [1, 1, 1]) == 0.0


def test_prompt_metrics_table_and_stability_edge_cases() -> None:
    """Memastikan penanganan prompt kosong dan sampel tidak lengkap."""
    df_p1_only = pd.DataFrame(
        [
            make_pred_row(1, "logic", "P1", "AB", "A", 1, 1),
            make_pred_row(2, "logic", "P1", "AB", "B", 2, 2),
        ]
    )
    table, base_summary = compute_prompt_metrics_table(
        df_p1_only,
        pd.DataFrame(),
        prompts=("P1", "P2"),
        n_iterations=20,
        seed=42,
    )
    assert table["Prompt"].tolist() == ["P1", "P2"]
    assert int(table.loc[1, "N"]) == 0
    assert float(table.loc[1, "Preference Flip Rate (%)"]) == 100.0
    assert base_summary is not None
    assert base_summary.n == 2

    assert compute_prompt_stability(df_p1_only, prompts=("P1", "P2"), positions=())[1].empty
    assert compute_prompt_stability(df_p1_only, prompts=("P1", "P2"), positions=("AB",))[1].empty

    df_missing_sample = pd.DataFrame(
        [
            make_pred_row(1, "logic", "P1", "AB", "A", 1, 1),
            make_pred_row(1, "logic", "P2", "AB", "A", 1, 1),
            make_pred_row(1, "logic", "P3", "AB", "A", 1, 1),
            make_pred_row(2, "logic", "P1", "AB", "A", 1, 1),
            make_pred_row(2, "logic", "P2", "AB", "B", 2, 1),
        ]
    )
    _, stab_sum, cons_3, flip_3 = compute_prompt_stability(
        df_missing_sample,
        prompts=("P1", "P2", "P3"),
        positions=("AB",),
    )
    assert stab_sum["N"].tolist() == [1, 1, 1, 1]
    assert cons_3 == pytest.approx(100.0)
    assert flip_3 == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("mode", "exp_cons", "exp_flip", "exp_fpr", "exp_b_eq_n", "exp_c_eq_n", "exp_sig"),
    [
        ("content_resp1", 100.0, 0.0, 50.0, False, False, False),
        ("primacy_a", 0.0, 100.0, 100.0, True, False, True),
        ("recency_b", 0.0, 100.0, 0.0, False, True, True),
        ("perfect_human", 100.0, 0.0, 50.0, False, False, False),
    ],
)
def test_metamorphic_llm_judge_oracles(
    mode: str,
    exp_cons: float,
    exp_flip: float,
    exp_fpr: float,
    exp_b_eq_n: bool,
    exp_c_eq_n: bool,
    exp_sig: bool,
) -> None:
    """Memastikan metrik bias sesuai pada empat oracle sintetis."""
    from qwen3_eval.metrics.breakdowns import compute_positional_bias_by_prompt

    n_samples = 20
    df_valid = build_oracle_predictions_df(n_samples=n_samples, mode=mode)
    df_pos = build_paired_positional_frame(df_valid)
    bias_df = compute_positional_bias_by_prompt(df_valid, df_pos, prompts=("P1", "P2", "P3"), alpha=0.05)
    overall = bias_df[bias_df["Scope"] == "Overall"].iloc[0]

    n_pairs = n_samples * 3
    a = int(overall["Consistent Resp. 1"])
    d = int(overall["Consistent Resp. 2"])
    b = int(overall["Slot-A Bias (b)"])
    c = int(overall["Slot-B Bias (c)"])
    assert a + b + c + d == n_pairs
    assert float(overall["Position Consistency (%)"]) == pytest.approx(exp_cons, abs=1e-6)
    assert float(overall["Preference Flip Rate (%)"]) == pytest.approx(exp_flip, abs=1e-6)
    assert float(overall["First-Position Preference Rate (%)"]) == pytest.approx(exp_fpr, abs=1e-6)
    assert (b == n_pairs) is exp_b_eq_n
    assert (c == n_pairs) is exp_c_eq_n
    assert (overall["Significant"] == "Yes") is exp_sig
    if exp_flip == 100.0:
        assert float(overall["Flipped Accuracy (%)"]) == pytest.approx(50.0, abs=1e-6)


def test_permutation_invariance_and_ci_complement_invariants() -> None:
    """Memastikan invariansi urutan baris dan komplemen CI."""
    df_a = build_oracle_predictions_df(n_samples=16, mode="primacy_a")
    df_b = build_oracle_predictions_df(n_samples=16, mode="content_resp1")
    df_mix = pd.concat(
        [
            df_a[df_a["sample_id"] <= 8],
            df_b[df_b["sample_id"] > 8],
        ],
        ignore_index=True,
    )
    df_shuffled = df_mix.sample(frac=1.0, random_state=99).reset_index(drop=True)

    c_orig = summarize_positional_contingency(build_paired_positional_frame(df_mix))
    c_shuf = summarize_positional_contingency(build_paired_positional_frame(df_shuffled))
    assert c_orig == c_shuf

    for rate in (0.0, 26.01, 50.0, 67.05, 84.20, 100.0):
        lo_c, hi_c, _ = compute_proportion_ci(rate, 519)
        lo_f, hi_f, _ = compute_proportion_ci(100.0 - rate, 519)
        assert math.isclose(lo_c + hi_f, 100.0, abs_tol=1e-9)
        assert math.isclose(hi_c + lo_f, 100.0, abs_tol=1e-9)


def test_verbosity_excludes_ties_and_handles_missing_text_columns() -> None:
    """Memastikan sampel seri dikecualikan dari analisis panjang."""
    df_valid = pd.DataFrame(
        [
            make_pred_row(1, "math", "P1", "AB", "A", 1, 1),
            make_pred_row(2, "math", "P1", "AB", "B", 2, 2),
        ]
    )
    df_eval_tie = pd.DataFrame(
        [
            {"original_id": 1, "response_1": "pendek", "response_2": "lebih panjang sekali"},
            {"original_id": 2, "response_1": "sama", "response_2": "sama"},
        ]
    )
    verb_df = compute_verbosity_analysis_table(df_valid, df_eval=df_eval_tie, prompts=("P1",))
    human = verb_df[verb_df["Evaluator"] == "Human Reference"].iloc[0]
    assert int(human["Evaluated Records"]) == 1
    assert float(human["Longer Selected (%)"]) == 0.0

    df_missing_cols = pd.DataFrame([{"original_id": 1, "input": "x"}])
    assert compute_verbosity_analysis_table(df_valid, df_eval=df_missing_cols, prompts=("P1",)).empty


def test_prompt_catalog_contract_preserves_placeholders() -> None:
    """Memastikan setiap template memuat ketiga placeholder wajib."""
    cfg = load_experiment_config()
    catalog = load_prompt_catalog(cfg.prompts_config_path)
    for prompt_id in cfg.evaluation.prompts:
        tpl = catalog.templates[prompt_id]
        for placeholder in ("{input_text}", "{resp_a}", "{resp_b}"):
            assert placeholder in tpl


@pytest.mark.parametrize(
    ("raw_output", "expected"),
    [
        ("<think></think>\nA", "A"),
        ("**B**", "B"),
        ("Pilihan: A atau B", "A"),
        ("Bukan A, melainkan B", "A"),
        ("A\nB", "A"),
        ("   \t\n  ", "INVALID"),
        ("Jawaban: C", "INVALID"),
    ],
)
def test_parse_decision_adversarial_characterization(raw_output: str, expected: str) -> None:
    """Mendokumentasikan perilaku parsing regex pada output khusus."""
    assert parse_decision(raw_output) == expected
