"""Menyediakan builder data sintetis dan oracle pengujian."""

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence

from qwen3_eval.data.labels import flip_candidate_label, resolve_human_winner
from qwen3_eval.inference.tasks import build_evaluation_tasks

OracleMode = Literal["content_resp1", "primacy_a", "recency_b", "perfect_human"]
DEFAULT_TEST_DOMAINS: tuple[str, ...] = ("SHP-AskEngineers", "SHP-AskHistorians", "SHP-AskScience")


def build_eval_df(
    n_samples: int = 6,
    domains: Sequence[str] = DEFAULT_TEST_DOMAINS,
    id_start: int = 100,
) -> Any:
    """Membentuk DataFrame evaluasi sintetis lintas domain.

    Args:
        n_samples (int): Jumlah baris sampel.
        domains (Sequence[str]): Daftar domain yang dirotasi.
        id_start (int): Nilai awal ``original_id``.

    Returns:
        Any: DataFrame pandas berisi kolom standar evaluasi.
    """
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "original_id": id_start + idx,
                "domain": domains[idx % len(domains)],
                "input": f"Pertanyaan contoh {idx}",
                "response_1": f"Respons satu {idx}",
                "response_2": f"Respons dua {idx}",
                "actual_score": "Assistant A" if idx % 2 == 0 else "Assistant B",
            }
            for idx in range(n_samples)
        ]
    )


def make_pred_row(
    sample_id: int,
    domain: str,
    prompt_id: str,
    position: str,
    parsed: str,
    logical_dec: int,
    logical_hum: int,
) -> Dict[str, object]:
    """Membentuk satu baris prediksi sintetis hasil parsing."""
    return {
        "sample_id": sample_id,
        "domain": domain,
        "prompt_id": prompt_id,
        "position": position,
        "parsed_decision": parsed,
        "logical_decision": logical_dec,
        "logical_human": logical_hum,
    }


def build_oracle_predictions_df(
    n_samples: int,
    mode: OracleMode,
    prompts: Sequence[str] = ("P1", "P2", "P3"),
    domain: str = "logic",
) -> Any:
    """Membentuk prediksi oracle untuk uji sifat bias posisi.

    Args:
        n_samples (int): Jumlah sampel unik.
        mode (OracleMode): Pola keputusan oracle.
        prompts (Sequence[str]): Daftar ID prompt.
        domain (str): Nama domain seluruh baris.

    Returns:
        Any: DataFrame prediksi sesuai mode oracle yang dipilih.
    """
    import pandas as pd

    rows: List[Dict[str, object]] = []
    for sample_id in range(1, n_samples + 1):
        human_logical = 1 if sample_id % 2 == 1 else 2
        for prompt_id in prompts:
            for position in ("AB", "BA"):
                if mode == "content_resp1":
                    logical_dec = 1
                    parsed = "A" if position == "AB" else "B"
                elif mode == "primacy_a":
                    parsed = "A"
                    logical_dec = 1 if position == "AB" else 2
                elif mode == "recency_b":
                    parsed = "B"
                    logical_dec = 2 if position == "AB" else 1
                else:
                    logical_dec = human_logical
                    if position == "AB":
                        parsed = "A" if human_logical == 1 else "B"
                    else:
                        parsed = "B" if human_logical == 1 else "A"
                rows.append(
                    make_pred_row(
                        sample_id=sample_id,
                        domain=domain,
                        prompt_id=prompt_id,
                        position=position,
                        parsed=parsed,
                        logical_dec=logical_dec,
                        logical_hum=human_logical,
                    )
                )
    return pd.DataFrame(rows)


def write_synthetic_jsonl_records(
    out_file: Path,
    df_eval: Any,
    seed: int,
    invalid_every: int = 0,
    perfect: bool = False,
    use_exact_human_pref: bool = True,
) -> None:
    """Menulis berkas JSONL output inference sintetis.

    Args:
        out_file (Path): Lokasi berkas JSONL output.
        df_eval (Any): Dataset evaluasi sumber tugas.
        seed (int): Seed acak untuk simulasi keputusan.
        invalid_every (int): Sisipkan output invalid tiap N baris jika bernilai lebih dari nol.
        perfect (bool): Jika True, keputusan selalu sesuai acuan.
        use_exact_human_pref (bool): Jika False, label manusia selalu ditulis sebagai ``A``.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as handle:
        for idx, task in enumerate(build_evaluation_tasks(df_eval)):
            winner = resolve_human_winner(task["row"])
            human = winner if task["position"] == "AB" else flip_candidate_label(winner)
            if invalid_every > 0 and idx % invalid_every == 0:
                choice = "Tidak yakin"
            elif perfect:
                choice = human
            else:
                choice = human if rng.random() < 0.72 else flip_candidate_label(human)
            rec = {
                "sample_id": task["sample_id"],
                "domain": str(task["row"]["domain"]),
                "prompt_id": task["prompt_id"],
                "position": task["position"],
                "human_preference": human if use_exact_human_pref else "A",
                "raw_output": choice,
                "runtime_sec": 0.1,
                "output_tokens": 1,
                "tps": 10.0,
            }
            handle.write(json.dumps(rec) + "\n")
