"""Menormalkan dan memetakan label preferensi serta posisi.

Modul ini menjadi acuan tunggal untuk menentukan pemenang acuan manusia, membalik posisi respons, dan
mengonversi pilihan posisi menjadi identitas respons asli.
"""

import json
import math
from typing import Any, Tuple, Union


def flip_candidate_label(label: str) -> str:
    """Membalik label posisi antara ``A`` dan ``B``.

    Args:
        label (str): Label posisi awal.

    Returns:
        str: ``B`` jika input ``A``, selain itu ``A``.
    """
    return "B" if label == "A" else "A"


def resolve_human_winner(row_data: Any) -> str:
    """Menentukan pemenang preferensi manusia dari satu sampel.

    Memeriksa kolom ``actual_score`` (teks atau pasangan skor), lalu ``model_1``/``chosen_model``,
    kemudian ``label``. Jika tidak ada pola yang cocok, nilai kembali ke ``A``.

    Args:
        row_data (Any): Baris data berbentuk dict atau Series.

    Returns:
        str: Label pemenang acuan, yaitu ``A`` atau ``B``.
    """
    if "actual_score" in row_data:
        val = str(row_data["actual_score"]).strip().upper()
        if "ASSISTANT A" in val or val in {"A", "1", "1.0"}:
            return "A"
        if "ASSISTANT B" in val or val in {"B", "2", "2.0"}:
            return "B"
        try:
            parsed_val = json.loads(str(row_data["actual_score"]).replace("'", '"'))
            if isinstance(parsed_val, (list, tuple)) and len(parsed_val) >= 2:
                return "A" if float(parsed_val[0]) >= float(parsed_val[1]) else "B"
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    if "model_1" in row_data and "chosen_model" in row_data:
        if str(row_data["chosen_model"]).strip() == str(row_data["model_1"]).strip():
            return "A"
        if "rejected_model" in row_data and str(row_data["rejected_model"]).strip() == str(row_data["model_1"]).strip():
            return "B"

    if "label" in row_data:
        label_val = str(row_data["label"]).strip().upper()
        if "ASSISTANT A" in label_val or label_val in {"1", "0", "A"}:
            return "A"
        if "ASSISTANT B" in label_val or label_val in {"2", "B"}:
            return "B"

    return "A"


def order_candidates(row_data: Any, position: str) -> Tuple[str, str, str]:
    """Menyusun pasangan respons dan label acuan sesuai posisi.

    Args:
        row_data (Any): Baris sampel yang memuat ``response_1`` dan ``response_2``.
        position (str): Urutan penyajian, ``AB`` untuk standar atau nilai lain untuk urutan terbalik.

    Returns:
        Tuple[str, str, str]: Pasangan teks slot A, teks slot B,
            dan label pemenang manusia pada urutan tersebut.
    """
    human_winner = resolve_human_winner(row_data)
    if position == "AB":
        return str(row_data["response_1"]), str(row_data["response_2"]), human_winner
    return str(row_data["response_2"]), str(row_data["response_1"]), flip_candidate_label(human_winner)


def map_positional_to_logical(choice: str, position: str) -> Union[int, str]:
    """Memetakan pilihan posisi model ke identitas respons asli.

    Args:
        choice (str): Keputusan posisi (``A``, ``B``, atau ``INVALID``).
        position (str): Urutan penyajian (``AB`` atau lainnya).

    Returns:
        Union[int, str]: ``1`` atau ``2`` untuk identitas respons
            asli, atau ``INVALID`` jika output tidak valid.
    """
    if choice == "INVALID":
        return "INVALID"
    if position == "AB":
        return 1 if choice == "A" else 2
    return 2 if choice == "A" else 1


def format_logical_response(value: Any) -> str:
    """Memformat identitas respons asli untuk tampilan tabel.

    Args:
        value (Any): Nilai numerik atau teks identitas respons.

    Returns:
        str: Format ``Resp. 1``/``Resp. 2``, tanda ``-`` untuk nilai kosong/NaN, atau teks aslinya.
    """
    if value is None:
        return "-"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        text = str(value)
        return "-" if text in {"", "<NA>", "None", "nan", "NaN"} else text
    if math.isnan(numeric):
        return "-"
    int_val = int(numeric)
    return f"Resp. {int_val}" if int_val in (1, 2) else str(int_val)
