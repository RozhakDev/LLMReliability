"""Menyusun tabel dan teks pratinjau prompt serta chat template."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from qwen3_eval.config.schemas import ModelSpec
from qwen3_eval.config.settings import load_experiment_config
from qwen3_eval.data.labels import order_candidates
from qwen3_eval.prompts.chat_formatter import build_chat_messages, format_chat_text
from qwen3_eval.prompts.templates import format_prompt


def _count_token_ids(input_ids: Any) -> int:
    """Menghitung jumlah token dari tensor atau daftar ID."""
    if hasattr(input_ids, "shape"):
        shape = tuple(input_ids.shape)
        return int(shape[-1]) if shape else 0
    if isinstance(input_ids, (list, tuple)):
        if not input_ids:
            return 0
        first = input_ids[0]
        if isinstance(first, (list, tuple)):
            return len(first)
        return len(input_ids)
    return int(len(input_ids))


def build_prompt_inspection_table(
    row_data: Any,
    spec: ModelSpec,
    tokenizer: Optional[Any] = None,
    prompts: Optional[Sequence[str]] = None,
    positions: Optional[Sequence[str]] = None,
    prompts_config_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Membentuk matriks inspeksi kombinasi prompt dan posisi.

    Jika ``tokenizer`` diberikan, tabel juga menyertakan kolom
    jumlah token hasil penerapan template chat.

    Args:
        row_data (Any): Baris sampel yang akan diinspeksi.
        spec (ModelSpec): Spesifikasi model aktif.
        tokenizer (Optional[Any]): Tokenizer opsional.
        prompts (Optional[Sequence[str]]): Override daftar ID prompt dari konfigurasi default.
        positions (Optional[Sequence[str]]): Override daftar urutan posisi dari konfigurasi default.
        prompts_config_path (Optional[Union[str, Path]]): Lokasi berkas YAML prompt opsional.

    Returns:
        pd.DataFrame: Ringkasan pemetaan slot, label acuan, panjang karakter, dan jumlah token opsional.
    """
    if prompts is None or positions is None:
        ev = load_experiment_config().evaluation
        resolved_prompts = prompts if prompts is not None else ev.prompts
        resolved_positions = positions if positions is not None else ev.positions
    else:
        resolved_prompts = prompts
        resolved_positions = positions

    input_txt = str(row_data["input"])
    records: List[Dict[str, object]] = []
    for p_id in resolved_prompts:
        for pos in resolved_positions:
            pos_str = str(pos)
            resp_a, resp_b, pos_target = order_candidates(row_data, pos_str)
            slot_a_src, slot_b_src = (
                ("response_1 (Jawaban 1)", "response_2 (Jawaban 2)")
                if pos_str == "AB"
                else ("response_2 (Jawaban 2)", "response_1 (Jawaban 1)")
            )
            user_prompt = format_prompt(input_txt, resp_a, resp_b, str(p_id), prompts_config_path)
            row_entry: Dict[str, object] = {
                "Prompt": str(p_id),
                "Position": pos_str,
                "Isi RESPONS A": slot_a_src,
                "Isi RESPONS B": slot_b_src,
                "Label Acuan Posisi": pos_target,
                "User Prompt Chars": len(user_prompt),
            }
            if tokenizer is not None:
                chat_text = format_chat_text(tokenizer, user_prompt, spec, prompts_config_path)
                encoded = tokenizer(chat_text, add_special_tokens=False)
                row_entry["Chat Template Tokens"] = _count_token_ids(encoded["input_ids"])
            records.append(row_entry)

    return pd.DataFrame(records)


def render_chat_inspection_text(
    row_data: Any,
    prompt_id: str,
    position: str,
    spec: ModelSpec,
    tokenizer: Optional[Any] = None,
    prompts_config_path: Optional[Union[str, Path]] = None,
) -> str:
    """Menampilkan teks akhir prompt setelah format chat.

    Jika ``tokenizer`` tidak tersedia, mengembalikan format teks
    sederhana dengan label ``[SYSTEM]`` dan ``[USER]``.

    Args:
        row_data (Any): Baris sampel yang diperiksa.
        prompt_id (str): Identitas variasi prompt.
        position (str): Urutan posisi respons.
        spec (ModelSpec): Spesifikasi model aktif.
        tokenizer (Optional[Any]): Tokenizer opsional.
        prompts_config_path (Optional[Union[str, Path]]): Lokasi berkas YAML prompt opsional.

    Returns:
        str: Teks pesan chat yang siap dibaca.
    """
    resp_a, resp_b, _ = order_candidates(row_data, position)
    user_prompt = format_prompt(str(row_data["input"]), resp_a, resp_b, prompt_id, prompts_config_path)
    if tokenizer is not None:
        return format_chat_text(tokenizer, user_prompt, spec, prompts_config_path)

    msgs = build_chat_messages(user_prompt, prompts_config_path=prompts_config_path)
    return f"[SYSTEM]\n{msgs[0]['content']}\n\n[USER]\n{msgs[1]['content']}"


def build_chat_template_preview_table(
    row_data: Any,
    prompt_id: str,
    spec: ModelSpec,
    positions: Optional[Sequence[str]] = None,
    tokenizer: Optional[Any] = None,
    prompts_config_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Membentuk tabel pratinjau template chat lintas posisi.

    Args:
        row_data (Any): Baris sampel yang diperiksa.
        prompt_id (str): Identitas variasi prompt.
        spec (ModelSpec): Spesifikasi model aktif.
        positions (Optional[Sequence[str]]): Override daftar urutan posisi dari konfigurasi default.
        tokenizer (Optional[Any]): Tokenizer opsional.
        prompts_config_path (Optional[Union[str, Path]]): Lokasi berkas YAML prompt opsional.

    Returns:
        pd.DataFrame: Tabel berisi kondisi, panjang karakter, dan teks hasil render chat template.
    """
    resolved_positions = positions if positions is not None else load_experiment_config().evaluation.positions
    rows: List[Dict[str, object]] = []
    for pos in resolved_positions:
        pos_str = str(pos)
        rendered = render_chat_inspection_text(
            row_data=row_data,
            prompt_id=prompt_id,
            position=pos_str,
            spec=spec,
            tokenizer=tokenizer,
            prompts_config_path=prompts_config_path,
        )
        rows.append(
            {
                "Kondisi": f"{prompt_id}_{pos_str}",
                "Panjang Karakter": len(rendered),
                "Chat Template": rendered,
            }
        )
    return pd.DataFrame(rows)
