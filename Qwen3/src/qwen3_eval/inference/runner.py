"""Menjalankan inference model dengan checkpointing dan resume.

Modul ini mengelola pemuatan model, eksekusi tugas berurutan ke berkas JSONL secara bertahap, pencatatan
progres serta ETA, dan pembersihan memori VRAM maupun cache model setelah selesai.
"""

import gc
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import torch

from qwen3_eval.config import ExperimentConfig, ExperimentPaths, ModelSpec
from qwen3_eval.data.labels import order_candidates
from qwen3_eval.inference.tasks import build_evaluation_tasks, load_processed_combinations
from qwen3_eval.models.loader import load_model_and_tokenizer
from qwen3_eval.models.runtime_utils import resolve_input_device, resolve_pad_token_id
from qwen3_eval.prompts.chat_formatter import prepare_model_inputs
from qwen3_eval.prompts.templates import format_prompt
from qwen3_eval.utils.cache import cleanup_hf_model_cache, purge_other_hf_caches
from qwen3_eval.utils.gpu import clear_gpu_memory, log_hardware_status, resolve_torch_dtype


@dataclass(frozen=True)
class _InferenceRuntime:
    """Menyimpan konteks runtime untuk satu sesi inference."""

    model: Any
    tokenizer: Any
    spec: ModelSpec
    cfg: ExperimentConfig
    device: torch.device
    dtype: torch.dtype
    pad_token_id: int
    max_new_tokens: int


def _resolve_run_settings(
    cfg: ExperimentConfig,
    max_new_tokens: Optional[int],
    log_interval: Optional[int],
    cleanup_cache_after: Optional[bool],
    max_tasks: Optional[int],
) -> Tuple[int, int, bool, int]:
    """Menentukan dan memvalidasi parameter eksekusi inference."""
    if max_tasks is not None and max_tasks < 1:
        raise ValueError(f"max_tasks must be >= 1 when specified, got {max_tasks}.")
    inf = cfg.inference
    max_toks = max_new_tokens if max_new_tokens is not None else inf.max_new_tokens
    log_every = log_interval if log_interval is not None else inf.log_interval
    if max_toks < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_toks}.")
    if log_every < 1:
        raise ValueError(f"log_interval must be >= 1, got {log_every}.")
    do_cleanup = cleanup_cache_after if cleanup_cache_after is not None else inf.cleanup_cache_after
    return max_toks, log_every, do_cleanup, max(inf.gc_interval, 1)


def _run_single_task(task: Dict[str, Any], runtime: _InferenceRuntime) -> Dict[str, Any]:
    """Menjalankan inference satu tugas dan menyusun record."""
    row = task["row"]
    position = str(task["position"])
    resp_a, resp_b, current_human = order_candidates(row, position)

    step_start = time.time()
    user_prompt = format_prompt(
        str(row["input"]),
        resp_a,
        resp_b,
        str(task["prompt_id"]),
        runtime.cfg.prompts_config_path,
    )
    inputs = prepare_model_inputs(
        runtime.tokenizer,
        user_prompt,
        runtime.spec,
        runtime.device,
        runtime.cfg.prompts_config_path,
    )
    prompt_len = int(inputs["input_ids"].shape[1])

    outputs = runtime.model.generate(
        **inputs,
        max_new_tokens=runtime.max_new_tokens,
        do_sample=runtime.cfg.inference.do_sample,
        pad_token_id=runtime.pad_token_id,
    )
    gen_tokens = outputs[0][prompt_len:]
    raw_out = str(runtime.tokenizer.decode(gen_tokens, skip_special_tokens=True))
    runtime_sec = round(time.time() - step_start, 2)
    n_toks = int(len(gen_tokens))
    del inputs, outputs, gen_tokens

    return {
        "sample_id": int(task["sample_id"]),
        "domain": str(row["domain"]),
        "prompt_id": str(task["prompt_id"]),
        "position": position,
        "human_preference": current_human,
        "raw_output": raw_out,
        "runtime_sec": runtime_sec,
        "output_tokens": n_toks,
        "tps": round(n_toks / runtime_sec, 2) if runtime_sec > 0 else 0.0,
        "model_key": runtime.spec.key,
        "model_id": runtime.spec.hf_id,
        "dtype": str(runtime.dtype).replace("torch.", ""),
    }


def _execute_pending_tasks(
    pending: List[Dict[str, Any]],
    total_tasks: int,
    already_done: int,
    out_file: Path,
    processed: Set[Tuple[int, str, str]],
    runtime: _InferenceRuntime,
    log_every: int,
    gc_every: int,
    logger: logging.Logger,
) -> None:
    """Menjalankan daftar tugas tertunda dan menulis ke JSONL."""
    step, session_start = already_done, time.time()
    with torch.no_grad():
        for idx, task in enumerate(pending, start=1):
            step += 1
            rec = _run_single_task(task, runtime)
            with open(out_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
            processed.add((rec["sample_id"], rec["prompt_id"], rec["position"]))

            if (step % log_every == 0) or (idx >= len(pending)):
                elapsed = time.time() - session_start
                eta_min = ((len(pending) - idx) * (elapsed / max(idx, 1))) / 60.0
                logger.info(
                    "infer_progress | model=%s | pct=%.1f | step=%d/%d | id=%d"
                    " | prompt=%s | pos=%s | tps=%.2f | eta_min=%.1f",
                    runtime.spec.key,
                    (step / total_tasks) * 100.0,
                    step,
                    total_tasks,
                    rec["sample_id"],
                    rec["prompt_id"],
                    rec["position"],
                    rec["tps"],
                    eta_min,
                )

            if idx % gc_every == 0 or idx >= len(pending):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def run_inference(
    spec: ModelSpec,
    df_eval: pd.DataFrame,
    paths: ExperimentPaths,
    logger: logging.Logger,
    config: Optional[ExperimentConfig] = None,
    max_new_tokens: Optional[int] = None,
    log_interval: Optional[int] = None,
    cleanup_cache_after: Optional[bool] = None,
    max_tasks: Optional[int] = None,
) -> Path:
    """Menjalankan inference seluruh tugas evaluasi yang tertunda.

    Hasil setiap tugas langsung ditambahkan ke berkas JSONL agar eksekusi dapat
    dilanjutkan kembali jika terputus. Cache model hanya dihapus jika
    ``cleanup_cache_after`` aktif dan seluruh kombinasi tugas telah selesai.

    Args:
        spec (ModelSpec): Spesifikasi model penilai.
        df_eval (pd.DataFrame): Dataset evaluasi bersih.
        paths (ExperimentPaths): Lokasi direktori hasil dan cache.
        logger (logging.Logger): Logger untuk mencatat progres.
        config (Optional[ExperimentConfig]): Konfigurasi aktif; memakai ``paths.config`` jika kosong.
        max_new_tokens (Optional[int]): Override batas token output model.
        log_interval (Optional[int]): Override interval log.
        cleanup_cache_after (Optional[bool]): Override aturan pembersihan cache model setelah selesai.
        max_tasks (Optional[int]): Batas jumlah tugas tertunda yang dijalankan pada sesi ini.

    Returns:
        Path: Lokasi berkas JSONL output inference.
    """
    cfg = config or paths.config
    max_toks, log_every, do_cleanup, gc_every = _resolve_run_settings(
        cfg,
        max_new_tokens,
        log_interval,
        cleanup_cache_after,
        max_tasks,
    )
    results_dir = paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / cfg.artifacts.output_jsonl

    processed = load_processed_combinations(out_file, logger=logger)
    all_tasks = build_evaluation_tasks(df_eval, cfg.evaluation.prompts, cfg.evaluation.positions)
    expected_keys = {t["key"] for t in all_tasks}
    pending_all = [t for t in all_tasks if t["key"] not in processed]
    already_done = len(all_tasks) - len(pending_all)
    pending = pending_all[:max_tasks] if max_tasks is not None else pending_all

    logger.info(
        "resume_status | model=%s | total=%d | done=%d | pending=%d",
        spec.key,
        len(all_tasks),
        already_done,
        len(pending),
    )
    if not pending:
        logger.info("infer_skip | model=%s | reason=already_done", spec.key)
        return out_file

    if do_cleanup:
        purge_other_hf_caches(spec.hf_id, paths.models_cache_dir, logger)
    log_hardware_status(logger, paths.models_cache_dir, cfg.inference.min_vram_gb, cfg.inference.min_disk_gb)
    dtype = resolve_torch_dtype(logger)

    model, tokenizer, completed_full = None, None, False
    try:
        model, tokenizer = load_model_and_tokenizer(spec, paths.models_cache_dir, dtype, logger)
        runtime = _InferenceRuntime(
            model=model,
            tokenizer=tokenizer,
            spec=spec,
            cfg=cfg,
            device=resolve_input_device(model),
            dtype=dtype,
            pad_token_id=resolve_pad_token_id(tokenizer),
            max_new_tokens=max_toks,
        )
        _execute_pending_tasks(
            pending=pending,
            total_tasks=len(all_tasks),
            already_done=already_done,
            out_file=out_file,
            processed=processed,
            runtime=runtime,
            log_every=log_every,
            gc_every=gc_every,
            logger=logger,
        )
        completed_full = expected_keys.issubset(processed)
        done_count = len(expected_keys.intersection(processed))
        logger.info(
            "infer_done | model=%s | done=%d/%d | complete=%s",
            spec.key,
            done_count,
            len(all_tasks),
            completed_full,
        )
    finally:
        model, tokenizer = None, None
        clear_gpu_memory(logger=logger)
        if do_cleanup and completed_full:
            cleanup_hf_model_cache(spec.hf_id, paths.models_cache_dir, logger)
        elif do_cleanup:
            logger.info("hf_cache_kept | model=%s | reason=incomplete_run", spec.key)
    return out_file
