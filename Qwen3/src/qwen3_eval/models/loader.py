"""Memuat LLM dan tokenizer dari Hugging Face Hub."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from qwen3_eval.config.schemas import ModelSpec
from qwen3_eval.models.runtime_utils import (
    configure_deterministic_generation,
    resolve_input_device,
    warn_if_offloaded,
)


def _resolve_active_hf_token() -> Optional[str]:
    """Mengambil token aktif dari Hub atau variabel lingkungan."""
    try:
        from huggingface_hub import get_token as hf_get_token

        hub_token = hf_get_token()
        if hub_token and str(hub_token).strip():
            return str(hub_token).strip()
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    env_token = os.environ.get("HF_TOKEN", "").strip()
    return env_token or None


def _resolve_hf_username(token: Optional[str]) -> str:
    """Mengambil nama akun Hub aktif untuk kebutuhan diagnostik."""
    try:
        from huggingface_hub import whoami as hf_whoami

        info = hf_whoami(token=token) if token else hf_whoami()
        if isinstance(info, dict) and info.get("name"):
            return str(info["name"])
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    return "unauthenticated"


def _build_hf_load_kwargs(
    cache_dir: Path,
    trust_remote_code: bool,
    hf_token: Optional[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Menyusun argumen pemuatan tokenizer atau model Hub."""
    kwargs: Dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "trust_remote_code": trust_remote_code,
    }
    if extra:
        kwargs.update(extra)
    if hf_token:
        kwargs["token"] = hf_token
    return kwargs


def _from_pretrained_16bit(hf_id: str, dtype: torch.dtype, **kwargs: Any) -> Any:
    """Memuat bobot 16-bit dengan fallback argumen ``torch_dtype``."""
    try:
        return AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, **kwargs)


def load_tokenizer_only(spec: ModelSpec, cache_dir: Path) -> Any:
    """Memuat tokenizer tanpa mengunduh weights model.

    Args:
        spec (ModelSpec): Spesifikasi model target.
        cache_dir (Path): Direktori cache lokal.

    Returns:
        Any: Tokenizer yang dimuat.
    """
    hf_logging.disable_progress_bar()
    hf_token = _resolve_active_hf_token()
    tok_kwargs = _build_hf_load_kwargs(cache_dir, spec.trust_remote_code, hf_token)
    return AutoTokenizer.from_pretrained(spec.hf_id, **tok_kwargs)


def load_model_and_tokenizer(
    spec: ModelSpec,
    cache_dir: Path,
    dtype: torch.dtype,
    logger: logging.Logger,
) -> Tuple[Any, Any]:
    """Memuat LLM dan tokenizer untuk mode evaluasi.

    Model diatur ke mode ``eval()``, greedy decoding diaktifkan, dan warning dicatat jika ada
    modul model yang ter-offload atau akses repositori ditolak.

    Args:
        spec (ModelSpec): Spesifikasi model target.
        cache_dir (Path): Direktori cache model.
        dtype (torch.dtype): dtype pemuatan weights.
        logger (logging.Logger): Logger untuk mencatat status.

    Returns:
        Tuple[Any, Any]: Pasangan objek model dan tokenizer.
    """
    hf_logging.disable_progress_bar()
    hf_token = _resolve_active_hf_token()
    logger.info(
        "model_load_start | model=%s | hf_id=%s | est_vram_gb=%.1f",
        spec.key,
        spec.hf_id,
        spec.estimated_vram_gb,
    )

    try:
        tok_kwargs = _build_hf_load_kwargs(cache_dir, spec.trust_remote_code, hf_token)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, **tok_kwargs)

        load_kwargs = _build_hf_load_kwargs(cache_dir, spec.trust_remote_code, hf_token, extra={"device_map": "auto"})
        logger.info("model_weights_load | cls=AutoModelForCausalLM | dtype=%s | path=%s", dtype, cache_dir)
        model = _from_pretrained_16bit(spec.hf_id, dtype, **load_kwargs)
        model.eval()
        configure_deterministic_generation(model, logger=logger)
    except Exception as exc:
        if any(tok in str(exc).lower() for tok in ("401", "403", "gated", "restricted", "access")):
            hf_user = _resolve_hf_username(hf_token)
            logger.error(
                "hf_access_denied | hf_id=%s | hf_user=%s | url=https://huggingface.co/%s"
                " | action=check_hf_token_permissions",
                spec.hf_id,
                hf_user,
                spec.hf_id,
            )
        raise

    warn_if_offloaded(model, spec.key, logger)
    if torch.cuda.is_available():
        alloc_gb = torch.cuda.memory_allocated() / (1024**3)
        res_gb = torch.cuda.memory_reserved() / (1024**3)
        logger.info(
            "model_loaded | model=%s | device=%s | dtype=%s | alloc_gb=%.2f | res_gb=%.2f",
            spec.key,
            resolve_input_device(model),
            getattr(model, "dtype", dtype),
            alloc_gb,
            res_gb,
        )
    else:
        logger.info("model_loaded | model=%s | device=cpu", spec.key)
    return model, tokenizer
