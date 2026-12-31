"""Menyiapkan dan menutup logger.

Mencatat log ke stdout dan berkas log per run dengan zona
waktu opsional serta berkas terpisah untuk log ERROR.
"""

import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from qwen3_eval.config.schemas import LoggingConfig

_SAFE_RUN_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def _resolve_tz(tz_name: str) -> Optional[ZoneInfo]:
    """Mengembalikan ``ZoneInfo`` jika nama zona valid."""
    if not tz_name:
        return None
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return None


def _sanitize_run_name(raw_name: str) -> str:
    """Menyaring karakter ilegal dari nama run untuk nama berkas."""
    cleaned = _SAFE_RUN_PATTERN.sub("_", raw_name).strip("._")
    return cleaned or "run"


class _TimezoneFormatter(logging.Formatter):
    """Memformat waktu log sesuai zona waktu tertentu."""

    def __init__(self, fmt: str, datefmt: str, tz: Optional[ZoneInfo]) -> None:
        """Menyiapkan formatter dengan zona waktu opsional."""
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._tz = tz

    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:
        """Memformat timestamp ``LogRecord`` sesuai zona."""
        dt = datetime.fromtimestamp(record.created, tz=self._tz)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S")


def _parse_level(level: int | str) -> int:
    """Mengonversi level log teks atau angka menjadi integer."""
    if isinstance(level, int):
        return level
    return int(getattr(logging, str(level).upper(), logging.INFO))


def close_logger_handlers(logger: logging.Logger) -> None:
    """Menutup dan menghapus semua handler logger setelah flush.

    Args:
        logger (logging.Logger): Logger yang akan dibersihkan.
    """
    for handler in list(logger.handlers):
        try:
            handler.flush()
        except OSError:
            pass
        handler.close()
        logger.removeHandler(handler)


def setup_logger(
    name: str = "qwen3_eval",
    log_dir: Optional[Path] = None,
    run_name: Optional[str] = None,
    logging_config: Optional[LoggingConfig] = None,
    level: Optional[int | str] = None,
) -> logging.Logger:
    """Menyiapkan logger untuk stdout dan berkas log opsional.

    Handler lama pada nama logger yang sama ditutup terlebih dahulu agar baris log tidak tercetak ganda.

    Args:
        name (str): Nama logger Python.
        log_dir (Optional[Path]): Direktori dasar berkas log.
        run_name (Optional[str]): Label run pada nama berkas.
        logging_config (Optional[LoggingConfig]): Konfigurasi format dan pemisahan log.
        level (Optional[int | str]): Override level log.

    Returns:
        logging.Logger: Logger yang siap digunakan.
    """
    resolved_level = _parse_level(
        level if level is not None else (logging_config.level if logging_config else logging.INFO)
    )
    tz_name = logging_config.timezone if logging_config else os.environ.get("LOG_TIMEZONE", "").strip()
    tz = _resolve_tz(tz_name)
    now = datetime.now(tz=tz)

    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    formatter = _TimezoneFormatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        tz=tz,
    )

    close_logger_handlers(logger)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        ts_fmt = logging_config.timestamp_format if logging_config else "%Y%m%d_%H%M%S"
        date_sub = logging_config.date_subfolder if logging_config else True
        fn_pat = logging_config.filename_pattern if logging_config else "{run_name}_{timestamp}.log"
        err_pat = logging_config.error_filename_pattern if logging_config else "{run_name}_{timestamp}_errors.log"
        split_err = logging_config.separate_error_log if logging_config else True

        safe_run = _sanitize_run_name(run_name or name.split(".")[-1])
        timestamp = now.strftime(ts_fmt)
        target_dir = (log_dir / now.strftime("%Y-%m-%d")) if date_sub else log_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        run_log_path = target_dir / fn_pat.format(run_name=safe_run, timestamp=timestamp)
        file_handler = logging.FileHandler(run_log_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        if split_err:
            err_log_path = target_dir / err_pat.format(run_name=safe_run, timestamp=timestamp)
            err_handler = logging.FileHandler(err_log_path, encoding="utf-8", delay=True)
            err_handler.setLevel(logging.ERROR)
            err_handler.setFormatter(formatter)
            logger.addHandler(err_handler)

        logger.info(
            "log_init | run_id=%s_%s | tz=%s | path=%s",
            safe_run,
            timestamp,
            tz_name or "local",
            run_log_path,
        )

    return logger
