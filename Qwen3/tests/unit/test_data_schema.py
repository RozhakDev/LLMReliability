"""Menguji aturan validasi skema dataset evaluasi."""

import logging
from typing import Callable

import pandas as pd
import pytest

from qwen3_eval.config import ExperimentConfig
from qwen3_eval.data import validate_dataset_schema

pytestmark = pytest.mark.unit


def test_validate_dataset_schema_accepts_valid_df(
    make_eval_df: Callable[[int], pd.DataFrame],
    qwen3_config: ExperimentConfig,
    test_logger: logging.Logger,
) -> None:
    """Memastikan DataFrame lengkap dan bersih lolos validasi."""
    df = make_eval_df(4)
    assert validate_dataset_schema(df, test_logger, dataset_config=qwen3_config.dataset) is True


def test_validate_dataset_schema_rejects_missing_column(
    make_eval_df: Callable[[int], pd.DataFrame],
    qwen3_config: ExperimentConfig,
    test_logger: logging.Logger,
) -> None:
    """Memastikan data tanpa kolom wajib gagal validasi."""
    df = make_eval_df(3).drop(columns=["actual_score"])
    assert validate_dataset_schema(df, test_logger, dataset_config=qwen3_config.dataset) is False


def test_validate_dataset_schema_rejects_null_values(
    make_eval_df: Callable[[int], pd.DataFrame],
    qwen3_config: ExperimentConfig,
    test_logger: logging.Logger,
) -> None:
    """Memastikan nilai null pada kolom wajib ditolak."""
    df = make_eval_df(3)
    df.loc[1, "domain"] = None
    assert validate_dataset_schema(df, test_logger, dataset_config=qwen3_config.dataset) is False


@pytest.mark.parametrize("text_col", ["input", "response_1", "response_2"])
def test_validate_dataset_schema_rejects_blank_text(
    make_eval_df: Callable[[int], pd.DataFrame],
    qwen3_config: ExperimentConfig,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
    text_col: str,
) -> None:
    """Memastikan kolom teks berisi spasi kosong saja ditolak."""
    df = make_eval_df(3)
    df.loc[0, text_col] = "   \t\n"
    with caplog.at_level(logging.ERROR, logger=test_logger.name):
        assert validate_dataset_schema(df, test_logger, dataset_config=qwen3_config.dataset) is False
    assert f"schema_invalid | reason=empty_text | col={text_col}" in caplog.text


def test_validate_dataset_schema_accepts_empty_df_and_custom_columns(
    qwen3_config: ExperimentConfig,
    test_logger: logging.Logger,
) -> None:
    """Memastikan tabel kosong dan override kolom tetap valid."""
    empty_df = pd.DataFrame(columns=list(qwen3_config.dataset.required_columns))
    assert validate_dataset_schema(empty_df, test_logger, dataset_config=qwen3_config.dataset) is True

    custom_df = pd.DataFrame([{"id": 1, "prompt": "Halo"}])
    assert (
        validate_dataset_schema(
            custom_df,
            test_logger,
            dataset_config=qwen3_config.dataset,
            required_columns=("id", "prompt"),
            text_columns=("prompt",),
        )
        is True
    )
