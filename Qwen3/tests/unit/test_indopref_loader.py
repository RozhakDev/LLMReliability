"""Menguji pemuatan, cache, deduplikasi, dan sampling dataset."""

import importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

import pandas as pd
import pytest
from tests.support.fakes import ensure_datasets_stub

from qwen3_eval.config import ExperimentConfig, ExperimentPaths

pytestmark = pytest.mark.unit


def _import_loader_with_datasets_stub(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Mengimpor loader dataset memakai stub ``datasets``."""
    ensure_datasets_stub(monkeypatch)
    return importlib.import_module("qwen3_eval.data.indopref_loader")


def _make_config_with_thresholds(
    qwen3_config: ExperimentConfig,
    min_raw: int,
    min_silver: int,
) -> ExperimentConfig:
    """Membuat salinan konfigurasi dengan ambang baris kustom."""
    new_ds = qwen3_config.dataset.model_copy(
        update={"min_raw_records": min_raw, "min_silver_records": min_silver}
    )
    return replace(qwen3_config, dataset=new_ds)


def test_prepare_dataset_rejects_non_positive_sample_size(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    monkeypatch: pytest.MonkeyPatch,
    test_logger,
) -> None:
    """Memastikan ``sample_size`` nol atau negatif ditolak."""
    loader = _import_loader_with_datasets_stub(monkeypatch)
    with pytest.raises(ValueError, match="sample_size must be >= 1"):
        loader.prepare_evaluation_dataset(qwen3_paths, test_logger, config=qwen3_config, sample_size=0)


def test_prepare_dataset_uses_valid_silver_cache_without_fetching(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    test_logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan cache valid dipakai tanpa mengunduh ulang."""
    loader = _import_loader_with_datasets_stub(monkeypatch)
    cfg = _make_config_with_thresholds(qwen3_config, min_raw=5, min_silver=6)
    df_silver = make_eval_df(6)
    qwen3_paths.eval_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_silver.to_parquet(qwen3_paths.eval_parquet_path, index=False)

    with (
        patch.object(loader, "load_dataset") as mock_load,
        caplog.at_level("INFO", logger=test_logger.name),
    ):
        result = loader.prepare_evaluation_dataset(qwen3_paths, test_logger, config=cfg)

    mock_load.assert_not_called()
    assert len(result) == 6
    assert "dataset_cache_hit | split=eval | rows=6" in caplog.text


def test_prepare_dataset_rejects_corrupt_schema_in_silver_cache(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    test_logger,
) -> None:
    """Memastikan cache berskema rusak melempar ``ValueError``."""
    loader = _import_loader_with_datasets_stub(monkeypatch)
    cfg = _make_config_with_thresholds(qwen3_config, min_raw=5, min_silver=6)
    df_bad = make_eval_df(6).drop(columns=["actual_score"])
    df_bad.to_parquet(qwen3_paths.eval_parquet_path, index=False)

    with pytest.raises(ValueError, match="Cached Silver dataset failed schema verification"):
        loader.prepare_evaluation_dataset(qwen3_paths, test_logger, config=cfg)


def test_prepare_dataset_recovers_from_corrupt_parquet_caches_and_deduplicates(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    test_logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan cache rusak dipulihkan dan duplikat dihapus."""
    loader = _import_loader_with_datasets_stub(monkeypatch)
    cfg = _make_config_with_thresholds(qwen3_config, min_raw=6, min_silver=6)
    qwen3_paths.eval_parquet_path.write_bytes(b"not-a-valid-parquet")
    qwen3_paths.raw_parquet_path.write_bytes(b"not-a-valid-parquet")

    df_unique = make_eval_df(6)
    df_fetched = pd.concat([df_unique, df_unique.iloc[:3]], ignore_index=True)
    fake_dataset = SimpleNamespace(to_pandas=lambda: df_fetched)

    with (
        patch.object(loader, "load_dataset", return_value=fake_dataset) as mock_load,
        caplog.at_level("INFO", logger=test_logger.name),
    ):
        result = loader.prepare_evaluation_dataset(qwen3_paths, test_logger, config=cfg)

    mock_load.assert_called_once()
    assert len(result) == 6
    assert result["original_id"].nunique() == 6
    assert qwen3_paths.raw_parquet_path.is_file()
    assert qwen3_paths.eval_parquet_path.is_file()
    assert "dataset_cache_corrupt | split=eval" in caplog.text
    assert "dataset_cache_corrupt | split=raw" in caplog.text
    assert "dataset_dedup | raw=9 | removed=3 | unique=6" in caplog.text
    assert "mode=full_census" in caplog.text


def test_prepare_dataset_stratified_subsample_and_raw_cache_threshold(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    test_logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan sampling terstratifikasi dan batas cache mentah."""
    loader = _import_loader_with_datasets_stub(monkeypatch)
    cfg = _make_config_with_thresholds(qwen3_config, min_raw=12, min_silver=12)
    df_too_small = make_eval_df(12)
    df_too_small.to_parquet(qwen3_paths.raw_parquet_path, index=False)

    df_full = make_eval_df(18)
    fake_dataset = SimpleNamespace(to_pandas=lambda: df_full)

    with (
        patch.object(loader, "load_dataset", return_value=fake_dataset) as mock_load,
        caplog.at_level("INFO", logger=test_logger.name),
    ):
        sub_first = loader.prepare_evaluation_dataset(qwen3_paths, test_logger, config=cfg, sample_size=6)

    mock_load.assert_called_once()
    assert len(sub_first) == 6
    assert sub_first["domain"].value_counts().to_dict() == {
        "SHP-AskEngineers": 2,
        "SHP-AskHistorians": 2,
        "SHP-AskScience": 2,
    }
    assert "dataset_cache_invalid | split=raw | rows=12 | min_rows=12" in caplog.text
    assert "mode=subsample_stratified" in caplog.text

    with patch.object(loader, "load_dataset") as mock_reload:
        sub_second = loader.prepare_evaluation_dataset(qwen3_paths, test_logger, config=cfg, sample_size=9)

    mock_reload.assert_not_called()
    assert len(sub_second) == 9
    assert sub_second["original_id"].nunique() == 9


def test_prepare_dataset_force_regenerate_and_raw_schema_failure(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    test_logger,
) -> None:
    """Memastikan unduh ulang paksa memvalidasi skema mentah."""
    loader = _import_loader_with_datasets_stub(monkeypatch)
    cfg = _make_config_with_thresholds(qwen3_config, min_raw=5, min_silver=6)
    df_good = make_eval_df(6)
    df_good.to_parquet(qwen3_paths.eval_parquet_path, index=False)

    df_invalid = make_eval_df(6)
    df_invalid.loc[0, "input"] = "   "
    fake_dataset = SimpleNamespace(to_pandas=lambda: df_invalid)

    with (
        patch.object(loader, "load_dataset", return_value=fake_dataset) as mock_load,
        pytest.raises(ValueError, match="Raw Bronze dataset failed schema verification"),
    ):
        loader.prepare_evaluation_dataset(
            qwen3_paths,
            test_logger,
            config=cfg,
            force_regenerate=True,
        )

    mock_load.assert_called_once()
    assert Path(qwen3_paths.eval_parquet_path).is_file()
