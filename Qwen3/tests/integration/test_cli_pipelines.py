"""Menguji alur eksekusi CLI penyiapan data dan pipeline."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest.mock import patch

import pandas as pd
import pytest
from tests.support.fakes import ensure_datasets_stub

pytestmark = pytest.mark.integration


def _import_cli_module(project_dir: Path, name: str):
    """Mengimpor skrip CLI dari direktori ``scripts`` proyek."""
    scripts_dir = str(project_dir / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return __import__(name)


def test_run_pipeline_dispatches_eval_and_plot_stages_using_cached_parquet(
    project_dir: Path,
    qwen3_config,
    qwen3_paths,
    make_eval_df: Callable[[int], pd.DataFrame],
    test_logger: logging.Logger,
) -> None:
    """Memastikan tahap eval dan plot memakai cache Parquet."""
    run_pipeline = _import_cli_module(project_dir, "run_pipeline")
    df_eval = make_eval_df(3)
    df_eval.to_parquet(qwen3_paths.eval_parquet_path, index=False)
    fake_artifacts = SimpleNamespace(results_dir=qwen3_paths.results_dir)
    spec = SimpleNamespace(key="qwen3_32b")

    with (
        patch.object(run_pipeline, "bootstrap_environment", return_value=(qwen3_config, qwen3_paths)),
        patch.object(run_pipeline, "load_model_spec", return_value=spec),
        patch.object(run_pipeline, "setup_logger", return_value=test_logger),
        patch.object(run_pipeline, "close_logger_handlers") as mock_close,
        patch("qwen3_eval.metrics.reliability.evaluate_model", return_value=fake_artifacts) as mock_eval,
        patch("qwen3_eval.visualization.plotter.generate_evaluation_plots") as mock_plot,
        patch("qwen3_eval.inference.runner.run_inference") as mock_infer,
    ):
        rc_eval = run_pipeline.execute_pipeline(stage="eval")
        rc_plot = run_pipeline.execute_pipeline(stage="plot")

    assert rc_eval == 0
    assert rc_plot == 0
    mock_infer.assert_not_called()
    assert mock_eval.call_count == 2
    mock_plot.assert_called_once()
    assert mock_close.call_count == 4


def test_run_pipeline_logs_failure_and_closes_handlers(
    project_dir: Path,
    qwen3_config,
    qwen3_paths,
    make_eval_df: Callable[[int], pd.DataFrame],
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan kegagalan dicatat dan handler tetap ditutup."""
    run_pipeline = _import_cli_module(project_dir, "run_pipeline")
    df_eval = make_eval_df(3)
    df_eval.to_parquet(qwen3_paths.eval_parquet_path, index=False)
    spec = SimpleNamespace(key="qwen3_32b")

    with (
        patch.object(run_pipeline, "bootstrap_environment", return_value=(qwen3_config, qwen3_paths)),
        patch.object(run_pipeline, "load_model_spec", return_value=spec),
        patch.object(run_pipeline, "setup_logger", return_value=test_logger),
        patch.object(run_pipeline, "close_logger_handlers") as mock_close,
        patch("qwen3_eval.metrics.reliability.evaluate_model", side_effect=RuntimeError("eval boom")),
        caplog.at_level(logging.ERROR, logger=test_logger.name),
        pytest.raises(RuntimeError, match="eval boom"),
    ):
        run_pipeline.execute_pipeline(stage="eval")

    assert "stage_failed | model=qwen3_32b | stage=eval" in caplog.text
    assert mock_close.call_count == 2


def test_prepare_data_cli_main_invokes_loader_with_cli_flags(
    project_dir: Path,
    qwen3_config,
    qwen3_paths,
    make_eval_df: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    test_logger: logging.Logger,
) -> None:
    """Memastikan flag CLI diteruskan ke fungsi penyiapan data."""
    ensure_datasets_stub(monkeypatch)
    prepare_data = _import_cli_module(project_dir, "prepare_data")
    df_eval = make_eval_df(4)

    with (
        patch.object(prepare_data, "bootstrap_environment", return_value=(qwen3_config, qwen3_paths)),
        patch.object(prepare_data, "setup_logger", return_value=test_logger),
        patch.object(prepare_data, "close_logger_handlers") as mock_close,
        patch.object(prepare_data, "prepare_evaluation_dataset", return_value=df_eval) as mock_prep,
    ):
        rc = prepare_data.main(["--sample-size", "4", "--force"])

    assert rc == 0
    assert mock_prep.call_args.kwargs["sample_size"] == 4
    assert mock_prep.call_args.kwargs["force_regenerate"] is True
    mock_close.assert_called_once()
