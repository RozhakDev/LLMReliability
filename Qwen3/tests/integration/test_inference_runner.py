"""Menguji checkpointing, validasi, dan decoding runner."""

import json
import logging
from typing import Callable
from unittest.mock import patch

import pandas as pd
import pytest

from qwen3_eval.config import ExperimentConfig, ExperimentPaths, load_model_spec
from qwen3_eval.inference.runner import run_inference
from qwen3_eval.inference.tasks import load_processed_combinations

pytestmark = [pytest.mark.integration, pytest.mark.transformers]


def test_runner_preserves_cache_on_partial_or_crash_and_cleans_on_completion(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    fake_model_factory,
    fake_tokenizer,
    test_logger: logging.Logger,
) -> None:
    """Memastikan cache hanya dihapus saat seluruh tugas selesai."""
    spec = load_model_spec(qwen3_config.model_config_path)
    df_eval = make_eval_df(1)
    out_file = qwen3_paths.results_dir / qwen3_config.artifacts.output_jsonl
    stale_records = [
        {"sample_id": 9990 + idx, "prompt_id": "P1", "position": "AB", "raw_output": "A"}
        for idx in range(6)
    ]
    out_file.write_text("".join(json.dumps(r) + "\n" for r in stale_records), encoding="utf-8")

    with (
        patch(
            "qwen3_eval.inference.runner.load_model_and_tokenizer",
            return_value=(fake_model_factory(), fake_tokenizer),
        ),
        patch("qwen3_eval.inference.runner.cleanup_hf_model_cache") as mock_cleanup,
    ):
        run_inference(
            spec,
            df_eval,
            qwen3_paths,
            test_logger,
            config=qwen3_config,
            cleanup_cache_after=True,
            max_tasks=2,
        )
        assert mock_cleanup.call_count == 0

    with (
        patch(
            "qwen3_eval.inference.runner.load_model_and_tokenizer",
            return_value=(fake_model_factory(fail_on_call=2), fake_tokenizer),
        ),
        patch("qwen3_eval.inference.runner.cleanup_hf_model_cache") as mock_cleanup,
    ):
        with pytest.raises(RuntimeError, match="Simulated mid-run crash"):
            run_inference(spec, df_eval, qwen3_paths, test_logger, config=qwen3_config, cleanup_cache_after=True)
        assert mock_cleanup.call_count == 0

    with (
        patch(
            "qwen3_eval.inference.runner.load_model_and_tokenizer",
            return_value=(fake_model_factory(), fake_tokenizer),
        ),
        patch("qwen3_eval.inference.runner.cleanup_hf_model_cache") as mock_cleanup,
    ):
        returned_path = run_inference(
            spec,
            df_eval,
            qwen3_paths,
            test_logger,
            config=qwen3_config,
            cleanup_cache_after=True,
        )
        assert mock_cleanup.call_count == 1
        assert returned_path == out_file
        processed = load_processed_combinations(returned_path)
        assert {(100, p, pos) for p in ("P1", "P2", "P3") for pos in ("AB", "BA")}.issubset(processed)


def test_runner_rejects_non_positive_max_tasks(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    test_logger: logging.Logger,
) -> None:
    """Memastikan parameter numerik nol melempar ``ValueError``."""
    spec = load_model_spec(qwen3_config.model_config_path)
    with pytest.raises(ValueError, match="max_tasks"):
        run_inference(spec, make_eval_df(1), qwen3_paths, test_logger, config=qwen3_config, max_tasks=0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        run_inference(spec, make_eval_df(1), qwen3_paths, test_logger, config=qwen3_config, max_new_tokens=0)
    with pytest.raises(ValueError, match="log_interval"):
        run_inference(spec, make_eval_df(1), qwen3_paths, test_logger, config=qwen3_config, log_interval=0)


def test_runner_enforces_greedy_decoding_token_slicing_and_skip_when_done(
    qwen3_config: ExperimentConfig,
    qwen3_paths: ExperimentPaths,
    make_eval_df: Callable[[int], pd.DataFrame],
    fake_model_factory,
    fake_tokenizer_factory,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan greedy decoding, slicing token, dan skip ulang."""
    spec = load_model_spec(qwen3_config.model_config_path)
    df_eval = make_eval_df(1)
    model = fake_model_factory(generated_token_ids=(99, 100))
    tok = fake_tokenizer_factory(decode_fn=lambda ids: "B" if ids == [99, 100] else "INVALID")

    with (
        patch("qwen3_eval.inference.runner.load_model_and_tokenizer", return_value=(model, tok)),
        patch("qwen3_eval.inference.runner.cleanup_hf_model_cache"),
        patch("qwen3_eval.inference.runner.time.time", return_value=100.0),
    ):
        out_file = run_inference(
            spec,
            df_eval,
            qwen3_paths,
            test_logger,
            config=qwen3_config,
            cleanup_cache_after=False,
        )

    assert len(model.all_generate_kwargs) == 6
    for call_kwargs in model.all_generate_kwargs:
        assert call_kwargs["do_sample"] is False
        assert call_kwargs["max_new_tokens"] == qwen3_config.inference.max_new_tokens
        assert call_kwargs["pad_token_id"] == tok.pad_token_id
        assert call_kwargs["has_attention_mask"] is True
    assert tok.last_decoded_tokens == [99, 100]

    records = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 6
    required_keys = {
        "sample_id",
        "domain",
        "prompt_id",
        "position",
        "human_preference",
        "raw_output",
        "runtime_sec",
        "output_tokens",
        "tps",
        "model_key",
        "model_id",
        "dtype",
    }
    assert required_keys.issubset(records[0].keys())
    assert records[0]["raw_output"] == "B"
    assert records[0]["output_tokens"] == 2
    assert records[0]["tps"] == 0.0
    assert records[0]["model_key"] == spec.key
    assert records[0]["model_id"] == spec.hf_id

    with (
        patch("qwen3_eval.inference.runner.load_model_and_tokenizer") as mock_load,
        caplog.at_level(logging.INFO, logger=test_logger.name),
    ):
        run_inference(spec, df_eval, qwen3_paths, test_logger, config=qwen3_config)
    mock_load.assert_not_called()
    assert "infer_skip | model=qwen3_32b | reason=already_done" in caplog.text
