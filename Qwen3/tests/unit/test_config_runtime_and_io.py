"""Menguji tulis lewat berkas sementara, skema, dan bootstrap."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import ValidationError

from qwen3_eval.config.io_utils import (
    atomic_write_csv,
    atomic_write_parquet,
    atomic_write_text,
    atomic_write_via_temp,
    read_valid_jsonl_records,
)
from qwen3_eval.config.runtime import (
    authenticate_huggingface,
    bootstrap_environment,
    mount_google_drive,
)
from qwen3_eval.config.schemas import (
    DatasetConfig,
    EvaluationConfig,
    InferenceConfig,
    PromptsCatalog,
    VisualizationConfig,
)
from qwen3_eval.config.settings import load_experiment_config

pytestmark = pytest.mark.unit


def test_atomic_write_helpers_preserve_existing_file_and_clean_tmp_on_failure(tmp_path: Path) -> None:
    """Memastikan penulisan gagal tidak merusak berkas lama."""
    target = tmp_path / "data.txt"
    atomic_write_text(target, "versi_lama")
    assert target.read_text(encoding="utf-8") == "versi_lama"

    def _failing_writer(temp_path: Path) -> None:
        """Menulis sebagian isi lalu melempar error simulasi."""
        temp_path.write_text("data_rusak", encoding="utf-8")
        raise RuntimeError("Simulated disk error")

    with pytest.raises(RuntimeError, match="Simulated disk error"):
        atomic_write_via_temp(target, _failing_writer)

    assert target.read_text(encoding="utf-8") == "versi_lama"
    assert not list(tmp_path.glob("*.tmp"))

    df = pd.DataFrame([{"a": 1, "b": "ok"}])
    csv_path = tmp_path / "out.csv"
    pq_path = tmp_path / "out.parquet"
    atomic_write_csv(csv_path, df)
    atomic_write_parquet(pq_path, df)
    pd.testing.assert_frame_equal(pd.read_csv(csv_path), df)
    pd.testing.assert_frame_equal(pd.read_parquet(pq_path), df)


def test_read_valid_jsonl_records_filters_non_dict_blank_and_bad_sample_id(
    tmp_path: Path,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan baris JSONL kosong atau tidak valid dilewati."""
    jsonl_file = tmp_path / "mixed.jsonl"
    jsonl_file.write_text(
        "\n"
        "[1, 2, 3]\n"
        '{"sample_id": "not-an-int", "prompt_id": "P1"}\n'
        '{"sample_id": "7", "prompt_id": "P1"}\n',
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        records = read_valid_jsonl_records(
            jsonl_file,
            frozenset({"sample_id", "prompt_id"}),
            phase="eval",
            logger=test_logger,
        )
    assert records == [{"sample_id": 7, "prompt_id": "P1"}]
    assert "jsonl_corrupt_summary | phase=eval | skipped=2" in caplog.text


def test_schema_validators_enforce_strict_bounds_and_forbid_extra_keys() -> None:
    """Memastikan batas nilai dan larangan key tambahan berlaku."""
    with pytest.raises(ValidationError):
        EvaluationConfig(random_seed=42, prompts=("P1",), positions=("AB",), bootstrap_iterations=10, alpha=0.0)
    with pytest.raises(ValidationError):
        EvaluationConfig(random_seed=42, prompts=("P1",), positions=("AB",), bootstrap_iterations=10, alpha=1.0)
    with pytest.raises(ValidationError):
        EvaluationConfig(random_seed=42, prompts=(), positions=("AB",), bootstrap_iterations=10, alpha=0.05)
    with pytest.raises(ValidationError):
        EvaluationConfig(random_seed=42, prompts=("P1",), positions=("AB",), bootstrap_iterations=0, alpha=0.05)
    with pytest.raises(ValidationError):
        InferenceConfig(
            max_new_tokens=1,
            log_interval=1,
            gc_interval=1,
            do_sample=False,
            cleanup_cache_after=True,
            min_vram_gb=-1.0,
            min_disk_gb=1.0,
        )
    with pytest.raises(ValidationError):
        VisualizationConfig(dpi=49, style="whitegrid", font_scale=1.0, font_family="DejaVu Sans")
    with pytest.raises(ValidationError):
        PromptsCatalog(system_prompt="sys", templates={"P1": "ok"}, unexpected_key="boom")
    with pytest.raises(ValidationError):
        DatasetConfig(
            hf_id="org/ds",
            split="test",
            raw_filename="../escape.parquet",
            eval_filename="eval.parquet",
            required_columns=("a",),
            text_columns=("a",),
            min_silver_records=1,
            min_raw_records=1,
            sample_size=None,
        )


def test_settings_env_file_lookup_and_unmounted_drive_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memastikan fallback root lokal saat Drive belum di-mount."""
    missing_env = tmp_path / "does_not_exist.env"
    with pytest.raises(FileNotFoundError, match="Specified env file not found"):
        load_experiment_config(env_file=missing_env)

    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.delenv("MODELS_CACHE_DIR", raising=False)
    monkeypatch.delenv("QWEN3_DIR", raising=False)

    fake_env = tmp_path / "drive.env"
    fake_drive_mount = tmp_path / "absent_drive_mount"
    fake_drive_root = fake_drive_mount / "MyDrive" / "LLMReliability"
    fake_env.write_text(
        f"DRIVE_MOUNT_POINT={fake_drive_mount}\n"
        f"PROJECT_ROOT={fake_drive_root}\n"
        f"MODELS_CACHE_DIR={tmp_path / 'colab_cache'}\n",
        encoding="utf-8",
    )
    cfg_unmounted = load_experiment_config(env_file=fake_env)
    assert cfg_unmounted.project_root == Path("./LLMReliability_local")
    assert cfg_unmounted.models_cache_dir == Path("./LLMReliability_local/.hf_cache")

    fake_drive_mount.mkdir(parents=True)
    cfg_mounted = load_experiment_config(env_file=fake_env)
    assert cfg_mounted.project_root == fake_drive_root
    assert cfg_mounted.models_cache_dir == tmp_path / "colab_cache"


def test_authenticate_huggingface_precedence_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan urutan sumber token dan token tidak bocor di log."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    secrets_file = tmp_path / "secrets.json"
    secrets_file.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")

    with (
        patch("qwen3_eval.config.runtime.colab_userdata", None),
        caplog.at_level(logging.WARNING, logger=test_logger.name),
    ):
        assert authenticate_huggingface(secrets_path=str(secrets_file), logger=test_logger) is False
    assert "hf_secrets_invalid" in caplog.text
    assert "hf_token_missing" in caplog.text

    secrets_file.write_text(json.dumps({"HF_TOKEN": "tok_from_file"}), encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN", "tok_from_env")
    fake_colab = SimpleNamespace(get=lambda key: "tok_from_colab" if key == "HF_TOKEN" else "")

    with (
        patch("qwen3_eval.config.runtime.colab_userdata", fake_colab),
        patch("huggingface_hub.login") as mock_login,
    ):
        assert authenticate_huggingface(str(secrets_file), explicit_token="tok_explicit", logger=test_logger) is True
        assert mock_login.call_args.kwargs["token"] == "tok_explicit"

        assert authenticate_huggingface(str(secrets_file), logger=test_logger) is True
        assert mock_login.call_args.kwargs["token"] == "tok_from_file"

        assert authenticate_huggingface("", logger=test_logger) is True
        assert mock_login.call_args.kwargs["token"] == "tok_from_colab"

    with (
        patch("huggingface_hub.login", side_effect=RuntimeError("network down")),
        caplog.at_level(logging.WARNING, logger=test_logger.name),
    ):
        assert authenticate_huggingface(explicit_token="secret_tok_xyz", logger=test_logger) is False
    assert "hf_auth_failed" in caplog.text
    assert "secret_tok_xyz" not in caplog.text


def test_mount_google_drive_and_bootstrap_environment_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_logger: logging.Logger,
) -> None:
    """Memastikan mount Drive dan bootstrap menghormati opsi."""
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    monkeypatch.delenv("HF_XET_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)

    with patch("qwen3_eval.config.runtime.colab_drive", None):
        assert mount_google_drive(str(tmp_path / "drive"), logger=test_logger) is False

    mount_calls = []
    fake_drive = SimpleNamespace(mount=lambda path: mount_calls.append(path))
    target_mount = tmp_path / "new_drive"
    with patch("qwen3_eval.config.runtime.colab_drive", fake_drive):
        assert mount_google_drive(str(target_mount), logger=test_logger) is True
    assert mount_calls == [str(target_mount)]

    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "HF_XET_CACHE", "HF_HUB_DISABLE_XET"):
        monkeypatch.setenv(key, "")
    with (
        patch("qwen3_eval.config.runtime.colab_drive", None),
        patch("qwen3_eval.config.runtime.authenticate_huggingface") as mock_auth,
    ):
        cfg, paths = bootstrap_environment(
            project_root=tmp_path / "proj",
            models_cache_dir=tmp_path / "cache",
            authenticate_hf=False,
            logger=test_logger,
        )
    mock_auth.assert_not_called()
    assert cfg.project_root == tmp_path / "proj"
    assert paths.results_dir.is_dir()
