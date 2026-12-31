"""Menguji loader model, status perangkat keras, dan audit disk."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tests.support.fakes import FakeCausalModel, FakeTokenizer

from qwen3_eval.config import load_model_spec
from qwen3_eval.models import loader as loader_mod
from qwen3_eval.utils.cache import _safe_rmtree, log_top_disk_consumers
from qwen3_eval.utils.gpu import log_hardware_status, resolve_torch_dtype

pytestmark = pytest.mark.unit


def test_load_model_and_tokenizer_handles_dtype_fallback_and_eval_mode(
    tmp_path: Path,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan fallback ``torch_dtype`` dan mode eval aktif."""
    spec = load_model_spec()
    fake_model = FakeCausalModel()
    fake_tok = FakeTokenizer()
    calls: list[dict] = []

    def _fake_from_pretrained(hf_id: str, **kwargs):
        """Menolak argumen ``dtype`` pada panggilan pertama."""
        calls.append({"hf_id": hf_id, **kwargs})
        if "dtype" in kwargs:
            raise TypeError("unexpected keyword argument 'dtype'")
        return fake_model

    with (
        patch.object(loader_mod, "_resolve_active_hf_token", return_value="hf_secret_123"),
        patch.object(loader_mod.AutoTokenizer, "from_pretrained", return_value=fake_tok) as mock_tok,
        patch.object(loader_mod.AutoModelForCausalLM, "from_pretrained", side_effect=_fake_from_pretrained),
        patch.object(torch.cuda, "is_available", return_value=False),
        caplog.at_level(logging.INFO, logger=test_logger.name),
    ):
        model, tokenizer = loader_mod.load_model_and_tokenizer(spec, tmp_path, torch.bfloat16, test_logger)

    assert model is fake_model
    assert tokenizer is fake_tok
    assert fake_model.eval_called is True
    assert fake_model.generation_config.do_sample is False
    assert mock_tok.call_args.kwargs["token"] == "hf_secret_123"
    assert calls[0]["dtype"] == torch.bfloat16
    assert calls[1]["torch_dtype"] == torch.bfloat16
    assert calls[1]["device_map"] == "auto"
    assert "model_loaded | model=qwen3_32b | device=cpu" in caplog.text


def test_load_model_and_tokenizer_logs_access_denied_without_leaking_token(
    tmp_path: Path,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan error 403 tercatat tanpa membocorkan token."""
    spec = load_model_spec()
    secret_tok = "hf_super_secret_token_value"

    with (
        patch.object(loader_mod, "_resolve_active_hf_token", return_value=secret_tok),
        patch.object(loader_mod, "_resolve_hf_username", return_value="student_user"),
        patch.object(
            loader_mod.AutoTokenizer,
            "from_pretrained",
            side_effect=RuntimeError("403 Client Error: gated repository"),
        ),
        caplog.at_level(logging.ERROR, logger=test_logger.name),
        pytest.raises(RuntimeError, match="403 Client Error"),
    ):
        loader_mod.load_model_and_tokenizer(spec, tmp_path, torch.bfloat16, test_logger)

    assert "hf_access_denied" in caplog.text
    assert "hf_user=student_user" in caplog.text
    assert secret_tok not in caplog.text


def test_resolve_torch_dtype_bf16_and_fp16_fallback(test_logger: logging.Logger) -> None:
    """Memastikan pemilihan ``bfloat16`` dan fallback ``float16``."""
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(torch.cuda, "is_bf16_supported", return_value=False),
    ):
        assert resolve_torch_dtype(test_logger) == torch.float16

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_bf16_supported", return_value=True),
    ):
        assert resolve_torch_dtype(test_logger) == torch.bfloat16


def test_log_hardware_status_warns_on_low_vram_and_low_disk(
    tmp_path: Path,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan warning dicatat saat VRAM atau disk rendah."""
    gib = 1024**3
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_name", return_value="Mock GPU"),
        patch.object(torch.cuda, "mem_get_info", return_value=(10 * gib, 40 * gib)),
        patch(
            "qwen3_eval.utils.gpu.shutil.disk_usage",
            return_value=SimpleNamespace(total=100 * gib, used=80 * gib, free=20 * gib),
        ),
        patch("qwen3_eval.utils.gpu.log_top_disk_consumers") as mock_top,
        caplog.at_level(logging.INFO, logger=test_logger.name),
    ):
        log_hardware_status(test_logger, cache_dir=tmp_path, min_vram_gb=70.0, min_disk_gb=70.0)

    assert "gpu_info | name=Mock GPU" in caplog.text
    assert "vram_low | total_gb=40.00 | min_gb=70.0" in caplog.text
    assert "disk_low | free_gb=20.00 | min_gb=70.0" in caplog.text
    mock_top.assert_called_once_with(tmp_path, test_logger)


def test_log_top_disk_consumers_and_safe_rmtree_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_logger: logging.Logger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Memastikan audit ukuran disk dan pengaman hapus direktori."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    big_dir = tmp_path / "big_model"
    big_dir.mkdir()
    big_file = big_dir / "weights.bin"
    big_file.write_bytes(b"a")

    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()

    orig_stat = Path.stat
    large_size = 250 * 1024 * 1024

    def _fake_stat(self: Path, *args, **kwargs):
        """Mengembalikan ukuran sintetis besar untuk berkas uji."""
        real = orig_stat(self, *args, **kwargs)
        if self == big_file:
            from types import SimpleNamespace

            return SimpleNamespace(st_size=large_size, st_mode=real.st_mode)
        return real

    with (
        patch.object(Path, "stat", _fake_stat),
        caplog.at_level(logging.WARNING, logger=test_logger.name),
    ):
        log_top_disk_consumers(tmp_path, test_logger, limit=2)

    assert "disk_top_consumer" in caplog.text
    assert "big_model" in caplog.text
    assert "drive" not in caplog.text

    assert _safe_rmtree(tmp_path / "missing_dir", test_logger) is False
    assert _safe_rmtree(big_file, test_logger) is False
