"""Menyediakan fixture pytest bersama untuk pengujian evaluasi."""

import logging
import os
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

from qwen3_eval.config import ExperimentConfig, ExperimentPaths, load_experiment_config
from tests.support.builders import build_eval_df, write_synthetic_jsonl_records
from tests.support.fakes import FakeCausalModel, FakeTokenizer


@pytest.fixture(scope="session")
def project_dir() -> Path:
    """Direktori induk proyek evaluasi."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def artifacts_dir(project_dir: Path) -> Path:
    """Direktori penyimpanan artefak final di root repositori."""
    return project_dir.parent / "Artefak"


@pytest.fixture
def qwen3_config(tmp_path: Path) -> ExperimentConfig:
    """Membuat konfigurasi eksperimen terisolasi di ``tmp_path``."""
    return load_experiment_config(
        project_root=tmp_path / "LLMReliability",
        models_cache_dir=tmp_path / "models",
    )


@pytest.fixture
def qwen3_paths(qwen3_config: ExperimentConfig) -> ExperimentPaths:
    """Menyiapkan direktori dasar pengujian dari konfigurasi."""
    paths = ExperimentPaths.from_config(qwen3_config)
    paths.ensure_base_dirs()
    return paths


@pytest.fixture
def test_logger() -> Iterator[logging.Logger]:
    """Menyediakan logger debug yang dibersihkan seusai tes."""
    logger = logging.getLogger("qwen3_eval.pytest")
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    yield logger
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


@pytest.fixture
def make_eval_df() -> Callable[[int], Any]:
    """Mengembalikan fungsi pembuat DataFrame evaluasi sintetis."""
    return build_eval_df


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    """Menyediakan instance ``FakeTokenizer`` standar."""
    return FakeTokenizer()


@pytest.fixture
def fake_tokenizer_factory() -> Callable[..., FakeTokenizer]:
    """Mengembalikan class ``FakeTokenizer`` untuk instance baru."""
    return FakeTokenizer


@pytest.fixture
def fake_model_factory() -> Callable[..., FakeCausalModel]:
    """Mengembalikan class ``FakeCausalModel`` untuk instance baru."""
    return FakeCausalModel


@pytest.fixture
def write_synthetic_jsonl() -> Callable[..., None]:
    """Mengembalikan fungsi penulis berkas JSONL sintetis."""
    return write_synthetic_jsonl_records
