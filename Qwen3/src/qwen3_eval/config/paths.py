"""Mengelola path direktori dan berkas artefak eksperimen."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from qwen3_eval.config.settings import ExperimentConfig


@dataclass(frozen=True)
class ExperimentPaths:
    """Menyediakan akses path direktori kerja eksperimen.

    Attributes:
        config (ExperimentConfig): Konfigurasi eksperimen.
        project_root (Path): Direktori utama penyimpanan data dan artefak hasil.
        models_cache_dir (Path): Direktori cache model.
    """
    config: ExperimentConfig
    project_root: Path
    models_cache_dir: Path

    def __post_init__(self) -> None:
        """Menormalkan path direktori utama proyek."""
        normalized_root = Path(os.path.normpath(str(self.project_root)))
        object.__setattr__(self, "project_root", normalized_root)

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        project_root: Optional[Union[str, Path]] = None,
        models_cache_dir: Optional[Union[str, Path]] = None,
    ) -> "ExperimentPaths":
        """Membentuk ``ExperimentPaths`` dari konfigurasi eksperimen.

        Args:
            config (ExperimentConfig): Konfigurasi acuan.
            project_root (Optional[Union[str, Path]]): Override direktori utama proyek.
            models_cache_dir (Optional[Union[str, Path]]):
                Override direktori cache model.

        Returns:
            ExperimentPaths: ``ExperimentPaths`` yang siap dipakai.
        """
        return cls(
            config=config,
            project_root=Path(project_root) if project_root is not None else config.project_root,
            models_cache_dir=Path(models_cache_dir) if models_cache_dir is not None else config.models_cache_dir,
        )

    @property
    def data_raw_dir(self) -> Path:
        """Direktori penyimpanan dataset mentah."""
        return self.project_root / self.config.workspace.subdirs.data_raw

    @property
    def data_processed_dir(self) -> Path:
        """Direktori penyimpanan dataset hasil pemrosesan."""
        return self.project_root / self.config.workspace.subdirs.data_processed

    @property
    def raw_parquet_path(self) -> Path:
        """Lokasi berkas Parquet dataset mentah."""
        return self.data_raw_dir / self.config.dataset.raw_filename

    @property
    def eval_parquet_path(self) -> Path:
        """Lokasi berkas Parquet dataset siap evaluasi."""
        return self.data_processed_dir / self.config.dataset.eval_filename

    @property
    def results_dir(self) -> Path:
        """Direktori penyimpanan output dan grafik evaluasi."""
        return self.project_root / self.config.workspace.subdirs.results

    @property
    def logs_dir(self) -> Path:
        """Direktori penyimpanan berkas log eksekusi."""
        return self.project_root / self.config.workspace.subdirs.logs

    def ensure_base_dirs(self) -> None:
        """Membuat seluruh direktori dasar jika belum ada."""
        for directory in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.models_cache_dir,
            self.results_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
