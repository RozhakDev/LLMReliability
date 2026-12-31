"""Mendefinisikan skema Pydantic konfigurasi eksperimen.

Seluruh model menggunakan konfigurasi immutable dan menolak field
tambahan untuk mencegah kesalahan penulisan YAML.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_safe_relative_path(value: str, field_name: str) -> str:
    """Memastikan path relatif tanpa segmen ``..``."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Field '{field_name}' must not be empty.")
    candidate = Path(cleaned)
    if candidate.is_absolute() or bool(candidate.anchor) or cleaned.startswith(("/", "\\")) or ".." in candidate.parts:
        raise ValueError(f"Field '{field_name}' must be a relative path without '..': '{value}'.")
    return cleaned


class _StrictModel(BaseModel):
    """Base class Pydantic yang immutable dan menolak field tambahan."""
    model_config = ConfigDict(frozen=True, extra="forbid")


class SubdirsConfig(_StrictModel):
    """Merepresentasikan nama subdirektori kerja relatif.

    Attributes:
        data_raw (str): Subdirektori dataset mentah.
        data_processed (str): Subdirektori data terolah.
        results (str): Subdirektori hasil dan grafik.
        logs (str): Subdirektori berkas log.
    """
    data_raw: str
    data_processed: str
    results: str
    logs: str

    @field_validator("data_raw", "data_processed", "results", "logs")
    @classmethod
    def _check_safe_subdir(cls, value: str, info: Any) -> str:
        """Memvalidasi path subdirektori relatif tanpa segmen ``..``."""
        return _validate_safe_relative_path(value, str(info.field_name))


class WorkspaceConfig(_StrictModel):
    """Mengatur lokasi root lokal cadangan dan subdirektori.

    Attributes:
        default_local_root (str): Direktori kerja lokal saat Google Drive tidak tersedia.
        subdirs (SubdirsConfig): Pemetaan nama subdirektori.
    """
    default_local_root: str = Field(min_length=1)
    subdirs: SubdirsConfig


class DatasetConfig(_StrictModel):
    """Merepresentasikan konfigurasi dataset evaluasi.

    Attributes:
        hf_id (str): Identitas dataset pada Hugging Face Hub.
        split (str): Nama split dataset yang diambil.
        raw_filename (str): Nama berkas Parquet mentah.
        eval_filename (str): Nama berkas Parquet siap uji.
        required_columns (Tuple[str, ...]): Kolom wajib data.
        text_columns (Tuple[str, ...]): Kolom teks yang diperiksa kekosongannya.
        min_silver_records (int): Batas bawah sampel bersih.
        min_raw_records (int): Batas bawah baris data mentah.
        sample_size (Optional[int]): Ukuran subsampel opsional.
    """
    hf_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    raw_filename: str
    eval_filename: str
    required_columns: Tuple[str, ...] = Field(min_length=1)
    text_columns: Tuple[str, ...] = Field(min_length=1)
    min_silver_records: int = Field(ge=1)
    min_raw_records: int = Field(ge=1)
    sample_size: Optional[int] = Field(default=None, ge=1)

    @field_validator("raw_filename", "eval_filename")
    @classmethod
    def _check_safe_filename(cls, value: str, info: Any) -> str:
        """Memvalidasi nama berkas dataset relatif tanpa ``..``."""
        return _validate_safe_relative_path(value, str(info.field_name))


class EvaluationConfig(_StrictModel):
    """Mengatur parameter rancangan evaluasi dan statistik.

    Attributes:
        random_seed (int): Seed acak untuk reproduksibilitas.
        prompts (Tuple[str, ...]): Daftar ID variasi prompt.
        positions (Tuple[str, ...]): Daftar urutan posisi.
        bootstrap_iterations (int): Jumlah iterasi bootstrap.
        alpha (float): Taraf signifikansi uji statistik.
    """
    random_seed: int = Field(ge=0)
    prompts: Tuple[str, ...] = Field(min_length=1)
    positions: Tuple[str, ...] = Field(min_length=1)
    bootstrap_iterations: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)


class InferenceConfig(_StrictModel):
    """Mengatur parameter proses inference dan sumber daya.

    Attributes:
        max_new_tokens (int): Batas token output model.
        log_interval (int): Interval pencatatan progres.
        gc_interval (int): Interval pembersihan memori.
        do_sample (bool): Mode sampling saat decoding.
        cleanup_cache_after (bool): Hapus cache model setelah inference selesai.
        min_vram_gb (float): Ambang minimum VRAM dalam GB.
        min_disk_gb (float): Ambang minimum ruang disk dalam GB.
    """
    max_new_tokens: int = Field(ge=1)
    log_interval: int = Field(ge=1)
    gc_interval: int = Field(ge=1)
    do_sample: bool
    cleanup_cache_after: bool
    min_vram_gb: float = Field(ge=0.0)
    min_disk_gb: float = Field(ge=0.0)


class LoggingConfig(_StrictModel):
    """Mengatur format, lokasi, dan pemisahan berkas log.

    Attributes:
        level (str): Level minimum log.
        timezone (str): Nama zona waktu IANA untuk timestamp.
        date_subfolder (bool): Simpan log per subfolder tanggal.
        timestamp_format (str): Format waktu pada nama berkas.
        filename_pattern (str): Pola nama berkas log utama.
        error_filename_pattern (str): Pola nama berkas error.
        separate_error_log (bool): Pisahkan log error ke berkas tersendiri.
    """
    level: str = Field(min_length=1)
    timezone: str
    date_subfolder: bool
    timestamp_format: str = Field(min_length=1)
    filename_pattern: str = Field(min_length=1)
    error_filename_pattern: str = Field(min_length=1)
    separate_error_log: bool


class VisualizationConfig(_StrictModel):
    """Mengatur parameter tampilan dan ekspor grafik.

    Attributes:
        dpi (int): Resolusi ekspor gambar PNG.
        style (str): Nama tema tampilan seaborn.
        font_scale (float): Skala font.
        font_family (str): Nama font grafik.
    """
    dpi: int = Field(ge=50)
    style: str = Field(min_length=1)
    font_scale: float = Field(gt=0.0)
    font_family: str = Field(min_length=1)


class ArtifactsConfig(_StrictModel):
    """Menyimpan nama berkas output hasil evaluasi.

    Attributes:
        output_jsonl (str): Berkas output mentah inference.
        metrics_summary_csv (str): Ringkasan metrik (CSV).
        metrics_summary_parquet (str): Ringkasan metrik (Parquet).
        detailed_results_parquet (str): Hasil detail per item (Parquet).
        order_comparison_csv (str): Perbandingan urutan posisi.
        positional_bias_csv (str): Ringkasan bias posisi.
        domain_accuracy_csv (str): Akurasi per domain.
        prompt_stability_csv (str): Stabilitas lintas prompt.
        verbosity_analysis_csv (str): Analisis panjang respons.
        flip_cases_csv (str): Contoh kasus perubahan keputusan.
        executive_summary_csv (str): Ringkasan indikator utama.
    """
    output_jsonl: str
    metrics_summary_csv: str
    metrics_summary_parquet: str
    detailed_results_parquet: str
    order_comparison_csv: str
    positional_bias_csv: str
    domain_accuracy_csv: str
    prompt_stability_csv: str
    verbosity_analysis_csv: str
    flip_cases_csv: str
    executive_summary_csv: str

    @field_validator(
        "output_jsonl",
        "metrics_summary_csv",
        "metrics_summary_parquet",
        "detailed_results_parquet",
        "order_comparison_csv",
        "positional_bias_csv",
        "domain_accuracy_csv",
        "prompt_stability_csv",
        "verbosity_analysis_csv",
        "flip_cases_csv",
        "executive_summary_csv",
    )
    @classmethod
    def _check_safe_artifact_name(cls, value: str, info: Any) -> str:
        """Memvalidasi nama berkas artefak relatif tanpa ``..``."""
        return _validate_safe_relative_path(value, str(info.field_name))


class ExperimentYAMLConfig(_StrictModel):
    """Menggabungkan seluruh bagian konfigurasi YAML.

    Attributes:
        workspace (WorkspaceConfig): Konfigurasi direktori.
        dataset (DatasetConfig): Konfigurasi dataset.
        evaluation (EvaluationConfig): Parameter evaluasi.
        inference (InferenceConfig): Parameter inference.
        logging (LoggingConfig): Pengaturan log.
        visualization (VisualizationConfig): Pengaturan plot.
        artifacts (ArtifactsConfig): Daftar berkas output.
    """
    workspace: WorkspaceConfig
    dataset: DatasetConfig
    evaluation: EvaluationConfig
    inference: InferenceConfig
    logging: LoggingConfig
    visualization: VisualizationConfig
    artifacts: ArtifactsConfig


class ModelSpec(_StrictModel):
    """Merepresentasikan spesifikasi LLM penilai.

    Attributes:
        key (str): ID singkat model untuk log dan berkas.
        display_name (str): Nama tampilan model.
        hf_id (str): Identitas repositori model pada Hub.
        estimated_vram_gb (float): Perkiraan VRAM dalam GB.
        use_enable_thinking_flag (bool): Aktifkan parameter ``enable_thinking`` pada template chat.
        trust_remote_code (bool): Izinkan eksekusi kode kustom dari repositori model.
    """
    key: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    hf_id: str = Field(min_length=1)
    estimated_vram_gb: float = Field(gt=0.0)
    use_enable_thinking_flag: bool = True
    trust_remote_code: bool = False


class SingleModelCatalog(_StrictModel):
    """Merepresentasikan isi berkas YAML spesifikasi satu model.

    Attributes:
        model (ModelSpec): Spesifikasi model yang dimuat.
    """
    model: ModelSpec


class PromptsCatalog(_StrictModel):
    """Menyimpan system prompt dan daftar template evaluasi.

    Attributes:
        system_prompt (str): System prompt bersama.
        templates (Dict[str, str]): Pemetaan ID ke teks prompt.
    """
    system_prompt: str = Field(min_length=1)
    templates: Dict[str, str] = Field(min_length=1)
