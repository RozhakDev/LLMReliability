"""Menyediakan helper ekspor atribut paket secara lazy."""

import importlib
from typing import Any, Mapping


def resolve_lazy_export(
    package_name: str,
    attr_name: str,
    export_map: Mapping[str, str],
) -> Any:
    """Mengimpor dan mengembalikan atribut sesuai peta lazy.

    Args:
        package_name (str): Nama paket pemanggil.
        attr_name (str): Nama atribut yang diminta.
        export_map (Mapping[str, str]): Pemetaan nama atribut ke nama modul tujuannya.

    Returns:
        Any: Atribut yang diekspor dari modul target.

    Raises:
        AttributeError: Jika atribut tidak ada di peta ekspor.
    """
    if attr_name in export_map:
        module = importlib.import_module(export_map[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {package_name!r} has no attribute {attr_name!r}")
