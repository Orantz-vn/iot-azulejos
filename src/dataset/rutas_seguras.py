"""Validaciones de rutas locales para preparación y entrenamiento."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath


def ruta_relativa(valor: str, campo: str) -> Path:
    posix = PurePosixPath(valor)
    if (
        not valor or not posix.parts or "\\" in valor or ":" in valor
        or posix.is_absolute() or PureWindowsPath(valor).drive
        or ".." in posix.parts
    ):
        raise ValueError(f"Ruta relativa inválida en {campo}: {valor!r}")
    return Path(*posix.parts)


def ruta_contenida(base: Path, relativa: Path) -> Path:
    ruta = base / relativa
    if not ruta.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Ruta fuera de la base (enlace o reparse point): {relativa}")
    return ruta


def ruta_local(salida: Path) -> Path:
    # Rechazar UNC/dispositivos antes de resolverlos (no consultar un servidor).
    if str(salida).startswith(("\\\\", "//")):
        raise ValueError("La salida debe estar en un disco local, no UNC/red.")
    resuelta = salida.resolve()
    if str(resuelta).startswith(("\\\\", "//")):
        raise ValueError("La salida debe estar en un disco local, no UNC/red.")
    if os.name == "nt":
        import ctypes

        # También detecta unidades de red mapeadas; permite cualquier disco local.
        tipo = ctypes.windll.kernel32.GetDriveTypeW(str(resuelta.anchor))
        if tipo not in {2, 3, 5, 6}:  # removable, fixed, CD-ROM, RAM disk
            raise ValueError("La salida debe estar en un disco local, no UNC/red.")
    return resuelta


def salida_nueva_local(salida: Path) -> Path:
    resuelta = ruta_local(salida)
    if salida.exists() or salida.is_symlink() or salida.is_junction():
        raise FileExistsError(f"La salida ya existe; use una carpeta nueva: {salida}")
    return resuelta
