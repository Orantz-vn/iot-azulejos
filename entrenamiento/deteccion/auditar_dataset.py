"""Auditoría estructural de snapshots vigentes; NO prepara etiquetas de detector.

No decodifica ni muestra imágenes, no importa ML, no usa red y nunca infiere
exhaustividad del estado `aceptada`. Es deliberadamente un gate cerrado:
ningún resultado de esta herramienta autoriza entrenamiento de detección.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

# Procedencia: VENTANAS de entrenamiento/dataset/muestreo_frames.py, no ampliar implícitamente.
MP4_LIMPIOS = {
    "VID_20200604_045604.mp4": (130, 190),
    "VID_20200604_020543.mp4": None,
    "VID_20200604_020657.mp4": None,
    "VID_20200604_020755.mp4": None,
}


def _ruta(base: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if (not relative or "\\" in relative or ":" in relative
            or parts.is_absolute() or ".." in parts.parts):
        raise ValueError(f"ruta relativa insegura: {relative!r}")
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"ruta fuera de entrada: {relative!r}")
    return path


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _signature(data: dict) -> list:
    return [(o.get("clase"), *(o.get(k) for k in ("xmin", "ymin", "xmax", "ymax")))
            for o in data.get("objetos", [])]


def _tiempo(value: str) -> int:
    parts = value.split(":")
    total = 0.0
    for part in parts:
        total = total * 60 + float(part)
    return round(total * 100)


def _comprobar_limpio(row: dict, events: list[dict]) -> None:
    video = row["video"]
    key = re.sub(r"[^A-Za-z0-9]+", "_", Path(video).stem).strip("_")
    match = re.fullmatch(re.escape(key) + r"_t(\d+(?:\.\d+)?)s\.jpg", row["origen"])
    if not match:
        raise ValueError("fotograma no corresponde a vídeo")
    when = _tiempo(match[1])
    matching = [e for e in events if e["video"] == video and _tiempo(e["tiempo"]) == when]
    if any(e["limpio"].strip().lower() != "si" for e in matching):
        raise ValueError("fotograma no limpio según revisión vigente")
    if video in MP4_LIMPIOS:
        window = MP4_LIMPIOS[video]
        if window is None or window[0] * 100 <= when < window[1] * 100:
            return
    if matching and all(e["limpio"].strip().lower() == "si" for e in matching):
        return
    raise ValueError("fotograma sin autorización de limpieza")


def auditar(root: Path, dataset: Path, exclusiones: Path | None = None) -> dict:
    root, dataset = root.resolve(), dataset.resolve()
    if not dataset.is_relative_to(root):
        raise ValueError("ruta dataset fuera de raíz local")
    manifest = _ruta(dataset, "manifiesto.csv")
    rows = _csv(manifest)
    if not rows:
        raise ValueError("manifiesto vacío")
    required = {"recorte", "clase", "video", "imagen", "objeto", "particion",
                "tipo_origen", "origen", "etiqueta_original"}
    if set(rows[0]) != required:
        raise ValueError("columnas inesperadas en manifiesto")
    excluded = set()
    if exclusiones is not None:
        if not exclusiones.resolve().is_relative_to(root):
            raise ValueError("ruta exclusiones fuera de raíz")
        excluded = {(r["video"], r["imagen"]) for r in _csv(exclusiones)}
    events_path = _ruta(root, "data/eventos_video.csv")
    events = _csv(events_path) if events_path.is_file() else None
    historical_exclusions = _ruta(dataset, "excluidos.csv")
    excluded_names = ({PurePosixPath(r["anotacion"]).name
                       for r in _csv(historical_exclusions)}
                      if historical_exclusions.is_file() else set())
    groups, annotations, seen, crops = {}, {}, defaultdict(set), set()
    counts = Counter()
    for row in rows:
        group, split = row["video"], row["particion"]
        if split not in {"train", "validacion", "prueba"}:
            raise ValueError("partición desconocida")
        if group in groups and groups[group] != split:
            raise ValueError("grupo cruza particiones")
        groups[group] = split
        if (group, row["imagen"]) in excluded:
            raise ValueError("fotograma excluido presente en manifiesto")
        name = row["etiqueta_original"]
        basename = PurePosixPath(name).name
        if basename in excluded_names or basename.partition("_")[2] in excluded_names:
            raise ValueError("anotación figura en excluidos vigentes")
        annotation_path = _ruta(dataset, name)
        if PurePosixPath(name).parts[0] != "anotaciones":
            raise ValueError("ruta anotación fuera de anotaciones")
        if name not in annotations:
            annotations[name] = (
                json.loads(annotation_path.read_text(encoding="utf-8")), row)
        data, first = annotations[name]
        if any(first[k] != row[k] for k in
               ("video", "particion", "tipo_origen", "origen", "imagen")):
            raise ValueError("referencias inconsistentes para imagen")
        if data.get("estado") != "aceptada":
            raise ValueError("imagen no aceptada")
        if row["tipo_origen"] not in {"foto", "video"}:
            raise ValueError("origen desconocido")
        if row["tipo_origen"] == "video" and events is not None:
            _comprobar_limpio(row, events)
        index = int(row["objeto"])
        if not 0 <= index < len(data.get("objetos", [])):
            raise ValueError("objeto inexistente/eliminado")
        if index in seen[name]:
            raise ValueError("objeto duplicado en manifiesto")
        seen[name].add(index)
        obj = data["objetos"][index]
        if obj.get("revision") not in (None, "aceptada"):
            raise ValueError("objeto pendiente/no aceptado")
        if obj.get("clase") not in ("bueno", "defectuoso") or obj["clase"] != row["clase"]:
            raise ValueError("clase inválida o distinta de snapshot")
        crop = row["recorte"]
        if crop in crops:
            raise ValueError("recorte duplicado")
        crops.add(crop)
        if PurePosixPath(crop).parts[0] != "crops" or not _ruta(dataset, crop).is_file():
            raise ValueError("ruta recorte ausente o insegura")
        box = [obj.get(k) for k in ("xmin", "ymin", "xmax", "ymax")]
        width, height = data.get("ancho"), data.get("alto")
        if (type(width) is not int or type(height) is not int
                or any(type(v) is not int for v in box)
                or not (0 <= box[0] < box[2] <= width
                        and 0 <= box[1] < box[3] <= height)):
            raise ValueError("caja inválida (enteros, máximos exclusivos)")
        counts[f"{split}/{row['tipo_origen']}/{row['clase']}"] += 1

    image_counts, missing, edges, orientations = Counter(), Counter(), Counter(), Counter()
    hashes, duplicates, live_compared, multipiece = {}, 0, 0, 0
    for name, (data, row) in annotations.items():
        if seen[name] != set(range(len(data["objetos"]))):
            raise ValueError("objetos del snapshot omitidos en manifiesto")
        kind = row["tipo_origen"]
        image_counts[f"{row['particion']}/{kind}"] += 1
        orientations[f"{kind}/{data.get('orientacion', 'no_registrada')}"] += 1
        multipiece += len(data["objetos"]) > 1
        for obj in data["objetos"]:
            if (obj["xmin"] == 0 or obj["ymin"] == 0
                    or obj["xmax"] == data["ancho"] or obj["ymax"] == data["alto"]):
                edges[kind] += 1
        if kind == "foto":
            if (data.get("origen") != row["origen"]
                    or data.get("orientacion") != "sin_exif"):
                raise ValueError("origen/orientación de foto incoherente")
            source = _ruta(root / "entrenamiento/datos_originales/AZULEJOS", data["origen"])
            if PurePosixPath(data["origen"]).parts[0] not in (
                    "AZULEJOS 1", "fotos prueba ORGANIZADAS"):
                raise ValueError("foto fuera de fuentes autorizadas")
            if source.name != data["imagen"]:
                raise ValueError("nombre de foto incoherente")
        else:
            if row["origen"] != data["imagen"]:
                raise ValueError("nombre de fotograma incoherente")
            source = _ruta(root / "data/frames_etiquetar", data["imagen"])
            latest = _ruta(root / "data/etiquetas_sam", Path(data["imagen"]).stem + ".json")
            if latest.is_file():
                live = json.loads(latest.read_text(encoding="utf-8"))
                if (live.get("estado") != "aceptada"
                        or live.get("imagen") != data["imagen"]
                        or (live.get("ancho"), live.get("alto")) != (data["ancho"], data["alto"])
                        or any(o.get("revision") not in (None, "aceptada")
                               for o in live.get("objetos", []))
                        or _signature(live) != _signature(data)):
                    raise ValueError("revisión vigente distinta: no reutilizar snapshot")
                live_compared += 1
        if not source.is_file():
            missing[kind] += 1
        else:
            digest = _sha(source)
            if digest in hashes:
                duplicates += 1
                if hashes[digest] != row["particion"]:
                    raise ValueError("fuente SHA256 idéntica cruza particiones")
            hashes[digest] = row["particion"]

    # Hash del árbol de entrada completo: permite comparar auditorías sin tocarlo.
    inventory = {p.relative_to(dataset).as_posix(): _sha(_ruta(
        dataset, p.relative_to(dataset).as_posix()))
        for p in sorted(dataset.rglob("*")) if p.is_file()}
    tree_hash = hashlib.sha256(json.dumps(
        inventory, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "estado": "BLOQUEADO", "recortes": len(rows), "imagenes": len(annotations),
        "conteos": dict(sorted(counts.items())), "imagenes_por_conjunto": dict(image_counts),
        "grupos": groups, "imagenes_multipieza": multipiece,
        "cajas_en_borde": dict(edges), "orientaciones_declaradas": dict(orientations),
        "fuentes_ausentes": dict(missing),
        "duplicados_exactos_fuentes_disponibles": duplicates,
        "etiquetas_video_contrastadas_con_vigentes": live_compared,
        "fotogramas_excluidos_comprobados": len(excluded),
        "exclusiones_historicas_contrastadas": len(excluded_names),
        "limpieza_video_contrastada": events is not None,
        "sha256_eventos": _sha(events_path) if events is not None else None,
        "imagenes_exhaustividad_acreditada": 0,
        "sha256_manifiesto": _sha(manifest), "sha256_arbol_dataset": tree_hash,
        "archivos_dataset": len(inventory),
        "bloqueos": [
            "Aceptación histórica no acredita inventario exhaustivo de imagen completa.",
            "No existe revisión de unidad de instancia, parciales y roturas agrupadas.",
            "No hay prueba independiente acreditada por vídeo/sesión.",
        ] + (["Faltan fuentes completas; no reconstruir frames desde recortes."] if missing else []),
        "limites": [
            "Auditoría estructural; no se decodifican imágenes ni valida calidad visual.",
            "Bordes indican candidatos a revisión, no prueban piezas parciales.",
            "Sin manifiesto humano original vigente no se acredita frescura de fotos.",
            "No se incluyen vacías/revisadas, descartes, propuestas, XML ni nuevos objetos.",
            "Solo se contrastan cajas/clases/estados de vídeo, no identidad de máscaras.",
            "No es preparador ni admite habilitar entrenamiento.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=Path("."))
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/depuracion_revision_humana_20261103/dataset"))
    parser.add_argument("--exclusiones", type=Path,
                        default=Path("data/depuracion_revision_humana_20261103/exclusiones.csv"))
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    root = args.raiz.resolve()
    output = args.salida.resolve()
    if (not output.is_relative_to(root / "data") or output.exists()
            or output == (root / args.dataset).resolve()
            or output.is_relative_to((root / args.dataset).resolve())):
        parser.error("salida debe ser nueva, dentro de data y fuera del dataset")
    report = auditar(root, root / args.dataset, root / args.exclusiones)
    output.mkdir(parents=True, exist_ok=False)
    (output / "auditoria.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(2)  # Resultado bloqueado, no error de ejecución.


if __name__ == "__main__":
    main()
