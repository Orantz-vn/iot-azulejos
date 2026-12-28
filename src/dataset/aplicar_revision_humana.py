"""Aplica una exclusión conservadora de fotograma tras revisión humana.

No cambia etiquetas ni vuelve a inferir/entrenar. La predicción histórica se
correlaciona con el manifiesto mediante las mismas comprobaciones de
``revisar_errores_validacion``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import revisar_errores_validacion as revision
from .frames_video import segundos
from .repartir_dataset_explicito import _leer_y_validar
from .rutas_seguras import (
    ruta_contenida,
    ruta_local,
    ruta_relativa,
    salida_nueva_local,
)

EVENTOS_COLUMNAS = ["video", "tiempo", "evento", "limpio", "nota"]
COLUMNAS_REVISION = [
    "id_error", "video", "segundo_video", "imagen", "objeto", "clase_registrada",
    "evaluacion_humana", "disposicion", "nota_revision",
]
COLUMNAS_EXCLUSIONES = [
    "id_error_origen", "video", "segundo_video", "imagen", "objeto",
    "clase", "particion", "recorte", "motivo", "procedencia",
]
FOTOGRAMA_EXCLUIDO = ("video(7).avi", "video_video_7_t0100.00s.jpg")
RAZON_EXCLUSION = (
    "La revisión humana confirmó gráficos de IA superpuestos en este fotograma; "
    "se excluyen todos sus objetos/clases para evitar usar recortes contaminados."
)
PROCEDENCIA_REVISION = (
    "Revisión humana del usuario, 2026-11-03, error E052; no se atribuye la "
    "clasificación a sombras, sensor ni otra causa."
)


def _sha256(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _leer_eventos(ruta: Path) -> tuple[list[str], list[dict[str, str]]]:
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        columnas = list(lector.fieldnames or [])
        if columnas != EVENTOS_COLUMNAS:
            raise ValueError(f"Cabecera inesperada en {ruta.name}: {columnas}")
        filas = list(lector)
    return columnas, filas


def _validar_evento(ruta_eventos: Path) -> dict[str, str]:
    _, eventos = _leer_eventos(ruta_eventos)
    exactos = [
        fila for fila in eventos
        if fila["video"] == FOTOGRAMA_EXCLUIDO[0]
        and round(segundos(fila["tiempo"]) * 100) == 10_000
    ]
    if len(exactos) != 1:
        raise ValueError(
            "Se esperaba exactamente una fila canónica para video(7).avi a 100,00 s."
        )
    evento = exactos[0]
    if evento["limpio"].strip().lower() != "no" or "E052" not in evento["nota"]:
        raise ValueError("El evento de 100,00 s no registra la exclusión revisada E052.")
    return evento


def copiar_dataset_filtrado(
    origen: Path,
    destino: Path,
    filas_excluidas: list[dict[str, str]],
    *,
    motivo: str = RAZON_EXCLUSION,
    procedencia: str = PROCEDENCIA_REVISION,
) -> dict[str, Any]:
    """Copia bytes originales, excluye filas completas y conserva particiones."""
    origen = ruta_local(origen)
    destino = salida_nueva_local(destino)
    if not origen.is_dir() or destino == origen or origen in destino.parents:
        raise ValueError("Origen inválido o destino dentro del dataset original.")

    manifiesto_path = ruta_contenida(origen, Path("manifiesto.csv"))
    columnas, filas = revision._leer_csv(manifiesto_path, revision.COLUMNAS_MANIFIESTO)
    if len({fila["recorte"] for fila in filas}) != len(filas):
        raise ValueError("El manifiesto tiene recortes duplicados.")
    llaves = {(fila["video"], fila["imagen"]) for fila in filas_excluidas}
    if not llaves:
        raise ValueError("Se requiere al menos un fotograma para excluir.")
    if any((fila["video"], fila["imagen"]) not in llaves for fila in filas_excluidas):
        raise ValueError("Las filas excluidas no corresponden a los fotogramas indicados.")
    filas_excluidas_real = [
        fila for fila in filas if (fila["video"], fila["imagen"]) in llaves
    ]
    if not filas_excluidas_real or len(filas_excluidas_real) != len(filas_excluidas):
        raise ValueError("Las filas del manifiesto no coinciden exactamente con la exclusión.")

    retenidas = [
        fila for fila in filas if (fila["video"], fila["imagen"]) not in llaves
    ]
    if not retenidas:
        raise ValueError("La exclusión dejaría el dataset vacío.")

    anotaciones_requeridas: dict[str, Path] = {}
    hashes_crops: dict[str, str] = {}
    for fila in filas:
        crop_rel = ruta_relativa(fila["recorte"], "recorte")
        if crop_rel.parts[0] != "crops":
            raise ValueError(f"Recorte fuera de crops/: {fila['recorte']!r}")
        crop_src = ruta_contenida(origen, crop_rel)
        if not crop_src.is_file():
            raise FileNotFoundError(f"Falta recorte: {fila['recorte']}")
        hashes_crops[fila["recorte"]] = _sha256(crop_src)
        anotacion_rel = ruta_relativa(fila["etiqueta_original"], "etiqueta_original")
        if anotacion_rel.parts[0] != "anotaciones" or anotacion_rel.suffix.lower() != ".json":
            raise ValueError(f"Anotación fuera de anotaciones/: {fila['etiqueta_original']!r}")
        anotacion_src = ruta_contenida(origen, anotacion_rel)
        if not anotacion_src.is_file():
            raise FileNotFoundError(f"Falta anotación: {fila['etiqueta_original']}")
        anotaciones_requeridas[anotacion_rel.as_posix()] = anotacion_src

    destino.mkdir(parents=True)
    (destino / "crops").mkdir()
    (destino / "anotaciones").mkdir()
    for fila in retenidas:
        relativa = ruta_relativa(fila["recorte"], "recorte")
        fuente = ruta_contenida(origen, relativa)
        salida = ruta_contenida(destino, relativa)
        salida.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fuente, salida)
        if _sha256(salida) != hashes_crops[fila["recorte"]]:
            raise OSError(f"SHA-256 distinto tras copiar {fila['recorte']}")

    nombres_anotaciones_retenidas = {
        ruta_relativa(fila["etiqueta_original"], "etiqueta_original").as_posix()
        for fila in retenidas
    }
    for nombre in sorted(nombres_anotaciones_retenidas):
        fuente = anotaciones_requeridas[nombre]
        salida = ruta_contenida(destino, Path(*Path(nombre).parts))
        shutil.copyfile(fuente, salida)
        if _sha256(salida) != _sha256(fuente):
            raise OSError(f"SHA-256 distinto tras copiar {nombre}")

    with (destino / "manifiesto.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(retenidas)

    excluidos_previos = origen / "excluidos.csv"
    previos: list[dict[str, str]] = []
    columnas_excluidos = ["anotacion", "motivo"]
    if excluidos_previos.is_file():
        cabecera, previos = revision._leer_csv(excluidos_previos, set(columnas_excluidos))
        columnas_excluidos = cabecera
        shutil.copyfile(excluidos_previos, destino / "excluidos.csv")
    else:
        previos = []
    exclusiones_anotacion = {
        fila["etiqueta_original"]: {
            "anotacion": fila["etiqueta_original"],
            "motivo": f"{motivo} {procedencia}",
        }
        for fila in filas_excluidas_real
    }
    if excluidos_previos.is_file():
        # Actualiza el CSV derivado, no el original, manteniendo las filas históricas.
        previos.extend(exclusiones_anotacion.values())
    else:
        previos = list(exclusiones_anotacion.values())
    with (destino / "excluidos.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas_excluidos, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(previos)

    exclusiones = []
    for fila in filas_excluidas_real:
        exclusiones.append({
            "id_error_origen": "E052",
            "video": fila["video"],
            "segundo_video": "100.00",
            "imagen": fila["imagen"],
            "objeto": fila["objeto"],
            "clase": fila["clase"],
            "particion": fila["particion"],
            "recorte": fila["recorte"],
            "motivo": motivo,
            "procedencia": procedencia,
        })
    with (destino / "exclusiones.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_EXCLUSIONES)
        escritor.writeheader()
        escritor.writerows(exclusiones)

    conteos = Counter((fila["particion"], fila["clase"]) for fila in retenidas)
    resumen = {
        "recortes": len(retenidas),
        "fotogramas_fuente": len(nombres_anotaciones_retenidas),
        "conteos_particion_clase": {
            f"{particion}/{clase}": cantidad
            for (particion, clase), cantidad in sorted(conteos.items())
        },
        "recortes_excluidos": len(filas_excluidas_real),
        "fotogramas_excluidos": sorted(f"{v}|{i}" for v, i in llaves),
        "particiones_preservadas": True,
        "bytes_recortes_y_anotaciones": "copiados y verificados por SHA-256; sin regenerar",
    }
    (destino / "resumen.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"resumen": resumen, "exclusiones": exclusiones}


def _fila_error(registro: dict[str, Any], indice: int) -> dict[str, str] | None:
    muestra, pred = registro["muestra"], registro["prediccion"]
    if muestra["clase"] == pred["clase_predicha"]:
        return None
    return {
        "id_error": f"E{indice:03d}",
        "tipo_error": "FP" if muestra["clase"] == "bueno" else "FN",
        "posicion_validacion": str(registro["posicion"]),
        "video": muestra["video"],
        "segundo_video": revision._segundo(muestra["imagen"]),
        "imagen": muestra["imagen"],
        "objeto": muestra["objeto"],
        "recorte": muestra["recorte"],
        "clase_real": muestra["clase"],
        "clase_predicha": pred["clase_predicha"],
    }


def _revisiones_humanas(errores: list[dict[str, str]]) -> list[dict[str, str]]:
    resultado = []
    for error in errores:
        numero = int(error["id_error"][1:])
        if numero <= 47:
            evaluacion = "bueno"
            nota = (
                "Mismo diseño gris con rayas; en algunos hay sombras de barra/sensor. "
                "No se atribuye causalidad a esas sombras."
            )
            disposicion = "conservar"
        elif numero == 48:
            evaluacion = "bueno"
            nota = "Azulejo bueno; sombra en una esquina."
            disposicion = "conservar"
        elif numero == 49:
            evaluacion = "defectuoso"
            nota = "Claramente rota; sensor visible."
            disposicion = "conservar"
        elif numero in {50, 51}:
            evaluacion = "bueno"
            nota = "Azulejo bueno; hay sombras."
            disposicion = "conservar"
        elif numero == 52:
            evaluacion = "bueno"
            nota = "Azulejo bueno, pero hay gráficos de IA superpuestos en el fotograma."
            disposicion = "excluir_fotograma_completo"
        else:
            raise ValueError(f"ID de revisión no contemplado: {error['id_error']}")
        if evaluacion != error["clase_real"]:
            raise ValueError(
                f"La revisión humana discrepa de la clase en {error['id_error']}; "
                "se requiere confirmación antes de alterar datos."
            )
        resultado.append({
            "id_error": error["id_error"],
            "video": error["video"],
            "segundo_video": error["segundo_video"],
            "imagen": error["imagen"],
            "objeto": error["objeto"],
            "clase_registrada": error["clase_real"],
            "evaluacion_humana": evaluacion,
            "disposicion": disposicion,
            "nota_revision": nota,
        })
    if [fila["id_error"] for fila in resultado] != [f"E{i:03d}" for i in range(1, 53)]:
        raise ValueError("La revisión humana requiere exactamente los IDs E001–E052.")
    return resultado


def _resumen_metricas(registros: list[dict[str, Any]]) -> dict[str, Any]:
    matriz = revision._matriz(registros)
    tn, fp = matriz[0]
    fn, tp = matriz[1]
    total = sum(map(sum, matriz))
    precision_f1 = []
    for indice in range(2):
        tp_clase = matriz[indice][indice]
        fp_clase = sum(matriz[real][indice] for real in range(2) if real != indice)
        fn_clase = sum(matriz[indice][pred] for pred in range(2) if pred != indice)
        precision = tp_clase / (tp_clase + fp_clase) if tp_clase + fp_clase else 0.0
        recall = tp_clase / (tp_clase + fn_clase) if tp_clase + fn_clase else 0.0
        precision_f1.append(2 * precision * recall / (precision + recall)
                            if precision + recall else 0.0)
    by_video = []
    for video in sorted({r["muestra"]["video"] for r in registros}):
        subset = [r for r in registros if r["muestra"]["video"] == video]
        matriz_video = revision._matriz(subset)
        tn_v, fp_v = matriz_video[0]
        fn_v, tp_v = matriz_video[1]
        by_video.append({
            "video": video, "total": len(subset), "TN": tn_v, "FP": fp_v,
            "FN": fn_v, "TP": tp_v,
        })
    return {
        "total": total,
        "matriz_real_predicho_bueno_defectuoso": matriz,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "exactitud": (tn + tp) / total if total else 0.0,
        "macro_f1": sum(precision_f1) / 2,
        "por_video": by_video,
    }


def _validar_mismo_marco(manifiesto: list[dict[str, str]], errores: list[dict[str, str]]) -> list[dict[str, str]]:
    error = next((fila for fila in errores if fila["id_error"] == "E052"), None)
    if error is None or (error["video"], error["imagen"], error["segundo_video"]) != (
        FOTOGRAMA_EXCLUIDO[0], FOTOGRAMA_EXCLUIDO[1], "100.00"
    ):
        raise ValueError("E052 no apunta al fotograma esperado de video(7).avi a 100,00 s.")
    filas = [
        fila for fila in manifiesto
        if (fila["video"], fila["imagen"]) == FOTOGRAMA_EXCLUIDO
    ]
    if len(filas) != 4 or {fila["clase"] for fila in filas} != {"bueno", "defectuoso"}:
        raise ValueError(
            "La evidencia del manifiesto no confirma cuatro recortes del fotograma "
            "E052 en ambas clases; detener para revisión."
        )
    if any(fila["particion"] != "validacion" for fila in filas):
        raise ValueError("El fotograma E052 no está íntegramente en validación.")
    return filas


def aplicar_revision(
    dataset: Path,
    experimento: Path,
    informe_historico: Path,
    eventos: Path,
    salida: Path,
) -> dict[str, Any]:
    dataset = ruta_local(dataset)
    experimento = ruta_local(experimento)
    informe_historico = ruta_local(informe_historico)
    eventos = ruta_local(eventos)
    destino = salida_nueva_local(salida)
    for entrada in (dataset, experimento, informe_historico, eventos):
        if not entrada.exists() or destino == entrada or entrada in destino.parents:
            raise ValueError("Entrada ausente o salida dentro de una entrada.")
    if not dataset.is_dir() or not experimento.is_dir() or not informe_historico.is_dir():
        raise ValueError("Dataset, experimento e informe histórico deben ser carpetas.")

    # La validación completa del reparto existente también comprueba geometría,
    # anotaciones aceptadas, integridad de recortes y ausencia de cruces.
    filas_validas, _, _ = _leer_y_validar(dataset)
    _, manifiesto = revision._leer_csv(
        ruta_contenida(dataset, Path("manifiesto.csv")), revision.COLUMNAS_MANIFIESTO
    )
    if len(manifiesto) != len(filas_validas):
        raise ValueError("La validación del dataset no conserva el total del manifiesto.")
    validacion = revision._validar_manifiesto(dataset, manifiesto)
    geometria_path = ruta_contenida(experimento, Path("geometria.csv"))
    pred_path = ruta_contenida(experimento, Path("predicciones_validacion.csv"))
    metricas_path = ruta_contenida(experimento, Path("metricas.json"))
    _, geometria = revision._leer_csv(geometria_path, revision.COLUMNAS_GEOMETRIA)
    revision._validar_geometria(manifiesto, geometria)
    columnas_pred, predicciones = revision._leer_csv(pred_path)
    registros = revision.correlacionar(validacion, columnas_pred, predicciones)
    matriz_baseline = revision._matriz(registros)
    metricas_originales = json.loads(metricas_path.read_text(encoding="utf-8"))
    revision._validar_metricas(metricas_originales, registros, matriz_baseline)

    errores = []
    for registro in registros:
        if registro["muestra"]["clase"] == registro["prediccion"]["clase_predicha"]:
            continue
        errores.append(_fila_error(registro, len(errores) + 1))
    # El orden y los identificadores deben corresponder exactamente al informe
    # histórico ya generado, incluidos los hashes que allí se registraron.
    errores_path = ruta_contenida(informe_historico, Path("errores.csv"))
    resumen_path = ruta_contenida(informe_historico, Path("resumen.json"))
    _, errores_previos = revision._leer_csv(errores_path, set(revision.COLUMNAS_ERRORES))
    resumen_previo = json.loads(resumen_path.read_text(encoding="utf-8"))
    entradas_hash = {
        "manifiesto.csv": _sha256(ruta_contenida(dataset, Path("manifiesto.csv"))),
        "predicciones_validacion.csv": _sha256(pred_path),
        "geometria.csv": _sha256(geometria_path),
        "metricas.json": _sha256(metricas_path),
    }
    if resumen_previo.get("sha256_entradas") != entradas_hash:
        raise ValueError("Los hashes de entrada no coinciden con el informe histórico.")
    if _sha256(errores_path) != resumen_previo.get("sha256_errores_csv"):
        # El informe v2 existente no guarda el hash del CSV de errores; el hash
        # verificable se registra ahora en la procedencia de esta nueva etapa.
        esperado = resumen_previo.get("sha256_errores_csv")
        if esperado is not None:
            raise ValueError("El SHA-256 de errores.csv no coincide con su resumen.")
    campos_comparacion = (
        "id_error", "tipo_error", "posicion_validacion", "video", "segundo_video",
        "imagen", "objeto", "recorte", "clase_real", "clase_predicha",
    )
    if len(errores_previos) != len(errores) or any(
        any(previo[campo] != generado[campo] for campo in campos_comparacion)
        for previo, generado in zip(errores_previos, errores)
    ):
        raise ValueError("IDs/posiciones del informe histórico no coinciden con la correlación.")
    revisiones = _revisiones_humanas(errores)
    excluidas = _validar_mismo_marco(manifiesto, errores)
    evento = _validar_evento(eventos)

    posiciones_excluidas = {
        registro["posicion"] for registro in registros
        if (registro["muestra"]["video"], registro["muestra"]["imagen"]) == FOTOGRAMA_EXCLUIDO
    }
    conservados = [r for r in registros if r["posicion"] not in posiciones_excluidas]
    metricas_base = _resumen_metricas(registros)
    metricas_subconjunto = _resumen_metricas(conservados)
    # La métrica se limita al subconjunto posterior a inspección humana y no es
    # una nueva prueba independiente.
    grupos = Counter(
        (r["muestra"]["imagen"], r["muestra"]["clase"])
        for r in conservados
    )
    grupos_ambiguos = sum(cantidad > 1 for cantidad in grupos.values())

    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destino.name}.", dir=destino.parent) as temporal:
        staging = Path(temporal) / destino.name
        staging.mkdir()
        dataset_nuevo = staging / "dataset"
        salida_copia = copiar_dataset_filtrado(
            dataset, dataset_nuevo, excluidas,
        )
        with (staging / "revision_humana.csv").open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_REVISION)
            escritor.writeheader()
            escritor.writerows(revisiones)
        with (staging / "exclusiones.csv").open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_EXCLUSIONES)
            escritor.writeheader()
            escritor.writerows(salida_copia["exclusiones"])

        por_video_base = {fila["video"]: fila for fila in metricas_base["por_video"]}
        por_video_filtrado = {fila["video"]: fila for fila in metricas_subconjunto["por_video"]}
        videos = sorted(set(por_video_base) | set(por_video_filtrado))
        columnas_video = [
            "video", "baseline_total", "baseline_TN", "baseline_FP", "baseline_FN",
            "baseline_TP", "subconjunto_total", "subconjunto_TN", "subconjunto_FP",
            "subconjunto_FN", "subconjunto_TP",
        ]
        filas_video = []
        for video in videos:
            base = por_video_base.get(video, {"total": 0, "TN": 0, "FP": 0, "FN": 0, "TP": 0})
            post = por_video_filtrado.get(video, {"total": 0, "TN": 0, "FP": 0, "FN": 0, "TP": 0})
            filas_video.append({
                "video": video,
                **{f"baseline_{k}": base[k] for k in ("total", "TN", "FP", "FN", "TP")},
                **{f"subconjunto_{k}": post[k] for k in ("total", "TN", "FP", "FN", "TP")},
            })
        with (staging / "metricas_por_video.csv").open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=columnas_video)
            escritor.writeheader()
            escritor.writerows(filas_video)

        informe = {
            "estado": "recalculado desde predicciones autenticadas; sin inferencia ni entrenamiento",
            "dataset_original": dataset.name,
            "dataset_nuevo": "dataset",
            "experimento_modelo_ya_entrenado": experimento.name,
            "baseline_completo": metricas_base,
            "subconjunto_posterior_revision_humana": metricas_subconjunto,
            "comparacion": (
                "El subconjunto se definió después de inspección humana y exclusión "
                "conservadora; no constituye prueba independiente."
            ),
            "exclusion": {
                "video": FOTOGRAMA_EXCLUIDO[0],
                "imagen": FOTOGRAMA_EXCLUIDO[1],
                "segundo": "100.00",
                "recortes_excluidos": len(excluidas),
                "clases_excluidas": sorted({fila["clase"] for fila in excluidas}),
                "razon": RAZON_EXCLUSION,
                "procedencia": PROCEDENCIA_REVISION,
            },
            "correspondencia_scores": {
                "validada": "posición, imagen, vídeo y clase; geometría, argmax y matriz autenticados",
                "ambiguedad_individual": (
                    "predicciones_validacion.csv no guarda objeto/recorte; no se garantiza "
                    "la atribución de cada score a un objeto entre filas de la misma imagen "
                    "y clase"
                ),
                "grupos_imagen_clase_con_multiples_filas_conservadas": grupos_ambiguos,
            },
            "sha256_entradas_modelo": entradas_hash,
            "sha256_informe_historico_errores_csv": _sha256(errores_path),
            "sha256_resumen_historico": _sha256(resumen_path),
            "sha256_eventos_video_actualizado": _sha256(eventos),
            "evento_canonico": evento,
            "estado_verificacion_anotaciones_y_recortes": "verificados durante copia; originales intactos",
            "resumen_dataset_nuevo": salida_copia["resumen"],
        }
        (staging / "metricas_subconjunto.json").write_text(
            json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (staging / "procedencia.json").write_text(
            json.dumps({
                "decision": "No se modificaron clases ni etiquetas de origen.",
                "fuente_revision": str(informe_historico.relative_to(Path.cwd())),
                "sha256_errores_csv": _sha256(errores_path),
                "sha256_resumen_json": _sha256(resumen_path),
                "eventos_video": {
                    "ruta": str(eventos.relative_to(Path.cwd())),
                    "fila": evento,
                    "estado_previo_documentado": "limpio=si; nota=mismo roto sin cuadrados",
                    "estado_actual": "limpio=no; gráficos IA confirmados en E052",
                },
                "revision_humana": PROCEDENCIA_REVISION,
                "exclusion": RAZON_EXCLUSION,
                "sin_inferencia_ni_entrenamiento": True,
                "no_se_modifican": [
                    "informe histórico", "dataset original", "experimento/modelo",
                    "etiquetas originales",
                ],
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        salida_nueva_local(destino)
        staging.rename(destino)
    return informe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_entrenamiento_repartido_20261103"))
    parser.add_argument("--experimento", type=Path, default=Path("data/entrenamiento_mixto_repartido_20261103"))
    parser.add_argument("--informe-historico", type=Path, default=Path("data/revision_errores_repartido_20261103_v2"))
    parser.add_argument("--eventos", type=Path, default=Path("data/eventos_video.csv"))
    parser.add_argument("--salida", type=Path, default=Path("data/depuracion_revision_humana_20261103"))
    args = parser.parse_args()
    informe = aplicar_revision(
        args.dataset, args.experimento, args.informe_historico, args.eventos, args.salida
    )
    print(json.dumps({
        "dataset_nuevo": str(args.salida / "dataset"),
        "total_validacion_baseline": informe["baseline_completo"]["total"],
        "total_validacion_subconjunto": informe["subconjunto_posterior_revision_humana"]["total"],
        "matriz_subconjunto": informe["subconjunto_posterior_revision_humana"][
            "matriz_real_predicho_bueno_defectuoso"
        ],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
