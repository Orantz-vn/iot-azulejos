"""Prepara la revisión local de errores de validación de un experimento.

Relaciona cada fila de ``predicciones_validacion.csv`` con su objeto y recorte
del manifiesto usado al entrenar. El CSV antiguo no guarda objeto ni recorte,
así que la unión es por posición y solo se acepta si se acredita el mismo orden
que usó el entrenador (filas ``validacion`` del manifiesto en orden de archivo):
cada posición debe coincidir en imagen, vídeo y clase con predicciones y con
``geometria.csv`` (que sí guarda el objeto), y la matriz con ``metricas.json``.
No modifica etiquetas, datasets ni experimentos; escribe una carpeta nueva.

Uso desde la raíz del proyecto con el entorno .venv-sam:
    python -m entrenamiento.dataset.revisar_errores_validacion
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .rutas_seguras import ruta_contenida, ruta_local, ruta_relativa, salida_nueva_local

CLASES = ("bueno", "defectuoso")
COLUMNAS_PREDICCIONES = [
    "imagen", "video", "clase_real", "clase_predicha", "prob_bueno", "prob_defectuoso",
]
COLUMNAS_MANIFIESTO = {"recorte", "clase", "video", "imagen", "objeto", "particion"}
COLUMNAS_GEOMETRIA = {"imagen", "video", "objeto", "clase", "particion"}
COLUMNAS_ERRORES = [
    "id_error", "tipo_error", "posicion_validacion", "video", "segundo_video",
    "imagen", "origen", "objeto", "recorte", "etiqueta_original", "clase_real",
    "clase_predicha", "prob_bueno", "prob_defectuoso", "estado_revision", "observacion",
]
COLUMNAS_RESUMEN = [
    "video", "validacion_total", "reales_bueno", "reales_defectuoso",
    "verdaderos_negativos", "falsos_positivos", "falsos_negativos",
    "verdaderos_positivos", "errores",
]
EXTENSIONES_RECORTE = {".jpg", ".jpeg", ".png"}
TOLERANCIA_SUMA = 1e-4
# Constante: sin red, scripts ni formularios; solo imágenes locales y estilo propio.
POLITICA_CSP = (
    "default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; "
    "base-uri 'none'; form-action 'none'"
)
PATRON_SEGUNDO = re.compile(r"_t(\d+)\.(\d+)s\.[A-Za-z]+$")
AVISO_CORRESPONDENCIA = (
    "Limitación: predicciones_validacion.csv antiguo no contiene objeto ni recorte; "
    "la asignación se hace por el orden del productor. geometria.csv corrobora el "
    "orden del manifiesto, pero no permite detectar una permuta de scores entre "
    "filas de la misma imagen y clase. La correspondencia individual de esos scores "
    "no está garantizada."
)


def _leer_csv(ruta: Path, requeridas: set[str] | None = None) -> tuple[list[str], list[dict[str, str]]]:
    # Misma lectura que el entrenador (utf-8, sin BOM implícito).
    with ruta.open(encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        columnas = list(lector.fieldnames or [])
        if requeridas and not requeridas.issubset(columnas):
            raise ValueError(f"Columnas ausentes en {ruta.name}: {sorted(requeridas - set(columnas))}")
        filas = list(lector)
    if any(None in fila or None in fila.values() for fila in filas):
        raise ValueError(f"Filas con número de columnas incorrecto en {ruta.name}.")
    return columnas, filas


def _archivo(base: Path, nombre: str) -> Path:
    ruta = ruta_contenida(base, Path(nombre))
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {nombre} en {base}")
    return ruta


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _probabilidad(valor: str, campo: str, posicion: int) -> float:
    try:
        numero = float(valor)
    except ValueError as error:
        raise ValueError(f"Probabilidad no numérica en posición {posicion} ({campo}): {valor!r}") from error
    if not math.isfinite(numero) or not 0.0 <= numero <= 1.0:
        raise ValueError(f"Probabilidad fuera de [0, 1] o no finita en posición {posicion} ({campo}): {valor!r}")
    return numero


def _validar_manifiesto(dataset: Path, filas: list[dict[str, str]]) -> list[dict[str, str]]:
    if any(fila["particion"] not in {"train", "validacion", "prueba"} for fila in filas):
        raise ValueError("El manifiesto contiene una partición desconocida.")
    validacion = [fila for fila in filas if fila["particion"] == "validacion"]
    if not validacion:
        raise ValueError("El manifiesto no tiene filas de validación.")
    objetos: set[tuple[str, str]] = set()
    recortes: set[str] = set()
    for fila in validacion:
        if fila["clase"] not in CLASES:
            raise ValueError(f"Clase no válida en el manifiesto: {fila['clase']!r}")
        if not fila["objeto"].isdigit():
            raise ValueError(f"Índice de objeto inválido: {fila['objeto']!r}")
        clave = (fila["imagen"], fila["objeto"])
        if clave in objetos:
            raise ValueError(f"Objeto repetido en validación: {clave}")
        if fila["recorte"] in recortes:
            raise ValueError(f"Recorte repetido en validación: {fila['recorte']!r}")
        objetos.add(clave)
        recortes.add(fila["recorte"])
        relativa = ruta_relativa(fila["recorte"], "recorte")
        if relativa.parts[0] != "crops" or relativa.suffix.lower() not in EXTENSIONES_RECORTE:
            raise ValueError(f"Recorte fuera de crops/ o con formato no permitido: {fila['recorte']!r}")
        if not ruta_contenida(dataset, relativa).is_file():
            raise FileNotFoundError(f"Falta el recorte: {fila['recorte']}")
    return validacion


def _validar_geometria(manifiesto: list[dict[str, str]], geometria: list[dict[str, str]]) -> None:
    # El entrenador escribe geometria.csv con train + validacion en el orden del manifiesto.
    esperado = [
        tuple(fila[campo] for campo in ("imagen", "video", "objeto", "clase", "particion"))
        for particion in ("train", "validacion")
        for fila in manifiesto if fila["particion"] == particion
    ]
    obtenido = [
        tuple(fila[campo] for campo in ("imagen", "video", "objeto", "clase", "particion"))
        for fila in geometria
    ]
    if len(esperado) != len(obtenido):
        raise ValueError(
            f"geometria.csv tiene {len(obtenido)} filas y el manifiesto {len(esperado)}; "
            "no se acredita el orden del entrenamiento."
        )
    for posicion, (a, b) in enumerate(zip(esperado, obtenido), start=1):
        if a != b:
            raise ValueError(
                f"geometria.csv y el manifiesto difieren en la fila {posicion}: {b} != {a}; "
                "no se acredita el orden imagen/objeto del entrenamiento."
            )


def correlacionar(
    validacion: list[dict[str, str]],
    columnas_predicciones: list[str],
    predicciones: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if columnas_predicciones != COLUMNAS_PREDICCIONES:
        raise ValueError(f"Columnas de predicciones inesperadas: {columnas_predicciones}")
    if len(predicciones) != len(validacion):
        raise ValueError(
            f"La longitud no coincide: {len(predicciones)} predicciones y "
            f"{len(validacion)} filas de validación."
        )
    registros = []
    for posicion, (muestra, prediccion) in enumerate(zip(validacion, predicciones), start=1):
        for campo_muestra, campo_prediccion in (
            ("imagen", "imagen"), ("video", "video"), ("clase", "clase_real"),
        ):
            if muestra[campo_muestra] != prediccion[campo_prediccion]:
                raise ValueError(
                    f"Predicciones y manifiesto desalineados en la posición {posicion} "
                    f"(campo {campo_prediccion})."
                )
        if prediccion["clase_predicha"] not in CLASES:
            raise ValueError(f"Clase predicha no válida en posición {posicion}: {prediccion['clase_predicha']!r}")
        probs = [
            _probabilidad(prediccion[f"prob_{clase}"], f"prob_{clase}", posicion) for clase in CLASES
        ]
        if abs(sum(probs) - 1.0) > TOLERANCIA_SUMA:
            raise ValueError(f"Las probabilidades no suman 1 en la posición {posicion}.")
        # np.argmax devuelve el primer máximo: en empate, "bueno".
        argmax = CLASES[max(range(len(CLASES)), key=lambda i: (probs[i], -i))]
        if prediccion["clase_predicha"] != argmax:
            raise ValueError(f"clase_predicha no coincide con el argmax de probabilidades en posición {posicion}.")
        registros.append({"posicion": posicion, "muestra": muestra, "prediccion": prediccion})
    return registros


def _matriz(registros: list[dict[str, Any]]) -> list[list[int]]:
    matriz = [[0 for _ in CLASES] for _ in CLASES]
    for registro in registros:
        real = CLASES.index(registro["muestra"]["clase"])
        predicha = CLASES.index(registro["prediccion"]["clase_predicha"])
        matriz[real][predicha] += 1
    return matriz


def _validar_metricas(metricas: dict[str, Any], registros: list[dict[str, Any]], matriz: list[list[int]]) -> None:
    if metricas.get("clases") != list(CLASES):
        raise ValueError("Las clases de metricas.json no coinciden.")
    if metricas.get("total") != len(registros):
        raise ValueError("El total de metricas.json no coincide con las predicciones.")
    if metricas.get("matriz_confusion_filas_real_columnas_predicho") != matriz:
        raise ValueError("La matriz de metricas.json no coincide con las predicciones.")
    if "validacion_muestras" in metricas and metricas["validacion_muestras"] != len(registros):
        raise ValueError("validacion_muestras de metricas.json no coincide.")
    videos = sorted({r["muestra"]["video"] for r in registros})
    if "videos_validacion" in metricas and metricas["videos_validacion"] != videos:
        raise ValueError("videos_validacion de metricas.json no coincide.")


def _segundo(imagen: str) -> str:
    coincidencia = PATRON_SEGUNDO.search(imagen)
    return f"{int(coincidencia.group(1))}.{coincidencia.group(2)}" if coincidencia else ""


def _celda(valor: str) -> str:
    # Ignora whitespace y controles iniciales al buscar prefijos de fórmula.
    # Categorías Cc/Cf cubren controles y formato Unicode, p. ej. tabuladores,
    # saltos de línea, marcas direccionales y espacios de ancho cero.
    posicion = 0
    while posicion < len(valor):
        caracter = valor[posicion]
        if caracter.isspace() or unicodedata.category(caracter) in {"Cc", "Cf"}:
            posicion += 1
            continue
        break
    return "'" + valor if posicion < len(valor) and valor[posicion] in {"=", "+", "-", "@"} else valor


def _href(dataset: Path, salida: Path, recorte: str) -> str:
    try:
        relativa = os.path.relpath(dataset / ruta_relativa(recorte, "recorte"), salida)
    except ValueError as error:
        raise ValueError("Dataset y salida deben estar en la misma unidad para enlazar recortes.") from error
    return "/".join(quote(parte, safe="") for parte in Path(relativa).parts)


def _html(errores: list[dict[str, str]], resumen_video: list[dict[str, Any]], resumen: dict[str, Any]) -> str:
    e = lambda valor: html.escape(str(valor), quote=True)  # noqa: E731
    filas_video = "\n".join(
        "<tr>" + "".join(f"<td>{e(fila[c])}</td>" for c in COLUMNAS_RESUMEN) + "</tr>"
        for fila in resumen_video
    )
    filas_error = []
    for error in errores:
        href = e(error["_href"])
        filas_error.append(
            '<tr class="error">'
            f'<td>{e(error["id_error"])}</td><td class="{e(error["tipo_error"])}">{e(error["tipo_error"])}</td>'
            f'<td><a href="{href}"><img src="{href}" alt="{e(error["recorte"])}" loading="lazy" width="160" height="160"></a></td>'
            f'<td>{e(error["video"])}</td><td>{e(error["segundo_video"])}</td>'
            f'<td>{e(error["origen"])}<br><small>{e(error["imagen"])}</small></td>'
            f'<td>{e(error["objeto"])}</td><td>{e(error["clase_real"])}</td>'
            f'<td>{e(error["clase_predicha"])}</td><td>{e(error["prob_defectuoso"])}</td>'
            f'<td>{e(error["posicion_validacion"])}</td><td><small>{e(error["recorte"])}</small></td>'
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{POLITICA_CSP}">
<meta name="referrer" content="no-referrer">
<title>Revisión pendiente de errores de validación</title>
<style>
body {{ font-family: sans-serif; margin: 1em; }}
table {{ border-collapse: collapse; }}
td, th {{ border: 1px solid #999; padding: 4px; vertical-align: top; }}
.FP {{ background: #ffe9c7; }}
.FN {{ background: #ffd0d0; }}
.aviso {{ border: 2px solid #c60; padding: 0.5em; }}
</style>
</head>
<body>
<h1>Revisión pendiente de errores de validación</h1>
<p class="aviso">Estado: <strong>revisión pendiente</strong>. Este informe solo enumera
discrepancias entre la etiqueta del manifiesto y la predicción del modelo. No se ha
modificado ninguna etiqueta ni se ha decidido cuál de las dos es la correcta. Anotar
observaciones en la columna <code>observacion</code> de <code>errores.csv</code>.</p>
<p class="aviso">{e(AVISO_CORRESPONDENCIA)}</p>
<p>Experimento: {e(resumen["experimento"])}. Dataset: {e(resumen["dataset"])}.
Validación: {e(resumen["total_validacion"])} recortes; matriz real/predicho
(bueno, defectuoso): {e(resumen["matriz"])}. Errores: {e(resumen["errores"])}
(FP={e(resumen["falsos_positivos"])}: bueno predicho defectuoso;
FN={e(resumen["falsos_negativos"])}: defectuoso predicho bueno).
Score = probabilidad de defectuoso.</p>
<h2>Resumen por vídeo</h2>
<table>
<tr>{"".join(f"<th>{e(c)}</th>" for c in COLUMNAS_RESUMEN)}</tr>
{filas_video}
</table>
<h2>Errores</h2>
<table>
<tr><th>ID</th><th>Tipo</th><th>Recorte</th><th>Vídeo</th><th>Segundo</th>
<th>Fotograma original / imagen</th><th>Objeto</th><th>Clase real</th>
<th>Clase predicha</th><th>Score defectuoso</th><th>Posición validación</th><th>Ruta recorte (dataset)</th></tr>
{chr(10).join(filas_error)}
</table>
</body>
</html>
"""


def generar_revision(
    dataset: Path,
    experimento: Path,
    salida: Path,
    *,
    fp_esperados: int | None = None,
    fn_esperados: int | None = None,
) -> dict[str, Any]:
    dataset = ruta_local(dataset)
    experimento = ruta_local(experimento)
    salida_resuelta = salida_nueva_local(salida)
    if not dataset.is_dir() or not experimento.is_dir():
        raise FileNotFoundError("El dataset y el experimento deben ser carpetas existentes.")
    for entrada in (dataset, experimento):
        if salida_resuelta == entrada or entrada in salida_resuelta.parents:
            raise ValueError("La salida no puede estar dentro del dataset ni del experimento.")

    ruta_manifiesto = _archivo(dataset, "manifiesto.csv")
    ruta_predicciones = _archivo(experimento, "predicciones_validacion.csv")
    ruta_geometria = _archivo(experimento, "geometria.csv")
    ruta_metricas = _archivo(experimento, "metricas.json")

    _, manifiesto = _leer_csv(ruta_manifiesto, COLUMNAS_MANIFIESTO)
    validacion = _validar_manifiesto(dataset, manifiesto)
    _, geometria = _leer_csv(ruta_geometria, COLUMNAS_GEOMETRIA)
    _validar_geometria(manifiesto, geometria)
    columnas, predicciones = _leer_csv(ruta_predicciones)
    registros = correlacionar(validacion, columnas, predicciones)
    matriz = _matriz(registros)
    _validar_metricas(json.loads(ruta_metricas.read_text(encoding="utf-8")), registros, matriz)

    fp, fn = matriz[0][1], matriz[1][0]
    if (fp_esperados is not None and fp != fp_esperados) or (
        fn_esperados is not None and fn != fn_esperados
    ):
        raise ValueError(f"Recuentos distintos de los esperados: FP={fp}, FN={fn}.")

    errores: list[dict[str, str]] = []
    for registro in registros:
        muestra, prediccion = registro["muestra"], registro["prediccion"]
        if muestra["clase"] == prediccion["clase_predicha"]:
            continue
        errores.append({
            "id_error": f"E{len(errores) + 1:03d}",
            "tipo_error": "FP" if muestra["clase"] == "bueno" else "FN",
            "posicion_validacion": str(registro["posicion"]),
            "video": muestra["video"],
            "segundo_video": _segundo(muestra["imagen"]),
            "imagen": muestra["imagen"],
            "origen": muestra.get("origen", ""),
            "objeto": muestra["objeto"],
            "recorte": muestra["recorte"],
            "etiqueta_original": muestra.get("etiqueta_original", ""),
            "clase_real": muestra["clase"],
            "clase_predicha": prediccion["clase_predicha"],
            "prob_bueno": prediccion["prob_bueno"],
            "prob_defectuoso": prediccion["prob_defectuoso"],
            "estado_revision": "pendiente",
            "observacion": "",
            "_href": _href(dataset, salida_resuelta, muestra["recorte"]),
        })

    resumen_video = []
    for video in sorted({r["muestra"]["video"] for r in registros}):
        cuenta = Counter(
            (r["muestra"]["clase"], r["prediccion"]["clase_predicha"])
            for r in registros if r["muestra"]["video"] == video
        )
        resumen_video.append({
            "video": video,
            "validacion_total": sum(cuenta.values()),
            "reales_bueno": cuenta["bueno", "bueno"] + cuenta["bueno", "defectuoso"],
            "reales_defectuoso": cuenta["defectuoso", "bueno"] + cuenta["defectuoso", "defectuoso"],
            "verdaderos_negativos": cuenta["bueno", "bueno"],
            "falsos_positivos": cuenta["bueno", "defectuoso"],
            "falsos_negativos": cuenta["defectuoso", "bueno"],
            "verdaderos_positivos": cuenta["defectuoso", "defectuoso"],
            "errores": cuenta["bueno", "defectuoso"] + cuenta["defectuoso", "bueno"],
        })

    resumen: dict[str, Any] = {
        "estado": "revision pendiente; ninguna etiqueta modificada",
        "dataset": dataset.name,
        "experimento": experimento.name,
        "total_validacion": len(registros),
        "matriz": matriz,
        "errores": len(errores),
        "falsos_positivos": fp,
        "falsos_negativos": fn,
        "correspondencia": (
            "por posición; validada imagen/vídeo/clase contra predicciones, "
            "imagen/vídeo/objeto/clase/partición contra geometria.csv, argmax y matriz de metricas.json"
        ),
        "limitacion_correspondencia": AVISO_CORRESPONDENCIA,
        "sha256_entradas": {
            "manifiesto.csv": _sha256(ruta_manifiesto),
            "predicciones_validacion.csv": _sha256(ruta_predicciones),
            "geometria.csv": _sha256(ruta_geometria),
            "metricas.json": _sha256(ruta_metricas),
        },
    }

    salida_resuelta.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{salida_resuelta.name}.", dir=salida_resuelta.parent) as temporal:
        staging = Path(temporal) / salida_resuelta.name
        staging.mkdir()
        with (staging / "errores.csv").open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_ERRORES, extrasaction="ignore")
            escritor.writeheader()
            escritor.writerows({c: _celda(error[c]) for c in COLUMNAS_ERRORES} for error in errores)
        with (staging / "resumen_por_video.csv").open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_RESUMEN)
            escritor.writeheader()
            escritor.writerows({**fila, "video": _celda(fila["video"])} for fila in resumen_video)
        (staging / "resumen.json").write_text(
            json.dumps({**resumen, "por_video": resumen_video}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (staging / "index.html").write_text(_html(errores, resumen_video, resumen), encoding="utf-8")
        salida_nueva_local(salida)
        staging.rename(salida_resuelta)
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_entrenamiento_repartido_20261103"))
    parser.add_argument("--experimento", type=Path, default=Path("data/entrenamiento_mixto_repartido_20261103"))
    parser.add_argument("--salida", type=Path, default=Path("data/revision_errores_repartido_20261103_v2"))
    parser.add_argument("--fp-esperados", type=int, default=None)
    parser.add_argument("--fn-esperados", type=int, default=None)
    args = parser.parse_args()
    resumen = generar_revision(
        args.dataset, args.experimento, args.salida,
        fp_esperados=args.fp_esperados, fn_esperados=args.fn_esperados,
    )
    print(json.dumps({k: resumen[k] for k in ("total_validacion", "matriz", "errores",
                                              "falsos_positivos", "falsos_negativos")}))
    print(f"Revisión preparada: {args.salida / 'index.html'}")


if __name__ == "__main__":
    main()