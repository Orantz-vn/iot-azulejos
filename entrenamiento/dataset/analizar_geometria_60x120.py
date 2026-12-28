"""Compara la forma anotada con la proporción nominal 60x120 cm.

Uso desde la raíz del proyecto:
    python -m entrenamiento.dataset.analizar_geometria_60x120
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np

PROPORCION_NOMINAL = 2.0
TOLERANCIA_BORDE_PX = 2


def leer_csv(ruta: Path) -> list[dict[str, str]]:
    with ruta.open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def indices_validacion(
    manifiesto: list[dict[str, str]],
    predicciones: list[dict[str, str]],
) -> dict[tuple[str, str, str], dict[str, str]]:
    muestras = [fila for fila in manifiesto if fila["particion"] == "validacion"]
    if len(muestras) != len(predicciones):
        raise ValueError("El número de predicciones no coincide con las muestras de validación.")

    resultado = {}
    for muestra, prediccion in zip(muestras, predicciones):
        for campo in ("imagen", "video", "clase"):
            campo_prediccion = "clase_real" if campo == "clase" else campo
            if muestra[campo] != prediccion[campo_prediccion]:
                raise ValueError(
                    f"Predicciones y manifiesto desalineados en {muestra['imagen']} "
                    f"(campo {campo})."
                )
        clave = (muestra["imagen"], muestra["objeto"], muestra["particion"])
        if clave in resultado:
            raise ValueError(f"Objeto repetido en validación: {clave}")
        resultado[clave] = prediccion
    return resultado


def extraer_medidas(objeto: dict[str, Any]) -> tuple[float, int, float, float]:
    poligono = np.asarray(objeto.get("poligono"), dtype=np.float32)
    if poligono.ndim != 2 or poligono.shape[0] < 3 or poligono.shape[1] != 2:
        raise ValueError("Polígono inválido: se requieren al menos 3 vértices 2D.")

    rectangulo = cv2.minAreaRect(poligono.reshape(-1, 1, 2))
    ancho, alto = rectangulo[1]
    if ancho <= 0 or alto <= 0:
        raise ValueError("Rectángulo orientado vacío.")

    proporcion = max(ancho, alto) / min(ancho, alto)
    desviacion_relativa = abs(proporcion - PROPORCION_NOMINAL) / PROPORCION_NOMINAL
    xmin, ymin, xmax, ymax = (int(objeto[campo]) for campo in ("xmin", "ymin", "xmax", "ymax"))
    return proporcion, len(poligono), desviacion_relativa, float(max(xmax - xmin, ymax - ymin))


def analizar(
    manifiesto_path: Path,
    predicciones_path: Path,
    anotaciones_dir: Path,
    salida: Path,
) -> dict[str, Any]:
    manifiesto = leer_csv(manifiesto_path)
    predicciones = leer_csv(predicciones_path)
    por_prediccion = indices_validacion(manifiesto, predicciones)
    registros: list[dict[str, str | int | float]] = []
    cache: dict[str, dict[str, Any]] = {}

    for muestra in manifiesto:
        imagen = muestra["imagen"]
        if imagen not in cache:
            ruta = anotaciones_dir / f"{Path(imagen).stem}.json"
            if not ruta.is_file():
                raise FileNotFoundError(f"Falta anotación: {ruta}")
            cache[imagen] = json.loads(ruta.read_text(encoding="utf-8"))
        anotacion = cache[imagen]
        indice = int(muestra["objeto"])
        objetos = anotacion.get("objetos", [])
        if indice < 0 or indice >= len(objetos):
            raise ValueError(f"Objeto fuera de rango: {imagen} #{indice}")
        objeto = objetos[indice]
        if objeto.get("clase") != muestra["clase"]:
            raise ValueError(f"Clase distinta entre anotación y manifiesto: {imagen} #{indice}")

        proporcion, vertices, desviacion, _ = extraer_medidas(objeto)
        ancho, alto = int(anotacion["ancho"]), int(anotacion["alto"])
        poligono = np.asarray(objeto["poligono"], dtype=np.float32)
        toca_borde = bool(
            (poligono[:, 0] <= TOLERANCIA_BORDE_PX).any()
            or (poligono[:, 1] <= TOLERANCIA_BORDE_PX).any()
            or (poligono[:, 0] >= ancho - 1 - TOLERANCIA_BORDE_PX).any()
            or (poligono[:, 1] >= alto - 1 - TOLERANCIA_BORDE_PX).any()
        )

        fila: dict[str, str | int | float] = {
            "imagen": imagen,
            "video": muestra["video"],
            "objeto": indice,
            "clase_real": muestra["clase"],
            "particion": muestra["particion"],
            "vertices_poligono": vertices,
            "proporcion_largo_corto": proporcion,
            "desviacion_relativa_vs_2a1": desviacion,
            "toca_borde_fotograma": int(toca_borde),
        }
        clave = (imagen, muestra["objeto"], muestra["particion"])
        if muestra["particion"] == "validacion":
            prediccion = por_prediccion[clave]
            fila.update(
                {
                    "clase_predicha": prediccion["clase_predicha"],
                    "prob_bueno": float(prediccion["prob_bueno"]),
                    "prob_defectuoso": float(prediccion["prob_defectuoso"]),
                    "error": int(prediccion["clase_predicha"] != muestra["clase"]),
                }
            )
        else:
            fila.update(
                {
                    "clase_predicha": "",
                    "prob_bueno": "",
                    "prob_defectuoso": "",
                    "error": "",
                }
            )
        registros.append(fila)

    salida.mkdir(parents=True, exist_ok=True)
    columnas = [
        "imagen", "video", "objeto", "clase_real", "particion",
        "vertices_poligono", "proporcion_largo_corto", "desviacion_relativa_vs_2a1",
        "toca_borde_fotograma", "clase_predicha", "prob_bueno",
        "prob_defectuoso", "error",
    ]
    with (salida / "analisis_geometria_60x120.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(registros)

    grupos: dict[tuple[str, str, str, str], list[dict[str, str | int | float]]] = defaultdict(list)
    for registro in registros:
        resultado = "todos"
        if registro["particion"] == "validacion":
            resultado = "error" if registro["error"] == 1 else "acierto"
        grupos[
            (
                str(registro["particion"]),
                str(registro["video"]),
                str(registro["clase_real"]),
                resultado,
            )
        ].append(registro)

    resumen_grupos = []
    for (particion, video, clase, resultado), grupo in sorted(grupos.items()):
        resumen_grupos.append(
            {
                "particion": particion,
                "video": video,
                "clase": clase,
                "resultado": resultado,
                "muestras": len(grupo),
                "mediana_proporcion_largo_corto": median(
                    float(registro["proporcion_largo_corto"]) for registro in grupo
                ),
                "mediana_desviacion_relativa_2a1": median(
                    float(registro["desviacion_relativa_vs_2a1"]) for registro in grupo
                ),
                "muestras_tocan_borde_fotograma": sum(
                    int(registro["toca_borde_fotograma"]) for registro in grupo
                ),
            }
        )

    errores = [
        {
            "imagen": registro["imagen"],
            "video": registro["video"],
            "objeto": registro["objeto"],
            "real": registro["clase_real"],
            "predicha": registro["clase_predicha"],
            "prob_defectuoso": registro["prob_defectuoso"],
            "proporcion_largo_corto": registro["proporcion_largo_corto"],
            "desviacion_relativa_vs_2a1": registro["desviacion_relativa_vs_2a1"],
            "toca_borde_fotograma": registro["toca_borde_fotograma"],
        }
        for registro in registros
        if registro["particion"] == "validacion" and registro["error"] == 1
    ]
    informe = {
        "proporcion_nominal_largo_corto": PROPORCION_NOMINAL,
        "medida": "rectángulo mínimo orientado sobre el polígono SAM",
        "resumen": resumen_grupos,
        "errores_validacion": errores,
        "interpretacion": (
            "Comparación descriptiva, no regla de clasificación. La relación puede "
            "variar por perspectiva, oclusión, encuadre parcial y errores de máscara. "
            "El dataset no indica si cada pieza está completa; tocar el borde del "
            "fotograma solo es una señal de posible truncamiento. No se convierte "
            "la relación en centímetros sin calibración geométrica de cámara."
        ),
    }
    (salida / "analisis_geometria_60x120.json").write_text(
        json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return informe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_sam"))
    parser.add_argument("--predicciones", type=Path, default=Path("data/entrenamiento_sam/predicciones_validacion.csv"))
    parser.add_argument("--anotaciones", type=Path, default=Path("data/etiquetas_sam"))
    parser.add_argument("--salida", type=Path, default=Path("data/entrenamiento_sam"))
    args = parser.parse_args()
    informe = analizar(
        args.dataset / "manifiesto.csv",
        args.predicciones,
        args.anotaciones,
        args.salida,
    )
    print(f"Informe geométrico escrito en {args.salida}")
    print(json.dumps(informe["resumen"], ensure_ascii=False, indent=2))
    print(f"Errores de validación detallados: {len(informe['errores_validacion'])}")


if __name__ == "__main__":
    main()
