"""Entrena un clasificador Keras de recortes y lo exporta a TFLite float32 (beta Android).

Modelo DEMO: no validado industrialmente. Uso desde la raíz con el entorno .venv:
    python -m entrenamiento.dataset.entrenar_clasificador_tflite --salida data/clasificador_tflite_AAAAMMDD
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .anotaciones import rechazar_clasificacion, rechazar_filas_clasificacion
from .recortes import RELLENO, TAMANO
from .rutas_seguras import ruta_contenida, ruta_local, ruta_relativa, salida_nueva_local

CLASES = ("bueno", "defectuoso")
PARTICIONES = ("train", "validacion", "prueba")
DATASET = Path("data/depuracion_revision_humana_20261103/dataset")
NOMBRE_TFLITE = "clasificador_azulejos.tflite"
TOLERANCIA_TFLITE = 1e-3


def cargar_manifiesto(base: Path) -> dict[str, list[dict[str, str]]]:
    base = ruta_local(base)
    rechazar_clasificacion(base)
    with ruta_contenida(base, Path("manifiesto.csv")).open(encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    rechazar_filas_clasificacion(filas)
    particiones: dict[str, list[dict[str, str]]] = {nombre: [] for nombre in PARTICIONES}
    for fila in filas:
        if fila["particion"] not in particiones:
            raise ValueError(f"Partición desconocida: {fila['particion']!r}")
        if fila["clase"] not in CLASES:
            raise ValueError(f"Clase desconocida: {fila['clase']!r}")
        if not ruta_contenida(base, ruta_relativa(fila["recorte"], "recorte")).is_file():
            raise FileNotFoundError(f"Falta el recorte: {fila['recorte']}")
        particiones[fila["particion"]].append(fila)

    videos = {nombre: {fila["video"] for fila in grupo} for nombre, grupo in particiones.items()}
    for i, primera in enumerate(PARTICIONES):
        for segunda in PARTICIONES[i + 1:]:
            if videos[primera] & videos[segunda]:
                raise ValueError(f"Hay vídeos compartidos entre {primera} y {segunda}.")
    for nombre in ("train", "validacion"):
        presentes = {fila["clase"] for fila in particiones[nombre]}
        if presentes != set(CLASES):
            raise ValueError(f"{nombre} debe contener ambas clases; contiene {sorted(presentes)}.")
    return particiones


def metricas(reales: list[int], prob_defecto: list[float], umbral: float = 0.5) -> dict[str, Any]:
    if len(reales) != len(prob_defecto):
        raise ValueError("Número de etiquetas y probabilidades distinto.")
    if not reales:
        return {"total": 0, "estado": "sin_muestras"}
    predichas = [int(p >= umbral) for p in prob_defecto]
    matriz = [[0, 0], [0, 0]]
    for real, predicha in zip(reales, predichas):
        matriz[real][predicha] += 1
    (vn, fp), (fn, vp) = matriz
    return {
        "total": len(reales),
        "umbral_defectuoso": umbral,
        "matriz_confusion_filas_real_columnas_predicho": matriz,
        "clases": list(CLASES),
        "accuracy": (vn + vp) / len(reales),
        "falsas_alarmas_bueno_predicho_defectuoso": fp,
        "falsos_negativos_defectuoso_predicho_bueno": fn,
        "recall_defectuoso": vp / (vp + fn) if vp + fn else None,
        "precision_defectuoso": vp / (vp + fp) if vp + fp else None,
        "tasa_falsas_alarmas": fp / (vn + fp) if vn + fp else None,
        "soporte": {"bueno": vn + fp, "defectuoso": fn + vp},
    }


def metricas_agrupadas(
    filas: list[dict[str, str]], reales: list[int], prob_defecto: list[float], campo: str
) -> dict[str, Any]:
    grupos = sorted({fila.get(campo, "") for fila in filas})
    return {
        grupo: metricas(
            [r for f, r in zip(filas, reales) if f.get(campo, "") == grupo],
            [p for f, p in zip(filas, prob_defecto) if f.get(campo, "") == grupo],
        )
        for grupo in grupos
    }


def pesos_clase(train: list[dict[str, str]]) -> dict[int, float]:
    cuenta = Counter(fila["clase"] for fila in train)
    return {i: len(train) / (len(CLASES) * cuenta[clase]) for i, clase in enumerate(CLASES)}


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def crear_modelo(pesos: str | None = "imagenet"):
    import keras

    base = keras.applications.MobileNetV3Small(
        input_shape=(TAMANO, TAMANO, 3), include_top=False, weights=pesos,
        pooling="avg", include_preprocessing=True,
    )
    base.trainable = False
    entrada = keras.Input((TAMANO, TAMANO, 3), name="imagen_rgb_0_255")
    x = base(entrada, training=False)
    x = keras.layers.Dropout(0.2)(x)
    salida = keras.layers.Dense(len(CLASES), activation="softmax", name="probabilidades")(x)
    return keras.Model(entrada, salida)


def cargar_imagenes(base: Path, filas: list[dict[str, str]]) -> np.ndarray:
    import cv2

    imagenes = np.empty((len(filas), TAMANO, TAMANO, 3), dtype=np.float32)
    for i, fila in enumerate(filas):
        ruta = ruta_contenida(base, ruta_relativa(fila["recorte"], "recorte"))
        bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"No se pudo decodificar el recorte: {fila['recorte']}")
        if bgr.shape[:2] != (TAMANO, TAMANO):
            raise ValueError(f"El recorte no es {TAMANO}x{TAMANO}: {fila['recorte']}")
        imagenes[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return imagenes


def aumentar(imagenes, etiquetas):
    import tensorflow as tf

    imagenes = tf.image.random_flip_left_right(imagenes)
    imagenes = tf.image.random_brightness(imagenes, 0.12 * 255.0)
    imagenes = tf.image.random_contrast(imagenes, 0.88, 1.12)
    return tf.clip_by_value(imagenes, 0.0, 255.0), etiquetas


def exportar_tflite(modelo, ruta: Path) -> None:
    import tensorflow as tf

    ruta.write_bytes(tf.lite.TFLiteConverter.from_keras_model(modelo).convert())


def predecir_tflite(ruta: Path, imagenes: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter

    interprete = Interpreter(model_path=str(ruta))
    interprete.allocate_tensors()
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    if list(entrada["shape"]) != [1, TAMANO, TAMANO, 3] or list(salida["shape"]) != [1, len(CLASES)]:
        raise ValueError(f"Forma TFLite inesperada: {entrada['shape']} -> {salida['shape']}")
    resultados = np.empty((len(imagenes), len(CLASES)), dtype=np.float32)
    for i, imagen in enumerate(imagenes):
        interprete.set_tensor(entrada["index"], imagen[np.newaxis])
        interprete.invoke()
        resultados[i] = interprete.get_tensor(salida["index"])[0]
    return resultados


def contrato(ruta_tflite: Path, dataset: Path, nombre_dataset: str,
             resumen: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": 1,
        "estado": "DEMO_NO_VALIDADO",
        "modelo": ruta_tflite.name,
        "sha256": sha256(ruta_tflite),
        "entrada": {
            "forma": [1, TAMANO, TAMANO, 3],
            "tipo": "float32",
            "canales": "RGB",
            "rango": [0.0, 255.0],
            "normalizacion": "incluida en el modelo (MobileNetV3 include_preprocessing)",
            "preprocesado": (
                f"ROI que encuadre un único azulejo con ~5% de margen; letterbox a {TAMANO}x{TAMANO} "
                f"conservando proporción, centrado, relleno RGB {list(RELLENO)}"
            ),
        },
        "salida": {"forma": [1, len(CLASES)], "tipo": "float32", "clases": list(CLASES),
                   "activacion": "softmax"},
        "dataset": {"ruta": nombre_dataset, "manifiesto_sha256": sha256(dataset / "manifiesto.csv")},
        "validacion": resumen,
        "limitaciones": (
            "Validación exploratoria sin prueba independiente; muy pocos defectuosos de vídeo. "
            "No usar para operar la línea ni como aviso real."
        ),
    }


def entrenar(dataset: Path, salida: Path, epocas: int, tamano_lote: int, semilla: int,
             pesos: str | None = "imagenet") -> dict[str, Any]:
    import keras
    import tensorflow as tf

    salida = salida_nueva_local(salida)
    particiones = cargar_manifiesto(dataset)
    nombre_dataset = dataset.name if dataset.is_absolute() else dataset.as_posix()
    dataset = ruta_local(dataset)
    random.seed(semilla)
    np.random.seed(semilla)
    keras.utils.set_random_seed(semilla)

    train, validacion = particiones["train"], particiones["validacion"]
    x_train = cargar_imagenes(dataset, train)
    y_train = np.array([CLASES.index(f["clase"]) for f in train])
    x_val = cargar_imagenes(dataset, validacion)
    y_val = np.array([CLASES.index(f["clase"]) for f in validacion])

    lotes_train = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(train), seed=semilla).batch(tamano_lote).map(aumentar)
    )
    lotes_val = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(tamano_lote)

    modelo = crear_modelo(pesos)
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    historial = modelo.fit(lotes_train, validation_data=lotes_val, epochs=epocas,
                           class_weight=pesos_clase(train), verbose=2)

    salida.mkdir(parents=True)
    modelo.save(salida / "modelo.keras")
    ruta_tflite = salida / NOMBRE_TFLITE
    exportar_tflite(modelo, ruta_tflite)

    prob_keras = modelo.predict(x_val, batch_size=tamano_lote, verbose=0)
    prob_tflite = predecir_tflite(ruta_tflite, x_val)
    diferencia = float(np.max(np.abs(prob_keras - prob_tflite)))
    if diferencia > TOLERANCIA_TFLITE:
        raise RuntimeError(f"TFLite difiere de Keras: {diferencia:.6f} > {TOLERANCIA_TFLITE}")

    reales = y_val.tolist()
    prob_defecto = prob_tflite[:, 1].tolist()
    resultado = {
        "validacion_tflite": metricas(reales, prob_defecto),
        "por_origen": metricas_agrupadas(validacion, reales, prob_defecto, "tipo_origen"),
        "por_video": metricas_agrupadas(validacion, reales, prob_defecto, "video"),
        "diferencia_max_keras_tflite": diferencia,
        "conteos": {n: dict(Counter(f["clase"] for f in g)) for n, g in particiones.items()},
        "prueba_independiente": None,
        "historial": {k: [float(v) for v in vs] for k, vs in historial.history.items()},
        "configuracion": {"epocas": epocas, "tamano_lote": tamano_lote, "semilla": semilla,
                          "pesos_base": pesos, "base": "MobileNetV3Small congelada"},
    }
    (salida / "metricas.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    resumen = {k: resultado["validacion_tflite"][k] for k in (
        "total", "accuracy", "matriz_confusion_filas_real_columnas_predicho",
        "falsas_alarmas_bueno_predicho_defectuoso", "falsos_negativos_defectuoso_predicho_bueno")}
    (salida / "contrato.json").write_text(
        json.dumps(contrato(ruta_tflite, dataset, nombre_dataset, resumen), indent=2, ensure_ascii=False),
        encoding="utf-8")
    with (salida / "predicciones_validacion.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["recorte", "video", "tipo_origen", "clase_real", "prob_defectuoso"])
        for fila, prob in zip(validacion, prob_defecto):
            escritor.writerow([fila["recorte"], fila["video"], fila["tipo_origen"], fila["clase"], prob])
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--salida", type=Path, required=True, help="Carpeta nueva; no se sobrescribe.")
    parser.add_argument("--epocas", type=int, default=12)
    parser.add_argument("--tamano-lote", type=int, default=16)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    resultado = entrenar(args.dataset, args.salida, args.epocas, args.tamano_lote, args.semilla)
    print(json.dumps({k: resultado[k] for k in ("validacion_tflite", "por_origen",
                                                 "diferencia_max_keras_tflite")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
