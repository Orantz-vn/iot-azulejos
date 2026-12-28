import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from entrenamiento.dataset.entrenar_clasificador_tflite import (
    NOMBRE_TFLITE, TAMANO, cargar_manifiesto, entrenar, metricas, pesos_clase, sha256,
)


def crear_dataset(base: Path, filas: list[dict[str, str]], escribir: bool = True) -> Path:
    dataset = base / "dataset"
    (dataset / "crops").mkdir(parents=True)
    generador = np.random.default_rng(0)
    for fila in filas:
        if escribir:
            imagen = generador.integers(0, 256, (TAMANO, TAMANO, 3), dtype=np.uint8)
            cv2.imwrite(str(dataset / fila["recorte"]), imagen)
    with (dataset / "manifiesto.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    return dataset


def filas_validas(por_clase: int = 2) -> list[dict[str, str]]:
    return [
        dict(recorte=f"crops/{particion}_{clase}_{i}.png", clase=clase, video=f"v_{particion}",
             particion=particion, tipo_origen="video" if particion == "validacion" else "foto")
        for particion in ("train", "validacion")
        for clase in ("bueno", "defectuoso")
        for i in range(por_clase)
    ]


class PruebasManifiesto(unittest.TestCase):
    def test_carga_particiones(self):
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas_validas())
            particiones = cargar_manifiesto(dataset)
            self.assertEqual(len(particiones["train"]), 4)
            self.assertEqual(len(particiones["validacion"]), 4)
            self.assertEqual(particiones["prueba"], [])

    def test_rechaza_video_compartido(self):
        filas = filas_validas()
        filas[0]["video"] = "v_validacion"
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas)
            with self.assertRaisesRegex(ValueError, "compartidos"):
                cargar_manifiesto(dataset)

    def test_rechaza_validacion_sin_defectuosos(self):
        filas = [f for f in filas_validas()
                 if not (f["particion"] == "validacion" and f["clase"] == "defectuoso")]
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas)
            with self.assertRaisesRegex(ValueError, "ambas clases"):
                cargar_manifiesto(dataset)

    def test_rechaza_recorte_ausente(self):
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas_validas(), escribir=False)
            with self.assertRaises(FileNotFoundError):
                cargar_manifiesto(dataset)

    def test_rechaza_ruta_que_escapa(self):
        filas = filas_validas()
        filas[0]["recorte"] = "../fuera.png"
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas[1:])
            with (dataset / "manifiesto.csv").open("a", newline="", encoding="utf-8") as archivo:
                csv.DictWriter(archivo, fieldnames=list(filas[0])).writerow(filas[0])
            with self.assertRaisesRegex(ValueError, "inválida"):
                cargar_manifiesto(dataset)


class PruebasMetricas(unittest.TestCase):
    def test_cuenta_falsas_alarmas_y_falsos_negativos(self):
        resultado = metricas([0, 0, 1, 1], [0.9, 0.1, 0.2, 0.8])
        self.assertEqual(resultado["matriz_confusion_filas_real_columnas_predicho"], [[1, 1], [1, 1]])
        self.assertEqual(resultado["falsas_alarmas_bueno_predicho_defectuoso"], 1)
        self.assertEqual(resultado["falsos_negativos_defectuoso_predicho_bueno"], 1)
        self.assertEqual(resultado["recall_defectuoso"], 0.5)

    def test_sin_defectuosos_no_inventa_recall(self):
        self.assertIsNone(metricas([0, 0], [0.1, 0.2])["recall_defectuoso"])

    def test_pesos_clase_equilibran(self):
        pesos = pesos_clase([{"clase": "bueno"}] * 3 + [{"clase": "defectuoso"}])
        self.assertAlmostEqual(pesos[0] * 3, pesos[1] * 1)


class PruebasEntrenamiento(unittest.TestCase):
    def test_salida_existente_se_rechaza_sin_entrenar(self):
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas_validas())
            salida = Path(temporal) / "salida"
            salida.mkdir()
            with self.assertRaises(FileExistsError):
                entrenar(dataset, salida, epocas=1, tamano_lote=2, semilla=0, pesos=None)
            self.assertEqual(list(salida.iterdir()), [])

    def test_entrena_exporta_y_verifica_tflite_sin_red(self):
        with tempfile.TemporaryDirectory() as temporal:
            dataset = crear_dataset(Path(temporal), filas_validas())
            salida = Path(temporal) / "salida"
            resultado = entrenar(dataset, salida, epocas=1, tamano_lote=2, semilla=0, pesos=None)
            self.assertLessEqual(resultado["diferencia_max_keras_tflite"], 1e-3)
            self.assertIsNone(resultado["prueba_independiente"])
            contrato = json.loads((salida / "contrato.json").read_text(encoding="utf-8"))
            self.assertEqual(contrato["estado"], "DEMO_NO_VALIDADO")
            self.assertEqual(contrato["sha256"], sha256(salida / NOMBRE_TFLITE))
            self.assertEqual(contrato["entrada"]["forma"], [1, TAMANO, TAMANO, 3])
            self.assertEqual(contrato["salida"]["clases"], ["bueno", "defectuoso"])
            with (salida / "predicciones_validacion.csv").open(encoding="utf-8") as archivo:
                self.assertEqual(len(list(csv.DictReader(archivo))), 4)


if __name__ == "__main__":
    unittest.main()
