import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from entrenamiento.dataset.originales_sam import EntradaImagen
from entrenamiento.dataset.preparar_dataset_mixto import preparar
from entrenamiento.dataset.preparar_dataset_sam import OrigenAutorizado


class PruebasDatasetMixto(unittest.TestCase):
    def test_solo_aceptados_trazabilidad_duplicados_y_originales_intactos(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            fotos, videos, frames = (base / nombre for nombre in ("fotos", "videos", "frames"))
            for carpeta in (fotos, videos, frames):
                carpeta.mkdir()
            entradas = []
            originales = {}
            for numero, carpeta in enumerate(("sesion_a", "sesion_b")):
                ruta = base / carpeta / "foto.jpg"
                ruta.parent.mkdir()
                cv2.imwrite(str(ruta), np.full((80, 80, 3), numero * 70, np.uint8))
                originales[ruta] = ruta.read_bytes()
                entrada = EntradaImagen(ruta, f"foto{numero}", f"{carpeta}/foto.jpg")
                entradas.append(entrada)
                objetos = [
                    dict(clase=clase, xmin=0, ymin=0, xmax=70, ymax=70,
                         revision="aceptada", poligono=[[0, 0], [70, 0], [70, 70]])
                    for clase in ("bueno", "defectuoso")
                ]
                datos = dict(estado="aceptada", imagen=ruta.name, origen=entrada.fuente,
                             alto=80, ancho=80, objetos=objetos)
                (fotos / f"foto{numero}.json").write_text(json.dumps(datos), encoding="utf-8")
            for numero, estado in enumerate(("aceptada", "pendiente", None)):
                ruta = frames / f"clip_t000{numero}.00s.jpg"
                ruta.write_bytes(originales[entradas[0].ruta])
                datos = dict(imagen=ruta.name, alto=80, ancho=80, objetos=objetos)
                if estado:
                    datos["estado"] = estado
                (videos / f"{ruta.stem}.json").write_text(json.dumps(datos), encoding="utf-8")
            salida = base / "dataset"
            with patch("entrenamiento.dataset.preparar_dataset_mixto.cargar_manifiesto", return_value=entradas), \
                    patch("entrenamiento.dataset.preparar_dataset_mixto.cargar_origenes",
                          return_value={"clip": OrigenAutorizado("clip.mp4", True)}):
                preparar(base / "manifest.json", fotos, videos, frames, base / "eventos.csv", salida)
                with self.assertRaises(FileExistsError):
                    preparar(base / "manifest.json", fotos, videos, frames, base / "eventos.csv", salida)
            with (salida / "manifiesto.csv").open(encoding="utf-8", newline="") as archivo:
                filas = list(csv.DictReader(archivo))
            self.assertEqual(len(filas), 6)
            self.assertEqual({fila["tipo_origen"] for fila in filas}, {"foto", "video"})
            self.assertEqual({fila["particion"] for fila in filas}, {"train", "validacion"})
            self.assertEqual(len({fila["particion"] for fila in filas
                                  if fila["origen"] in ("clip_t0000.00s.jpg", "sesion_a/foto.jpg")}), 1)
            for fila in filas:
                self.assertTrue((salida / fila["recorte"]).is_file())
                self.assertTrue((salida / "anotaciones" / Path(fila["imagen"]).with_suffix(".json")).is_file())
            for ruta, contenido in originales.items():
                self.assertEqual(ruta.read_bytes(), contenido)
            resumen = json.loads((salida / "resumen.json").read_text(encoding="utf-8"))
            self.assertEqual(resumen["duplicados_exactos_agrupados"], 1)
            with (salida / "excluidos.csv").open(encoding="utf-8", newline="") as archivo:
                self.assertEqual(len(list(csv.DictReader(archivo))), 2)


if __name__ == "__main__":
    unittest.main()
