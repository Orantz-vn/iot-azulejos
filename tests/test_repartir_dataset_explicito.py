import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from entrenamiento.dataset.repartir_dataset_explicito import VIDEOS_TRAIN, _ruta_relativa, repartir
from entrenamiento.dataset.rutas_seguras import ruta_contenida, salida_nueva_local

VIDEOS_VALIDACION = (
    "VID_20200604_020543.mp4",
    "VID_20200604_020657.mp4",
    "VID_20200604_020755.mp4",
    "video(6).avi",
    "video(7).avi",
)


class PruebasRepartoDatasetExplicito(unittest.TestCase):
    def test_rechaza_escapes_windows_y_traversal(self):
        for valor in (
            "", ".", "..", "../fuera.jpg", "crops/../../fuera.jpg",
            r"crops\..\fuera.jpg", r"\fuera.jpg", r"C:\fuera.jpg",
            "C:/fuera.jpg", "C:fuera.jpg", r"\\servidor\share\foto.jpg",
            "//servidor/share/foto.jpg", r"\\?\C:\foto.jpg",
            "crops/foto.jpg:stream", "/foto.jpg",
        ):
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                _ruta_relativa(valor, "recorte")
        self.assertEqual(_ruta_relativa("crops/train/foto.jpg", "recorte"),
                         Path("crops/train/foto.jpg"))

    def test_salida_unc_rechazada_sin_consultarla(self):
        for valor in (r"\\servidor\share\nueva", "//servidor/share/nueva"):
            with self.subTest(valor=valor), patch.object(Path, "resolve") as resolver:
                with self.assertRaisesRegex(ValueError, "UNC/red"):
                    salida_nueva_local(Path(valor))
                resolver.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "API de unidades Windows")
    def test_unidad_mapeada_rechazada_y_disco_local_permitido(self):
        with tempfile.TemporaryDirectory() as temporal:
            salida = Path(temporal) / "nueva"
            with patch("ctypes.windll.kernel32.GetDriveTypeW", return_value=4):
                with self.assertRaisesRegex(ValueError, "UNC/red"):
                    salida_nueva_local(salida)
            with patch("ctypes.windll.kernel32.GetDriveTypeW", return_value=3):
                self.assertEqual(salida_nueva_local(salida), salida.resolve())

    def crear_enlace_directorio(self, enlace: Path, destino: Path):
        if os.name == "nt":
            resultado = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(enlace), str(destino)],
                capture_output=True, check=False,
            )
            self.assertEqual(resultado.returncode, 0)
            self.addCleanup(lambda: enlace.rmdir() if enlace.is_junction() else None)
        else:
            enlace.symlink_to(destino, target_is_directory=True)

    def test_reparse_escape_de_origen_y_destino(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            interior = base / "interior"
            exterior = base / "exterior"
            interior.mkdir()
            exterior.mkdir()
            enlace = interior / "enlace"
            self.crear_enlace_directorio(enlace, exterior)
            for nombre in ("existente.jpg", "nuevo.jpg"):
                if nombre == "existente.jpg":
                    (exterior / nombre).touch()
                with self.subTest(nombre=nombre), self.assertRaisesRegex(ValueError, "fuera"):
                    ruta_contenida(interior, Path("enlace") / nombre)
            # Retirar la junction antes de que TemporaryDirectory limpie el árbol.
            if os.name == "nt":
                enlace.rmdir()

    def test_reparto_rechaza_carpeta_origen_junction_fuera_de_base(self):
        for carpeta in ("crops", "anotaciones"):
            with self.subTest(carpeta=carpeta), tempfile.TemporaryDirectory() as temporal:
                base = Path(temporal)
                origen = self.crear_dataset(base)
                exterior = base / "exterior"
                (origen / carpeta).rename(exterior)
                enlace = origen / carpeta
                self.crear_enlace_directorio(enlace, exterior)
                with self.assertRaisesRegex(ValueError, "fuera"):
                    repartir(origen, base / "salida", exigir_recuentos=False)
                self.assertFalse((base / "salida").exists())
                if os.name == "nt":
                    enlace.rmdir()

    def test_reparto_rechaza_recorte_windows_en_manifiesto(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            origen = self.crear_dataset(base)
            ruta = origen / "manifiesto.csv"
            with ruta.open(encoding="utf-8", newline="") as archivo:
                filas = list(csv.DictReader(archivo))
            filas[0]["recorte"] = r"crops\..\..\fuera.jpg"
            with ruta.open("w", encoding="utf-8", newline="") as archivo:
                escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
                escritor.writeheader()
                escritor.writerows(filas)
            with self.assertRaisesRegex(ValueError, "Ruta relativa inválida"):
                repartir(origen, base / "salida", exigir_recuentos=False)
            self.assertFalse((base / "salida").exists())

    def crear_dataset(self, base: Path, *, duplicado_cruzado: bool = False) -> Path:
        dataset = base / "entrada"
        anotaciones = dataset / "anotaciones"
        crops = dataset / "crops"
        anotaciones.mkdir(parents=True)
        filas = []
        grupos = [
            ("fotos:origen", "foto", "defectuoso"),
            *((video, "video", "bueno") for video in sorted(VIDEOS_TRAIN)),
            *((video, "video", "bueno") for video in VIDEOS_VALIDACION),
        ]
        for numero, (grupo, tipo, clase) in enumerate(grupos):
            imagen_nombre = f"origen_{numero}.jpg"
            anotacion_nombre = f"origen_{numero}.json"
            carpeta_origen = "train" if tipo == "foto" or grupo in VIDEOS_TRAIN else "validacion"
            recorte = Path("crops") / carpeta_origen / clase / f"recorte_{numero}.jpg"
            destino = dataset / recorte
            destino.parent.mkdir(parents=True, exist_ok=True)
            valor = 22 if duplicado_cruzado and grupo == "VID_20200604_045604.mp4" else numero * 20
            if duplicado_cruzado and grupo == VIDEOS_VALIDACION[0]:
                valor = 22
            self.assertTrue(cv2.imwrite(str(destino), np.full((224, 224, 3), valor, np.uint8)))
            datos = {
                "imagen": imagen_nombre,
                "estado": "aceptada",
                "objetos": [{"clase": clase}],
            }
            (anotaciones / anotacion_nombre).write_text(
                json.dumps(datos), encoding="utf-8"
            )
            filas.append({
                "recorte": recorte.as_posix(),
                "clase": clase,
                "video": grupo,
                "imagen": imagen_nombre,
                "objeto": "0",
                "particion": carpeta_origen,
                "tipo_origen": tipo,
                "origen": imagen_nombre,
                "etiqueta_original": f"ruta/ajena/{anotacion_nombre}",
            })

        with (dataset / "manifiesto.csv").open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(filas)
        return dataset

    def test_copia_reparte_grupos_y_rechaza_sobrescritura(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            origen = self.crear_dataset(base)
            salida = base / "salida"

            resumen = repartir(origen, salida, exigir_recuentos=False)

            with (salida / "manifiesto.csv").open(encoding="utf-8", newline="") as archivo:
                filas = list(csv.DictReader(archivo))
            with (origen / "manifiesto.csv").open(
                encoding="utf-8", newline=""
            ) as archivo:
                filas_origen = {
                    (fila["imagen"], fila["objeto"], fila["clase"], fila["video"]): fila
                    for fila in csv.DictReader(archivo)
                }
            particiones = {}
            for fila in filas:
                particiones.setdefault(fila["video"], set()).add(fila["particion"])
                recorte_salida = salida / fila["recorte"]
                self.assertTrue(recorte_salida.is_file())
                fila_origen = filas_origen[
                    (fila["imagen"], fila["objeto"], fila["clase"], fila["video"])
                ]
                self.assertEqual(
                    (origen / fila_origen["recorte"]).read_bytes(),
                    recorte_salida.read_bytes(),
                )
                imagen = cv2.imread(str(recorte_salida), cv2.IMREAD_COLOR)
                self.assertEqual(imagen.shape[:2], (224, 224))
                anotacion = salida / "anotaciones" / Path(fila["imagen"]).with_suffix(".json")
                self.assertTrue(anotacion.is_file())
                self.assertEqual(
                    (origen / "anotaciones" / anotacion.name).read_bytes(),
                    anotacion.read_bytes(),
                )
                self.assertEqual(fila["etiqueta_original"], f"anotaciones/{anotacion.name}")
            self.assertEqual(particiones["fotos:origen"], {"train"})
            self.assertEqual(
                {video for video, partes in particiones.items() if partes == {"train"}}
                - {"fotos:origen"},
                VIDEOS_TRAIN,
            )
            self.assertEqual(
                {video for video, partes in particiones.items() if partes == {"validacion"}},
                set(VIDEOS_VALIDACION),
            )
            self.assertTrue(all(len(partes) == 1 for partes in particiones.values()))
            self.assertEqual(resumen["recortes"], len(filas))
            with self.assertRaises(FileExistsError):
                repartir(origen, salida, exigir_recuentos=False)

    def test_falla_si_un_duplicado_exacto_cruza_particiones(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            origen = self.crear_dataset(base, duplicado_cruzado=True)
            with self.assertRaisesRegex(ValueError, "Duplicados exactos"):
                repartir(origen, base / "salida", exigir_recuentos=False)
            self.assertFalse((base / "salida").exists())

    def test_falla_si_anotacion_esta_pendiente(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            origen = self.crear_dataset(base)
            ruta = origen / "anotaciones" / "origen_0.json"
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            datos["estado"] = "pendiente"
            ruta.write_text(json.dumps(datos), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no aceptada o pendiente"):
                repartir(origen, base / "salida", exigir_recuentos=False)

    def test_falla_si_el_recorte_no_es_224x224(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            origen = self.crear_dataset(base)
            with (origen / "manifiesto.csv").open(
                encoding="utf-8", newline=""
            ) as archivo:
                filas = list(csv.DictReader(archivo))
            recorte = origen / filas[0]["recorte"]
            self.assertTrue(cv2.imwrite(str(recorte), np.zeros((32, 32, 3), np.uint8)))
            with self.assertRaisesRegex(ValueError, "no es 224x224"):
                repartir(origen, base / "salida", exigir_recuentos=False)


if __name__ == "__main__":
    unittest.main()
