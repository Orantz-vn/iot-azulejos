import ast
import csv
import hashlib
import inspect
import tempfile
import unittest
from pathlib import Path

from entrenamiento.dataset.aplicar_revision_humana import (
    _revisiones_humanas,
    aplicar_revision,
    copiar_dataset_filtrado,
)


COLUMNAS = [
    "recorte", "clase", "video", "imagen", "objeto", "particion",
    "tipo_origen", "origen", "etiqueta_original",
]


def escribir_csv(ruta, columnas, filas):
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def sha256(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


class PruebasCopiaRevisionHumana(unittest.TestCase):
    def setUp(self):
        self.temporal = tempfile.TemporaryDirectory()
        self.raiz = Path(self.temporal.name)
        self.origen = self.raiz / "origen"
        self.origen.mkdir()
        self.filas = []
        muestras = [
            ("video(7).avi", "video_video_7_t0100.00s.jpg", "validacion", "defectuoso", 0),
            ("video(7).avi", "video_video_7_t0100.00s.jpg", "validacion", "bueno", 1),
            ("video(7).avi", "video_video_7_t0100.00s.jpg", "validacion", "defectuoso", 2),
            ("video(7).avi", "video_video_7_t0100.00s.jpg", "validacion", "bueno", 3),
            ("foto:F", "foto_a.jpg", "train", "bueno", 0),
            ("video(6).avi", "video_video_6_t0028.00s.jpg", "validacion", "defectuoso", 0),
        ]
        for video, imagen, particion, clase, objeto in muestras:
            anotacion = f"anotaciones/{Path(imagen).stem}.json"
            nombre = f"crops/{particion}/{clase}/{Path(imagen).stem}_{objeto:03d}.jpg"
            fila = {
                "recorte": nombre, "clase": clase, "video": video, "imagen": imagen,
                "objeto": str(objeto), "particion": particion,
                "tipo_origen": "foto" if video.startswith("foto:") else "video",
                "origen": imagen, "etiqueta_original": anotacion,
            }
            self.filas.append(fila)
            crop = self.origen / nombre
            crop.parent.mkdir(parents=True, exist_ok=True)
            crop.write_bytes(f"crop:{imagen}:{objeto}".encode())
            annotation = self.origen / anotacion
            annotation.parent.mkdir(parents=True, exist_ok=True)
            annotation.write_bytes(f"annotation:{imagen}".encode())
        escribir_csv(self.origen / "manifiesto.csv", COLUMNAS, self.filas)
        escribir_csv(
            self.origen / "excluidos.csv", ["anotacion", "motivo"],
            [{"anotacion": "anotaciones/previa.json", "motivo": "histórica"}],
        )
        self.excluir = [fila for fila in self.filas if fila["video"] == "video(7).avi"]
        self.destino = self.raiz / "nuevo"

    def tearDown(self):
        self.temporal.cleanup()

    def test_excluye_todas_las_clases_del_fotograma_y_preserva_otros_bytes_y_particiones(self):
        hashes_origen = {
            fila["recorte"]: sha256(self.origen / fila["recorte"])
            for fila in self.filas
        }
        hash_manifiesto = sha256(self.origen / "manifiesto.csv")

        resultado = copiar_dataset_filtrado(self.origen, self.destino, self.excluir)

        with (self.destino / "manifiesto.csv").open(encoding="utf-8", newline="") as archivo:
            retenidas = list(csv.DictReader(archivo))
        self.assertEqual(len(retenidas), 2)
        self.assertEqual(
            {(fila["imagen"], fila["particion"]) for fila in retenidas},
            {("foto_a.jpg", "train"), ("video_video_6_t0028.00s.jpg", "validacion")},
        )
        self.assertEqual({fila["particion"] for fila in retenidas}, {"train", "validacion"})
        self.assertEqual(
            resultado["resumen"]["recortes_excluidos"], 4,
        )
        self.assertEqual(
            {fila["clase"] for fila in resultado["exclusiones"]},
            {"bueno", "defectuoso"},
        )
        self.assertEqual(hash_manifiesto, sha256(self.origen / "manifiesto.csv"))
        for fila in retenidas:
            self.assertEqual(
                hashes_origen[fila["recorte"]],
                sha256(self.destino / fila["recorte"]),
            )
        self.assertFalse((self.destino / "anotaciones/video_video_7_t0100.00s.json").exists())
        self.assertTrue((self.destino / "anotaciones/foto_a.json").is_file())
        self.assertTrue((self.destino / "anotaciones/video_video_6_t0028.00s.json").is_file())
        self.assertTrue((self.destino / "exclusiones.csv").is_file())
        self.assertTrue((self.destino / "resumen.json").is_file())
        self.assertEqual(
            (self.destino / "excluidos.csv").read_text(encoding="utf-8").count("histórica"),
            1,
        )

    def test_salida_existente_es_rechazada_sin_alterarla(self):
        self.destino.mkdir()
        sentinel = self.destino / "preservar.txt"
        sentinel.write_text("intacto", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            copiar_dataset_filtrado(self.origen, self.destino, self.excluir)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "intacto")

    def test_fotograma_no_presente_falla_sin_crear_salida(self):
        with self.assertRaisesRegex(ValueError, "no coinciden exactamente"):
            copiar_dataset_filtrado(
                self.origen,
                self.destino,
                [{"video": "ausente.avi", "imagen": "no_existe.jpg"}],
            )
        self.assertFalse(self.destino.exists())

    def test_destino_dentro_del_origen_es_rechazado(self):
        with self.assertRaises(ValueError):
            copiar_dataset_filtrado(
                self.origen, self.origen / "salida", self.excluir,
            )
        self.assertFalse((self.origen / "salida").exists())

    def test_revision_persistida_no_cambia_clases_y_marca_solo_e052(self):
        errores = [
            {
                "id_error": f"E{indice:03d}",
                "video": "video(7).avi",
                "segundo_video": f"{indice:.2f}",
                "imagen": f"video_video_7_t{indice:04d}.00s.jpg",
                "objeto": str(indice),
                "clase_real": "defectuoso" if indice == 49 else "bueno",
            }
            for indice in range(1, 53)
        ]
        revisados = _revisiones_humanas(errores)
        self.assertEqual(len(revisados), 52)
        self.assertEqual(revisados[48]["evaluacion_humana"], "defectuoso")
        self.assertEqual(revisados[48]["clase_registrada"], "defectuoso")
        self.assertEqual(revisados[51]["evaluacion_humana"], "bueno")
        self.assertEqual(revisados[51]["disposicion"], "excluir_fotograma_completo")
        self.assertIn("sombras", revisados[0]["nota_revision"])
        self.assertIn("No se atribuye causalidad", revisados[0]["nota_revision"])

        # Inspección del metadato emitido sin ejecutar ni regenerar el dataset.
        arbol = ast.parse(inspect.getsource(aplicar_revision))
        metadatos = {
            clave.value: valor
            for nodo in ast.walk(arbol) if isinstance(nodo, ast.Dict)
            for clave, valor in zip(nodo.keys, nodo.values)
            if isinstance(clave, ast.Constant) and isinstance(clave.value, str)
        }
        self.assertNotIn("sha256_anotaciones_y_recortes", metadatos)
        self.assertIn("estado_verificacion_anotaciones_y_recortes", metadatos)
        self.assertEqual(
            ast.literal_eval(metadatos["estado_verificacion_anotaciones_y_recortes"]),
            "verificados durante copia; originales intactos",
        )


if __name__ == "__main__":
    unittest.main()
