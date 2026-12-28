"""Solo fixtures sintéticos: no se abren fotos ni se carga ningún modelo."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from entrenamiento.deteccion.auditar_dataset import auditar


class AuditoriaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "anotaciones").mkdir(parents=True)
        self.annotation = {
            "estado": "aceptada", "imagen": "foto.jpg",
            "origen": "AZULEJOS 1/foto.jpg", "orientacion": "sin_exif",
            "ancho": 100, "alto": 80,
            "objetos": [{"clase": "bueno", "xmin": 0, "ymin": 1,
                         "xmax": 80, "ymax": 70}],
        }
        self.rows = [{
            "recorte": "crops/a.jpg", "clase": "bueno", "video": "sesion1",
            "imagen": "foto_foto.jpg", "objeto": "0", "particion": "train",
            "tipo_origen": "foto", "origen": "AZULEJOS 1/foto.jpg",
            "etiqueta_original": "anotaciones/foto.json",
        }]
        (self.dataset / "crops").mkdir()
        (self.dataset / "crops/a.jpg").write_bytes(b"synthetic-not-an-image")
        self.save()

    def save(self):
        (self.dataset / "anotaciones/foto.json").write_text(
            json.dumps(self.annotation), encoding="utf-8")
        with (self.dataset / "manifiesto.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)

    def run_audit(self):
        return auditar(self.root, self.dataset)

    def test_aceptacion_no_es_exhaustividad(self):
        report = self.run_audit()
        self.assertEqual(report["estado"], "BLOQUEADO")
        self.assertEqual(report["imagenes"], 1)
        self.assertEqual(report["imagenes_exhaustividad_acreditada"], 0)
        self.assertEqual(report["cajas_en_borde"], {"foto": 1})
        self.assertEqual(report["fuentes_ausentes"], {"foto": 1})

    def test_descartada_no_se_reutiliza(self):
        self.annotation["estado"] = "descartada"
        self.save()
        with self.assertRaisesRegex(ValueError, "aceptada"):
            self.run_audit()

    def test_objeto_eliminado_o_pendiente_falla(self):
        self.annotation["objetos"][0]["revision"] = "pendiente"
        self.save()
        with self.assertRaisesRegex(ValueError, "pendiente"):
            self.run_audit()
        self.annotation["objetos"] = []
        self.save()
        with self.assertRaisesRegex(ValueError, "objeto"):
            self.run_audit()

    def test_caja_fuera_y_fraccionaria_fallan(self):
        for value in (101, 80.5):
            self.annotation["objetos"][0]["xmax"] = value
            self.save()
            with self.assertRaisesRegex(ValueError, "caja"):
                self.run_audit()

    def test_grupo_no_cruza_particiones(self):
        self.rows.append(dict(self.rows[0], recorte="crops/b.jpg", particion="validacion"))
        self.save()
        with self.assertRaisesRegex(ValueError, "grupo"):
            self.run_audit()

    def test_ruta_escape_rechazada(self):
        self.rows[0]["etiqueta_original"] = "../fuera.json"
        self.save()
        with self.assertRaisesRegex(ValueError, "ruta"):
            self.run_audit()

    def test_exclusion_de_frame_completo(self):
        self.rows[0].update(tipo_origen="video", video="video(7).avi")
        self.save()
        exclusion = self.root / "exclusiones.csv"
        with exclusion.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["video", "imagen"])
            w.writeheader()
            w.writerow({"video": "video(7).avi", "imagen": "foto_foto.jpg"})
        with self.assertRaisesRegex(ValueError, "excluido"):
            auditar(self.root, self.dataset, exclusion)

    def test_no_inventar_negativos_ni_objetos_omitidos(self):
        self.annotation["objetos"].append(dict(self.annotation["objetos"][0]))
        self.save()
        with self.assertRaisesRegex(ValueError, "objetos"):
            self.run_audit()

    def test_orientacion_foto_explicita(self):
        self.annotation["orientacion"] = "exif_aplicado"
        self.save()
        with self.assertRaisesRegex(ValueError, "orientación"):
            self.run_audit()

    def test_revision_video_vigente_no_resucita_objeto(self):
        self.rows[0].update(tipo_origen="video", origen="foto.jpg")
        self.save()
        latest = self.root / "data/etiquetas_sam"
        latest.mkdir(parents=True)
        live = dict(self.annotation, objetos=[])
        (latest / "foto.json").write_text(json.dumps(live), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "vigente"):
            self.run_audit()

    def test_evento_no_limpio_prevalece(self):
        self.rows[0].update(tipo_origen="video", video="video(1).avi",
                            origen="video_1_t0001.00s.jpg")
        self.annotation["imagen"] = "video_1_t0001.00s.jpg"
        self.save()
        (self.root / "data").mkdir()
        (self.root / "data/eventos_video.csv").write_text(
            "video,tiempo,limpio\nvideo(1).avi,0:01,no\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no limpio"):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
