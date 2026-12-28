"""Regresión local con fotos, XML y predicciones exclusivamente sintéticos."""

import csv
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from entrenamiento.dataset.etiquetar_sam import Etiquetador
from entrenamiento.dataset.mascaras_sam import crear_objeto, decodificar, mascara_objeto
from entrenamiento.dataset.originales_sam import EntradaImagen, cargar_manifiesto, preparar
from entrenamiento.dataset.preparar_dataset_sam import OrigenAutorizado, leer_objetos


class PruebasSAM(unittest.TestCase):
    def setUp(self):
        self.temporal = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporal.cleanup)
        self.base = Path(self.temporal.name)
        self.salida = self.base / "etiquetas"
        self.foto = self.base / "video_t0001.00s.jpg"
        cv2.imwrite(str(self.foto), np.zeros((20, 30, 3), np.uint8))
        self.dibujo = patch.object(Etiquetador, "dibujar")
        self.dibujo.start()
        self.addCleanup(self.dibujo.stop)

    def editor(self, entradas=None):
        # Ninguna prueba carga pesos, usa SAM real ni abre ventanas.
        return Etiquetador(None, entradas or [self.foto], self.salida)

    def confirmar(self, editor):
        mascara = np.zeros((20, 30), bool)
        mascara[2:15, 3:6] = True
        mascara[12:15, 3:18] = True
        editor.mascaras = mascara[None]
        editor.confirmar("defectuoso")
        return mascara

    def test_repaso_antiguo_no_acepta_al_navegar_ni_salir(self):
        editor = self.editor()
        editor.cargar()
        self.confirmar(editor)
        datos = json.loads(editor.ruta_json().read_text())
        datos.pop("estado")
        editor.ruta_json().write_text(json.dumps(datos), encoding="utf-8")
        editor = Etiquetador(None, [self.foto], self.salida, repasar=True)
        editor.cargar()
        self.assertEqual(editor.estado, "pendiente")
        editor.guardar(forzar=True)
        editor.guardar()
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "pendiente")
        editor.aceptar()
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "aceptada")
        self.assertEqual(json.loads(editor.ruta_json().read_text())["objetos"], datos["objetos"])

    def test_repaso_corregir_requiere_aceptacion_final(self):
        editor = Etiquetador(None, [self.foto], self.salida, repasar=True)
        editor.cargar()
        self.confirmar(editor)
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "pendiente")
        editor.aceptar()
        nuevo = Etiquetador(None, [self.foto], self.salida, repasar=True)
        nuevo.cargar()
        self.assertEqual(nuevo.estado, "aceptada")

    def test_repaso_vacio_y_descarte_explicitos(self):
        editor = Etiquetador(None, [self.foto], self.salida, repasar=True)
        editor.cargar()
        editor.guardar(forzar=True)
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "pendiente")
        editor.aceptar()
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "revisada")
        editor.descartar()
        editor.guardar(forzar=True)
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "descartada")

    def test_teclas_repaso_n_p_q_no_aceptan(self):
        editor = self.editor()
        editor.cargar()
        self.confirmar(editor)
        datos = json.loads(editor.ruta_json().read_text())
        datos.pop("estado")
        editor.ruta_json().write_text(json.dumps(datos), encoding="utf-8")
        otra = self.base / "otra.jpg"
        cv2.imwrite(str(otra), np.zeros((20, 30, 3), np.uint8))
        editor = Etiquetador(None, [self.foto, otra], self.salida, repasar=True)
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=[ord("n"), ord("p"), ord("q")]):
            editor.ejecutar()
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "pendiente")
        self.assertEqual(json.loads(editor.ruta_json().read_text())["objetos"], datos["objetos"])

    def test_repaso_reanuda_primera_sin_estado(self):
        otra = self.base / "otra.jpg"
        cv2.imwrite(str(otra), np.zeros((20, 30, 3), np.uint8))
        self.salida.mkdir()
        (self.salida / f"{self.foto.stem}.json").write_text(
            json.dumps({"estado": "aceptada"}), encoding="utf-8"
        )
        (self.salida / f"{otra.stem}.json").write_text(
            json.dumps({"objetos": []}), encoding="utf-8"
        )
        editor = Etiquetador(None, [self.foto, otra], self.salida, repasar=True)
        editor.reanudar()
        self.assertEqual(editor.indice, 1)

    def test_mascara_exacta_concavidad_hueco_e_isla(self):
        mascara = np.zeros((20, 30), bool)
        mascara[1:12, 1:12] = True
        mascara[3:7, 3:7] = False  # hueco
        mascara[8:12, 8:12] = False  # concavidad
        mascara[16:19, 25:29] = True  # isla
        objeto = crear_objeto(mascara, "defectuoso")
        restaurado = json.loads(json.dumps(objeto))
        np.testing.assert_array_equal(mascara_objeto(restaurado, mascara.shape), mascara)
        self.assertEqual([objeto[k] for k in ("xmin", "ymin", "xmax", "ymax")], [1, 1, 29, 19])
        self.assertIn([8, 7], objeto["poligono"])  # no es una envolvente convexa

    def test_rle_bordes_y_rechazo_invalido(self):
        for mascara in (np.ones((2, 3), bool), np.zeros((2, 3), bool),
                        np.eye(4, dtype=bool)):
            from entrenamiento.dataset.mascaras_sam import codificar
            np.testing.assert_array_equal(decodificar(codificar(mascara), mascara.shape), mascara)
        with self.assertRaises(ValueError):
            decodificar({"formato": "rle_c", "tamano": [2, 3], "cuentas": [7]}, (2, 3))
        with self.assertRaises(ValueError):
            crear_objeto(np.zeros((3, 3), bool), "bueno")

    def test_confirmar_persiste_mascara_y_aceptacion(self):
        editor = self.editor()
        editor.cargar()
        mascara = self.confirmar(editor)
        editor.guardar(forzar=True)
        nuevo = self.editor()
        nuevo.cargar()
        self.assertEqual(nuevo.estado, "aceptada")
        np.testing.assert_array_equal(mascara_objeto(nuevo.objetos[0], (20, 30)), mascara)

    def test_descartar_persistir_y_recuperar_sin_borrar(self):
        original = self.foto.read_bytes()
        editor = self.editor()
        editor.cargar()
        self.confirmar(editor)
        editor.descartar()
        editor.guardar(forzar=True)  # N no anula el descarte
        nuevo = self.editor()
        nuevo.cargar()
        self.assertEqual(nuevo.estado, "descartada")
        self.assertEqual(len(nuevo.objetos), 1)
        nuevo.aceptar()
        self.assertEqual(json.loads(nuevo.ruta_json().read_text())["estado"], "aceptada")
        self.assertEqual(self.foto.read_bytes(), original)

    def test_descartar_vacia_es_explicito(self):
        editor = self.editor()
        editor.cargar()
        editor.descartar()
        datos = json.loads(editor.ruta_json().read_text())
        self.assertEqual(datos["estado"], "descartada")
        self.assertEqual(datos["objetos"], [])
        editor.aceptar()
        self.assertEqual(editor.estado, "descartada")

    def test_descarte_visible_sin_aviso_y_al_recargar(self):
        editor = self.editor()
        editor.cargar()
        editor.descartar()
        nuevo = self.editor()
        nuevo.cargar()
        nuevo.aviso = ""
        self.dibujo.stop()
        with patch.object(cv2, "imshow"), \
                patch.object(cv2, "putText", wraps=cv2.putText) as texto:
            nuevo.dibujar()
        mensajes = [llamada.args[1] for llamada in texto.call_args_list]
        self.assertIn("DESCARTADA - excluida del dataset | N: siguiente", mensajes)
        self.assertEqual(nuevo.estado, "descartada")

    def test_navegar_no_marca_pendiente_y_reanuda_posicion(self):
        otra = self.base / "otra.jpg"
        cv2.imwrite(str(otra), np.zeros((20, 30, 3), np.uint8))
        editor = self.editor([self.foto, otra])
        editor.cargar()
        editor.ir_a(1)
        editor.guardar()
        self.assertFalse((self.salida / f"{self.foto.stem}.json").exists())
        nuevo = self.editor([self.foto, otra])
        nuevo.reanudar()
        self.assertEqual(nuevo.indice, 1)
        nuevo.cargar()
        nuevo.guardar(forzar=True)
        self.assertEqual(nuevo.estado, "revisada")

    def test_anotacion_antigua_y_consumidor_video(self):
        editor = self.editor()
        editor.cargar()
        self.confirmar(editor)
        datos = json.loads(editor.ruta_json().read_text())
        datos.pop("estado")
        datos.pop("version")
        datos["objetos"][0].pop("mascara")
        editor.ruta_json().write_text(json.dumps(datos), encoding="utf-8")
        nuevo = self.editor()
        nuevo.cargar()
        self.assertEqual(nuevo.estado, "aceptada")
        self.assertTrue(mascara_objeto(nuevo.objetos[0], (20, 30)).any())
        origenes = {"video": OrigenAutorizado("video.mp4", True)}
        objetos, excluidos = leer_objetos(self.salida, self.base, origenes)
        self.assertEqual(len(objetos), 1)
        self.assertEqual(excluidos, [])
        nuevo.descartar()
        objetos, excluidos = leer_objetos(self.salida, self.base, origenes)
        self.assertEqual(objetos, [])
        self.assertEqual(excluidos[0]["motivo"], "descartada")

    def test_colisiones_video_rechazadas(self):
        with self.assertRaises(ValueError):
            self.editor([self.base / "x.jpg", self.base / "X.JPG"])

    def test_salida_no_mezcla_originales_y_video(self):
        editor = self.editor()
        editor.cargar()
        original = EntradaImagen(self.foto, "foto_sintetica", "AZULEJOS 1/foto.jpg")
        with self.assertRaises(ValueError):
            self.editor([self.foto, original])
        with self.assertRaises(ValueError):
            self.editor([original]).cargar()

    def test_reanuda_primera_pendiente_sin_progreso(self):
        otra = self.base / "otra.jpg"
        cv2.imwrite(str(otra), np.zeros((20, 30, 3), np.uint8))
        editor = self.editor([self.foto, otra])
        editor.cargar()
        self.confirmar(editor)
        (self.salida / "sesion/progreso.json").unlink()
        nuevo = self.editor([self.foto, otra])
        nuevo.reanudar()
        self.assertEqual(nuevo.indice, 1)

    def test_error_reemplazo_conserva_json_anterior(self):
        editor = self.editor()
        editor.cargar()
        self.confirmar(editor)
        antes = editor.ruta_json().read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("disco simulado")):
            with self.assertRaises(OSError):
                editor.escribir_json(editor.ruta_json(), {"incompleto": True})
        self.assertEqual(editor.ruta_json().read_bytes(), antes)

    def test_teclas_ultima_imagen_y_deshacer_persisten(self):
        editor = self.editor()
        editor.cargar()
        self.confirmar(editor)
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=[ord("u"), ord("q")]), \
                patch.object(cv2, "destroyAllWindows") as cerrar:
            editor.ejecutar()
            cerrar.assert_called_once()
        datos = json.loads(editor.ruta_json().read_text())
        self.assertEqual(datos["estado"], "pendiente")
        self.assertEqual(datos["objetos"], [])
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=[ord("n"), ord("q")]), \
                patch.object(cv2, "destroyAllWindows"):
            editor.ejecutar()
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "revisada")

    def test_cierre_ventana_y_error_liberan_recursos(self):
        editor = self.editor()
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=0), \
                patch.object(cv2, "waitKey", return_value=255), \
                patch.object(cv2, "destroyAllWindows") as cerrar:
            editor.ejecutar()
            cerrar.assert_called_once()
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(editor, "cargar", side_effect=OSError("lectura simulada")), \
                patch.object(cv2, "destroyAllWindows") as cerrar:
            with self.assertRaises(OSError):
                editor.ejecutar()
            cerrar.assert_called_once()

    def crear_inventario(self):
        raiz = self.base / "originales"
        fotos = ["AZULEJOS 1/a/igual.jpg", "fotos prueba ORGANIZADAS/b/igual.jpg"]
        filas = []
        for foto in fotos:
            ruta = raiz / foto
            ruta.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ruta), np.zeros((20, 30, 3), np.uint8))
            ruta.with_suffix(".xml").write_text("<annotation/>", encoding="utf-8")
            filas.append({"carpeta": Path(foto).parts[0], "foto": foto})
        filas.append(filas[0].copy())  # un inventario tiene una fila por objeto
        filas.append({"carpeta": "AZULEJOS 2", "foto": "AZULEJOS 2/no.jpg"})
        inventario = self.base / "inventario.csv"
        with inventario.open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=["carpeta", "foto"])
            escritor.writeheader()
            escritor.writerows(filas)
        return raiz, inventario

    def test_manifiesto_unicos_deduplicacion_y_originales_intactos(self):
        raiz, inventario = self.crear_inventario()
        antes = {p: p.read_bytes() for p in raiz.rglob("*") if p.is_file()}
        salida = self.base / "manifest/manifiesto.json"
        self.assertEqual(preparar(inventario, raiz, salida), 2)
        entradas = cargar_manifiesto(salida)
        self.assertEqual(len({e.identificador for e in entradas}), 2)
        editor = self.editor(entradas)
        editor.cargar()
        self.confirmar(editor)
        primera = editor.ruta_json()
        editor.ir_a(1)
        self.confirmar(editor)
        self.assertNotEqual(editor.ruta_json(), primera)
        previo = salida.read_bytes()
        preparar(inventario, raiz, salida)
        self.assertEqual(salida.read_bytes(), previo)
        self.assertEqual(antes, {p: p.read_bytes() for p in raiz.rglob("*") if p.is_file()})
        self.assertEqual(list(salida.parent.glob("*.jpg")), [])

    def test_manifiesto_rechaza_fuentes_no_xml_traversal_y_duplicados(self):
        raiz, inventario = self.crear_inventario()
        salida = self.base / "manifiesto.json"
        preparar(inventario, raiz, salida)
        original = json.loads(salida.read_text())
        for foto in ("AZULEJOS 2/x.jpg", "../fuera.jpg", "AZULEJOS 1/no.jpg"):
            from entrenamiento.dataset.originales_sam import validar_original
            with self.assertRaises(ValueError):
                validar_original(raiz, foto)
        original["imagenes"].append(original["imagenes"][0])
        salida.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            cargar_manifiesto(salida)

    def test_original_exif_no_rota_coordenadas_xml(self):
        # JPEG sintético con etiqueta EXIF orientación 6 (rotación de 90 grados).
        exif = b"Exif\0\0II" + struct.pack("<HIH", 42, 8, 1)
        exif += struct.pack("<HHII", 274, 3, 1, 6) + struct.pack("<I", 0)
        jpg = self.foto.read_bytes()
        self.foto.write_bytes(jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpg[2:])
        self.assertEqual(cv2.imread(str(self.foto)).shape[:2], (30, 20))
        editor = self.editor([EntradaImagen(self.foto, "foto_sintetica", "AZULEJOS 1/sintetica.jpg")])
        editor.cargar()
        self.assertEqual(editor.img.shape[:2], (20, 30))
        self.confirmar(editor)
        datos = json.loads(editor.ruta_json().read_text())
        self.assertEqual((datos["alto"], datos["ancho"]), (20, 30))
        self.assertEqual(datos["orientacion"], "sin_exif")

    def test_cierre_manual_conserva_mascara_rasterizada(self):
        editor = self.editor()
        editor.cargar()
        editor.vertices = [(1, 1), (12, 1), (12, 4), (4, 4), (4, 12), (1, 12)]
        editor.cerrar_contorno()
        esperada = editor.mascaras[0].copy()
        editor.confirmar("bueno")
        np.testing.assert_array_equal(mascara_objeto(editor.objetos[0], (20, 30)), esperada)


if __name__ == "__main__":
    unittest.main()
