"""Lote y revisión con originales sintéticos y predictor SAM simulado."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from entrenamiento.dataset.etiquetar_sam import Etiquetador
from entrenamiento.dataset.mascaras_sam import mascara_objeto
from entrenamiento.dataset.originales_sam import cargar_manifiesto, identificador
from entrenamiento.dataset.preetiquetar_sam import ejecutar
from entrenamiento.dataset.propuestas_sam import escribir_atomico


class PruebasLoteSAM(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.etiquetas = self.base / "humanas"
        self.propuestas = self.base / "propuestas"
        self.manifiesto = self.base / "manifiesto.json"
        filas = []
        self.xmls = []
        for i in range(5):
            foto = f"AZULEJOS 1/foto{i}.png"
            ruta = self.base / foto
            ruta.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(ruta), np.zeros((20, 30, 3), np.uint8))
            xml = ruta.with_suffix(".xml")
            objeto = "<object><name>bueno</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>18</xmax><ymax>16</ymax></bndbox></object>"
            xml.write_text("<annotation><size><width>30</width><height>20</height></size>"
                           + objeto * 2 + "</annotation>")
            self.xmls.append(xml)
            filas.append(dict(id=identificador(foto), foto=foto))
        self.manifiesto.write_text(json.dumps(dict(version=1, tipo="originales_xml", raiz=".", imagenes=filas)))
        self.entradas = cargar_manifiesto(self.manifiesto)
        self.mascara = np.zeros((20, 30), bool)
        self.mascara[2:16, 1:18] = True
        self.mascara[5:8, 5:8] = False
        self.mascara[18, 25] = True
        self.predictor = Mock()
        self.predictor.predict.return_value = (self.mascara[None], np.array([0.8]), None)
        self.dibujar_real = Etiquetador.dibujar
        dibujo = patch.object(Etiquetador, "dibujar")
        dibujo.start()
        self.addCleanup(dibujo.stop)

    def lote(self, limite=None):
        return ejecutar(self.manifiesto, self.etiquetas, self.propuestas,
                        lambda: self.predictor, limite)

    def editor(self):
        editor = Etiquetador(None, self.entradas, self.etiquetas, self.propuestas)
        editor.cargar()
        return editor

    def test_lote_cajas_clases_exactitud_y_reanudacion(self):
        originales = {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}
        resumen = self.lote(1)
        self.assertEqual((resumen["generadas"], resumen["mascaras"], resumen["errores"]), (1, 2, 0))
        self.assertEqual(self.predictor.set_image.call_count, 1)
        np.testing.assert_array_equal(self.predictor.predict.call_args.kwargs["box"], [1, 2, 18, 16])
        ruta = self.propuestas / f"{self.entradas[0].identificador}.json"
        antes = ruta.read_bytes()
        datos = json.loads(antes)
        self.assertTrue(all(o["revision"] == "pendiente" for o in datos["objetos"]))
        np.testing.assert_array_equal(mascara_objeto(datos["objetos"][0], (20, 30)), self.mascara)
        self.assertEqual(self.lote(1)["generadas"], 1)
        self.assertEqual(ruta.read_bytes(), antes)
        for p, contenido in originales.items():
            self.assertEqual(p.read_bytes(), contenido)
        self.assertFalse(self.etiquetas.exists())

    def test_protege_todo_json_humano_y_posicion_actual(self):
        for entrada, estado in zip(self.entradas, ("aceptada", "descartada", "pendiente", "revisada")):
            escribir_atomico(self.etiquetas / f"{entrada.identificador}.json",
                             dict(estado=estado, objetos=[]))
        escribir_atomico(self.etiquetas / "sesion/progreso.json",
                         dict(actual=self.entradas[4].identificador))
        antes = {p: p.read_bytes() for p in self.etiquetas.rglob("*.json")}
        self.assertEqual(self.lote()["generadas"], 0)
        self.predictor.set_image.assert_not_called()
        self.assertEqual(antes, {p: p.read_bytes() for p in self.etiquetas.rglob("*.json")})

    def test_n_p_q_no_aceptan_y_persisten_pendientes(self):
        self.lote(1)
        editor = self.editor()
        editor.guardar(forzar=True)  # N
        editor.ir_a(1)  # navegación
        editor.ir_a(0)
        editor.guardar()  # Q
        self.assertFalse(editor.ruta_json().exists())
        nuevo = self.editor()
        self.assertEqual(nuevo.estado, "pendiente")
        self.assertEqual([o["revision"] for o in nuevo.objetos], ["pendiente"] * 2)

    def test_teclas_n_q_y_cabecera_no_aceptan(self):
        self.lote(1)
        editor = self.editor()
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=[ord("n"), ord("p"), ord("q")]):
            editor.ejecutar()
        self.assertFalse(editor.ruta_json().exists())
        self.assertEqual([o["revision"] for o in self.editor().objetos], ["pendiente"] * 2)
        # Se llama al dibujado real sobre una imagen exclusivamente sintética.
        with patch.object(cv2, "imshow"), patch.object(cv2, "putText", wraps=cv2.putText) as texto:
            self.dibujar_real(editor)
        self.assertTrue(any("PROPUESTA SIN VALIDAR: 2 pendientes" in c.args[1] for c in texto.call_args_list))

    def test_g_individual_y_a_explicita(self):
        self.lote(1)
        editor = self.editor()
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=[9, ord("g"), ord("q")]):
            editor.ejecutar()
        self.assertFalse(editor.ruta_json().exists())
        self.assertEqual([o["revision"] for o in self.editor().objetos], ["aceptada", "pendiente"])
        editor = self.editor()
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=[ord("a"), ord("n"), ord("q")]):
            editor.ejecutar()
        self.assertEqual(json.loads((self.etiquetas / f"{self.entradas[0].identificador}.json").read_text())["estado"],
                         "aceptada")

    def test_aceptacion_individual_y_correccion_sin_aceptar_restantes(self):
        self.lote(1)
        editor = self.editor()
        editor.seleccionado = 0
        editor.confirmar("defectuoso")  # reclasifica solo seleccionado
        self.assertFalse(editor.ruta_json().exists())
        nuevo = self.editor()
        self.assertEqual([o["revision"] for o in nuevo.objetos], ["aceptada", "pendiente"])
        self.assertEqual(nuevo.objetos[0]["clase"], "defectuoso")
        nuevo.seleccionado = 0
        nueva = np.eye(20, 30, dtype=bool)
        nuevo.mascaras = nueva[None]
        nuevo.confirmar("bueno")  # reemplaza máscara, no añade ni acepta otro
        self.assertEqual(len(nuevo.objetos), 2)
        np.testing.assert_array_equal(mascara_objeto(nuevo.objetos[0], (20, 30)), nueva)
        self.assertFalse(nuevo.ruta_json().exists())
        nuevo.seleccionado = 1
        nuevo.revisar_objeto("eliminar")
        datos = json.loads(nuevo.ruta_json().read_text())
        self.assertEqual(datos["estado"], "aceptada")
        self.assertEqual(len(datos["objetos"]), 1)

    def test_a_acepta_todos_y_humana_tiene_prioridad(self):
        self.lote(1)
        editor = self.editor()
        editor.aceptar()
        datos = json.loads(editor.ruta_json().read_text())
        self.assertEqual(datos["estado"], "aceptada")
        self.assertTrue(all(o["revision"] == "aceptada" for o in datos["objetos"]))
        # Incluso una propuesta rota no se carga sobre una etiqueta humana.
        (self.propuestas / editor.ruta_json().name).write_text("roto")
        self.assertIsNone(self.editor().revision)

    def test_descartar_propuesta_y_eliminar_todas_persisten_sin_resurreccion(self):
        self.lote(1)
        editor = self.editor()
        editor.descartar()
        editor.guardar(forzar=True)
        self.assertEqual(self.editor().estado, "descartada")
        self.assertFalse(editor.ruta_json().exists())
        for _ in range(2):
            editor.seleccionado = 0
            editor.revisar_objeto("eliminar")
        self.assertEqual(self.editor().objetos, [])
        self.assertFalse(editor.ruta_json().exists())
        editor.aceptar()
        self.assertEqual(json.loads(editor.ruta_json().read_text())["estado"], "revisada")

    def test_errores_xml_dimensiones_caja_clase_y_reintento(self):
        original = self.xmls[0].read_text()
        for texto in (original.replace("<width>30", "<width>31"),
                      original.replace("<xmin>1", "<xmin>-1"),
                      original.replace("<xmin>1", "<xmin>1.5"),
                      original.replace("<xmax>18", "<xmax>0"),
                      original.replace("<name>bueno", "<name>desconocido")):
            self.xmls[0].write_text(texto)
            self.assertEqual(self.lote(1)["errores"], 1)
            self.assertFalse(self.propuestas.exists())
        self.xmls[0].write_text(original)
        self.assertEqual(self.lote(1)["generadas"], 1)

    def test_error_sam_no_deja_propuesta_parcial(self):
        self.predictor.predict.side_effect = RuntimeError("SAM simulado")
        self.assertEqual(self.lote(1)["errores"], 1)
        self.assertFalse(self.propuestas.exists())
        self.predictor.predict.side_effect = None
        self.assertEqual(self.lote(1)["generadas"], 1)

    def test_publicacion_atomica_no_sobrescribe_y_fallo_conserva(self):
        ruta = self.base / "atomico.json"
        escribir_atomico(ruta, {"anterior": True})
        antes = ruta.read_bytes()
        with self.assertRaises(FileExistsError):
            escribir_atomico(ruta, {"nuevo": True}, nueva=True)
        with patch.object(Path, "replace", side_effect=OSError("disco simulado")):
            with self.assertRaises(OSError):
                escribir_atomico(ruta, {"nuevo": True})
        self.assertEqual(ruta.read_bytes(), antes)
        self.assertEqual(list(self.base.glob(".sam-*")), [])


if __name__ == "__main__":
    unittest.main()
