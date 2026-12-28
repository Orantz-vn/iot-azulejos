"""Contrato y flujo de revisión: solo imágenes sintéticas, sin ventanas ni SAM."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from entrenamiento.dataset.anotaciones import validar_anotacion, diagnosticar, rechazar_clasificacion
from entrenamiento.dataset.mascaras_sam import crear_objeto, mascara_objeto
from entrenamiento.dataset.preparar_revision_deteccion import preparar, cargar_sesion
from entrenamiento.dataset.etiquetar_revision import EtiquetadorRevision
from entrenamiento.dataset.etiquetar_sam import ALTO_CABECERA
from entrenamiento.deteccion.auditar_anotaciones import auditar


class RevisionDeteccion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.origen = self.base / "dataset"
        (self.origen / "anotaciones").mkdir(parents=True)
        self.fotos = self.base / "fotos"
        self.frames = self.base / "frames"
        self.fotos.mkdir()
        self.frames.mkdir()
        self.foto = self.fotos / "foto.png"
        cv2.imwrite(str(self.foto), np.zeros((20, 30, 3), np.uint8))
        self.mask = np.zeros((20, 30), bool)
        self.mask[2:10, 4:13] = True
        self.objeto = crear_objeto(self.mask, "bueno")
        self.datos = dict(version=2, imagen="foto.png", alto=20, ancho=30,
                          origen="foto.png", estado="aceptada", objetos=[self.objeto])
        (self.origen / "anotaciones/foto.json").write_text(json.dumps(self.datos))
        campos = ["imagen", "objeto", "clase", "tipo_origen", "origen", "etiqueta_original"]
        with (self.origen / "manifiesto.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerow(dict(imagen="foto.jpg", objeto="0", clase="bueno",
                            tipo_origen="foto", origen="foto.png",
                            etiqueta_original="anotaciones/foto.json"))
        for nombre in ("excluidos.csv", "exclusiones.csv"):
            (self.origen / nombre).write_text("motivo\nE052\n")
        self.sesion = self.base / "revision"

    def crear(self):
        return preparar(self.origen, self.sesion, self.fotos, self.frames)

    def editor(self):
        self.crear()
        editor = EtiquetadorRevision(None, self.sesion)
        with patch.object(editor, "dibujar"):
            editor.cargar()
        return editor

    def test_contrato_diagnosticos_roundtrip_y_geometria(self):
        for clase, integridad in [(None, "incompleta"), ("defectuoso", "incompleta"),
                                   ("bueno", "completa"), (None, "no_determinada")]:
            obj = diagnosticar(self.objeto, clase, integridad)
            datos = dict(self.datos, version=3, objetos=[obj], exhaustividad_confirmada=False)
            validar_anotacion(json.loads(json.dumps(datos)))
            np.testing.assert_array_equal(mascara_objeto(obj, (20, 30)), self.mask)
            self.assertEqual(obj["xmax"], 13)
            self.assertEqual(obj["clase"], clase)
        for integridad in ("incompleta", "no_determinada"):
            with self.assertRaises(ValueError):
                diagnosticar(self.objeto, "bueno", integridad)
        obj = diagnosticar(self.objeto, None, "completa")
        obj["clase"] = "bueno"
        with self.assertRaises(ValueError):
            validar_anotacion(dict(self.datos, version=3, objetos=[obj],
                                   exhaustividad_confirmada=False))
        obj = diagnosticar(self.objeto, None, "no_determinada")
        obj.pop("clase")
        with self.assertRaises(ValueError):
            validar_anotacion(dict(self.datos, version=3, objetos=[obj],
                                   exhaustividad_confirmada=False))

    def test_historico_no_se_infiere_y_version_futura_falla(self):
        antes = copy.deepcopy(self.datos)
        validar_anotacion(self.datos)
        self.assertEqual(self.datos, antes)
        with self.assertRaises(ValueError):
            validar_anotacion(dict(self.datos, version=99))

    def test_sesion_preserva_bytes_indices_exclusiones_y_no_recertifica(self):
        antes = {p.relative_to(self.origen): p.read_bytes() for p in self.origen.rglob("*") if p.is_file()}
        resumen = self.crear()
        self.assertEqual(resumen["imagenes"], 1)
        self.assertEqual(antes, {p.relative_to(self.origen): p.read_bytes() for p in self.origen.rglob("*") if p.is_file()})
        datos = json.loads((self.sesion / "anotaciones/foto.json").read_text())
        self.assertEqual(datos["estado"], "pendiente")
        self.assertFalse(datos["exhaustividad_confirmada"])
        self.assertNotIn("estado_evaluacion", datos["objetos"][0])
        self.assertEqual(datos["objetos"][0]["clase"], "bueno")
        self.assertEqual(datos["procedencia"]["estado_original"], "aceptada")
        self.assertEqual(datos["procedencia"]["indices_originales"], [0])
        self.assertEqual((self.sesion / "exclusiones.csv").read_bytes(), antes[Path("exclusiones.csv")])
        with self.assertRaises(FileExistsError):
            self.crear()
        with self.assertRaises(ValueError):
            preparar(self.origen, self.origen / "hija", self.fotos, self.frames)
        with self.assertRaises(ValueError):
            preparar(self.origen, Path("//servidor/revision"), self.fotos, self.frames)

    def test_fuente_ausente_bloquea_no_reconstruye(self):
        self.foto.unlink()
        resumen = self.crear()
        self.assertEqual(resumen["fuentes_ausentes"], 1)
        e = EtiquetadorRevision(None, self.sesion)
        with patch.object(e, "dibujar"):
            e.cargar()
            with self.assertRaises(ValueError):
                e.confirmar_exhaustividad()
        informe = auditar(self.sesion)
        self.assertEqual(informe["fuentes_ausentes"], 1)
        self.assertFalse(informe["entrenamiento_habilitado"])

    def test_flujo_unknown_recarga_confirmacion_y_edicion_invalida(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            e.seleccionado = 0
            e.integridad = "incompleta"
            e.confirmar(None)
            e.aceptar()
            e.guardar(forzar=True)
            self.assertFalse(e.exhaustividad)
            e.confirmar_exhaustividad()
            self.assertTrue(e.exhaustividad)
            e.cargar()
            self.assertIsNone(e.objetos[0]["clase"])
            self.assertEqual(e.objetos[0]["estado_evaluacion"], "no_evaluable")
            e.seleccionado = 0
            e.integridad = "incompleta"
            e.confirmar("defectuoso")
            self.assertFalse(e.exhaustividad)
            e.confirmar_exhaustividad()
            e.seleccionado = 0
            e.revisar_objeto("eliminar")
            self.assertFalse(e.exhaustividad)
            e.confirmar_exhaustividad()
        informe = auditar(self.sesion)
        self.assertEqual(informe["vacias_confirmadas"], 1)
        self.assertFalse(informe["entrenamiento_habilitado"])

    def test_no_confirma_pendientes_contorno_o_instancia_ambigua(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            with self.assertRaises(ValueError):
                e.confirmar_exhaustividad()
            e.seleccionado = 0
            e.integridad = "completa"
            e.confirmar("bueno")
            e.vertices = [(1, 1)]
            with self.assertRaises(ValueError):
                e.confirmar_exhaustividad()
            e.vertices = []
            e.datos["instancias_ambiguas"] = True
            with self.assertRaises(ValueError):
                e.confirmar_exhaustividad()

    def test_auditoria_cuenta_todas_las_localizaciones(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            e.seleccionado = 0
            e.integridad = "completa"
            e.confirmar("bueno")
            e.seleccionado = None
            e.mascaras = self.mask[None]
            e.integridad = "no_determinada"
            e.confirmar(None)
            e.aceptar()
        informe = auditar(self.sesion)
        self.assertEqual(informe["localizaciones"], 2)
        self.assertEqual(informe["evaluables"], 1)
        self.assertEqual(informe["no_evaluables"], 1)
        self.assertEqual(informe["exhaustividad_confirmada"], 0)
        self.assertFalse(informe["entrenamiento_habilitado"])

    def test_guarda_consumidores_incluso_clases_binarias(self):
        self.crear()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            rechazar_clasificacion(self.sesion)
        from entrenamiento.dataset.preparar_dataset_sam import leer_objetos
        with self.assertRaisesRegex(ValueError, "incompatible"):
            leer_objetos(self.sesion / "anotaciones", self.frames, {})
        from entrenamiento.dataset.preparar_dataset_mixto import preparar as mixto
        from entrenamiento.dataset.repartir_dataset_explicito import _leer_y_validar
        from entrenamiento.dataset.entrenar_clasificador import cargar_manifiesto, cargar_anotaciones
        destino = self.base / "nunca"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            mixto(self.base / "ausente.json", self.sesion / "anotaciones",
                  self.frames, self.frames, self.base / "ausente.csv", destino)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _leer_y_validar(self.sesion)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            cargar_manifiesto(self.sesion / "manifiesto.csv", self.sesion)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            cargar_anotaciones(self.sesion / "anotaciones")
        self.assertFalse(destino.exists())

    def test_teclado_e_enter_solo_y_unknown_gris_dibuja(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            for tecla in ("\t", "o", "j", "a", "n", "p"):
                e.tecla(ord(tecla))
                self.assertFalse(e.exhaustividad)
            e.publicar_revision()
            self.assertFalse(e.exhaustividad)
            e.tecla(ord("e"))
            e.tecla(ord("a"))  # Otra acción cancela la doble confirmación.
            self.assertFalse(e.confirmacion_pendiente)
            e.tecla(ord("e"))
            e.tecla(13)
            self.assertTrue(e.exhaustividad)
            e.tecla(ord("u"))
            self.assertFalse(e.exhaustividad)
            e.tecla(ord("e"))
            e.tecla(13)  # Imagen vacía, confirmada explícitamente.
            self.assertFalse(e.tecla(ord("q")))
        e.objetos = [diagnosticar(self.objeto, None, "no_determinada")]
        e.seleccionado = 0
        with patch.object(cv2, "imshow") as mostrar:
            e.dibujar()
            self.assertTrue(mostrar.called)
        from entrenamiento.dataset.etiquetar_sam import COLORES
        self.assertEqual(len(set(COLORES[None])), 1)

    def test_empezar_edicion_invalida_exhaustividad_guardada(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            e.seleccionado = 0
            e.integridad = "completa"
            e.confirmar("bueno")
            e.confirmar_exhaustividad()
            e.modo_contorno = True
            e.raton(cv2.EVENT_LBUTTONDOWN, 5, 118 + 5)
        self.assertFalse(e.exhaustividad)
        self.assertFalse(json.loads(e.ruta_json().read_text())["exhaustividad_confirmada"])

    def test_solo_contorno_no_invoca_predictor_ausente(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            e.modo_contorno = True
            e.tecla(ord("c"))
            self.assertTrue(e.modo_contorno)

    def test_exclusion_no_puede_reintroducirse(self):
        (self.origen / "exclusiones.csv").write_text("imagen\nfoto.jpg\n")
        with self.assertRaisesRegex(ValueError, "excluid"):
            self.crear()
        self.assertFalse(self.sesion.exists())

    def test_geometria_caja_y_poligono_historicos(self):
        for quitar in (("mascara",), ("mascara", "poligono")):
            obj = copy.deepcopy(self.objeto)
            for k in quitar:
                obj.pop(k)
            np.testing.assert_array_equal(mascara_objeto(obj, (20, 30)), self.mask)
        for version in (True, 4, "3"):
            with self.assertRaises(ValueError):
                validar_anotacion(dict(self.datos, version=version))

    def test_poligono_historico_aproximado_conserva_caja_exclusiva(self):
        # Los contornos antiguos pueden ser aproximados, no son RLE exactos.
        obj = copy.deepcopy(self.objeto)
        obj.pop("mascara")
        obj["xmax"] += 2
        datos = dict(self.datos, version=3, objetos=[diagnosticar(obj, None, "no_determinada")],
                     exhaustividad_confirmada=False)
        antes = copy.deepcopy(datos)
        validar_anotacion(datos)
        self.assertEqual(datos, antes)
        obj["xmax"] = 5  # El contorno ya no está contenido en la caja.
        with self.assertRaises(ValueError):
            validar_anotacion(dict(datos, objetos=[diagnosticar(obj, None, "no_determinada")]))

    def test_cierre_ventana_y_navegacion_no_certifican(self):
        e = self.editor()
        with patch.object(e, "dibujar"), patch.object(cv2, "namedWindow"), \
                patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "waitKey", return_value=255), \
                patch.object(cv2, "getWindowProperty", return_value=0):
            e.ejecutar()
        self.assertFalse(json.loads(e.ruta_json().read_text())["exhaustividad_confirmada"])

    def test_manifiesto_csv_v3_sin_marca_tambien_se_rechaza(self):
        from entrenamiento.dataset.entrenar_clasificador import cargar_manifiesto
        csv_path = self.base / "manifiesto.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["version", "particion", "clase", "video", "recorte"])
            w.writeheader()
            for particion in ("train", "validacion"):
                for clase in ("bueno", "defectuoso"):
                    w.writerow(dict(version="3", particion=particion, clase=clase,
                                    video=particion, recorte="ausente.jpg"))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            cargar_manifiesto(csv_path, self.base)

    def test_correspondencia_objetos_sobrevive_reemplazo_y_adicion(self):
        e = self.editor()
        self.assertEqual(e.objetos[0]["indice_original"], 0)
        with patch.object(e, "dibujar"):
            e.seleccionado = 0
            e.mascaras = self.mask[None]
            e.integridad = "incompleta"
            e.confirmar("defectuoso")
            self.assertEqual(e.objetos[0]["indice_original"], 0)
            e.mascaras = self.mask[None]
            e.integridad = "incompleta"
            e.confirmar(None)
            self.assertIsNone(e.objetos[1]["indice_original"])

    def test_contrato_estructura_invalida_error_explicito(self):
        for datos in ([], None, {"version": 3, "alto": True, "ancho": 30},
                      dict(self.datos, version=3, objetos=[None], exhaustividad_confirmada=False)):
            with self.assertRaises(ValueError):
                validar_anotacion(datos)

    def test_invariantes_invalidas_contrato_y_guardas_sin_marca(self):
        from entrenamiento.dataset.anotaciones import validar_diagnostico, rechazar_filas_clasificacion
        obj = diagnosticar(self.objeto, "bueno", "completa")
        for cambios in ({"integridad_visible": "auto"}, {"estado_evaluacion": "auto"},
                        {"clase": "unknown"}, {"revision": "pendiente"},
                        {"xmin": 0.5}, {"xmin": -1},
                        {"mascara": {"formato": "rle_c", "tamano": [20, 30], "cuentas": [600]}}):
            with self.subTest(cambios=cambios):
                with self.assertRaises(ValueError):
                    validar_anotacion(dict(self.datos, version=3, objetos=[dict(obj, **cambios)],
                                           exhaustividad_confirmada=False))
        for cambios in ({"exhaustividad_confirmada": None}, {"estado": "auto"}, {"objetos": None}):
            datos = dict(self.datos, version=3, objetos=[obj], exhaustividad_confirmada=False)
            datos.update(cambios)
            with self.assertRaises(ValueError):
                validar_anotacion(datos)
        with self.assertRaises(ValueError):
            validar_anotacion(dict(self.datos, exhaustividad_confirmada=True))
        for cambios in ({"estado": "descartada"}, {"instancias_ambiguas": True},
                        {"objetos": [dict(self.objeto, revision="pendiente")]}):
            datos = dict(self.datos, version=3, objetos=[obj], exhaustividad_confirmada=True)
            datos.update(cambios)
            with self.assertRaises(ValueError):
                validar_anotacion(datos)
        with self.assertRaises(ValueError):
            validar_diagnostico(dict(obj, estado_evaluacion="no_evaluable"))
        rechazar_filas_clasificacion([{"version": "2"}])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            rechazar_filas_clasificacion([{"estado_evaluacion": "evaluable"}])
        carpeta = self.base / "sueltas"
        carpeta.mkdir()
        (carpeta / "a.json").write_text(json.dumps(
            dict(self.datos, version=3, objetos=[obj], exhaustividad_confirmada=False)))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            rechazar_clasificacion(carpeta)

    def test_preparador_rechaza_snapshot_corrupto_antes_publicar(self):
        ruta = self.origen / "manifiesto.csv"
        original = ruta.read_text()
        with ruta.open(newline="") as f:
            lector = csv.DictReader(f)
            columnas, fila = lector.fieldnames, next(lector)
        for cambios in ({"etiqueta_original": "../fuera.json"}, {"objeto": "2"},
                        {"clase": "defectuoso"}, {"tipo_origen": "otro"},
                        {"origen": "otra.png"}):
            with self.subTest(cambios=cambios):
                with ruta.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=columnas)
                    w.writeheader()
                    w.writerow(dict(fila, **cambios))
                with self.assertRaises(ValueError):
                    self.crear()
                self.assertFalse(self.sesion.exists())
        ruta.write_text(",".join(columnas) + "\n")
        with self.assertRaises(ValueError):
            self.crear()
        ruta.write_text(original)
        datos = dict(self.datos, version=3, objetos=[diagnosticar(self.objeto, "bueno", "completa")],
                     exhaustividad_confirmada=False)
        (self.origen / "anotaciones/foto.json").write_text(json.dumps(datos))
        with self.assertRaises(ValueError):
            self.crear()

    def test_sesion_rechaza_version_vacia_colision_fuente_y_ruta(self):
        self.crear()
        ruta = self.sesion / "sesion_revision.json"
        datos = json.loads(ruta.read_text())
        for cambios in ({"version": 4}, {"imagenes": []},
                        {"imagenes": datos["imagenes"] * 2},
                        {"imagenes": [dict(datos["imagenes"][0], anotacion="otra/a.json")]},
                        {"imagenes": [dict(datos["imagenes"][0], fuente_relativa="foto.exe")]},
                        {"imagenes": [dict(datos["imagenes"][0], fuente_relativa="../fuera.png")]}):
            ruta.write_text(json.dumps(dict(datos, **cambios)))
            with self.assertRaises(ValueError):
                cargar_sesion(self.sesion)

    def test_auditoria_control_inventario_procedencia_y_descarte(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            e.descartar()
        informe = auditar(self.sesion)
        self.assertEqual(informe["imagenes_bloqueadas"], 1)
        (self.sesion / "excluidos.csv").write_text("alterado\n")
        (self.sesion / "anotaciones/extra.json").write_text("{}")
        datos = json.loads(e.ruta_json().read_text())
        datos["procedencia"]["sha256"] = "alterado"
        e.ruta_json().write_text(json.dumps(datos))
        self.assertGreaterEqual(len(auditar(self.sesion)["errores"]), 3)
        datos["procedencia"]["sha256"] = self.sesion_original_sha()
        datos["imagen"] = "otra.png"
        e.ruta_json().write_text(json.dumps(datos))
        self.assertTrue(any("Identidad" in x for x in auditar(self.sesion)["errores"]))

    def sesion_original_sha(self):
        return cargar_sesion(self.sesion)["imagenes"][0]["sha256_anotacion"]

    def test_gui_errores_y_contorno_sintetico_sin_gui(self):
        e = self.editor()
        with patch.object(e, "dibujar"):
            with self.assertRaises(ValueError):
                e.confirmar("bueno")  # Integridad aún no declarada.
            e.integridad = "completa"
            with self.assertRaises(ValueError):
                e.confirmar("bueno")  # Sin selección ni máscara.
            with self.assertRaises(ValueError):
                e.revisar_objeto("aceptar")
            for tecla in ("\t", "f", "b", "c"):
                e.tecla(ord(tecla))
            for x, y in ((2, 2), (10, 2), (10, 10)):
                e.raton(cv2.EVENT_LBUTTONDOWN, x, ALTO_CABECERA + y)
            e.tecla(13)
            e.tecla(ord("m"))
            e.tecla(ord("i"))
            e.tecla(ord("j"))
            e.tecla(ord("h"))
            self.assertTrue(e.datos["instancias_ambiguas"])
            e.tecla(ord("h"))
            e.tecla(ord("r"))
            e.tecla(ord("x"))
            e.tecla(ord("a"))
            e.confirmar_exhaustividad()
            e.reanudar()
            e.indice = 0
        self.assertEqual(auditar(self.sesion)["localizaciones"], 2)

    def test_fuente_ilegible_dimensiones_y_bloqueo_dibujo(self):
        for respuesta in (None, np.zeros((2, 2, 3), np.uint8)):
            with self.subTest(respuesta=respuesta is None):
                # Cada iteración carga la misma sesión, sin tocar su fuente real.
                if not self.sesion.exists():
                    self.crear()
                e = EtiquetadorRevision(None, self.sesion)
                with patch.object(cv2, "imread", return_value=respuesta), \
                        patch.object(cv2, "imshow") as mostrar:
                    e.cargar()
                    self.assertTrue(e.bloqueo)
                    self.assertTrue(mostrar.called)
                    e.raton(cv2.EVENT_LBUTTONDOWN, 3, ALTO_CABECERA + 3)
                    with self.assertRaises(ValueError):
                        e.tecla(ord("b"))

    def test_fuente_no_correspondiente_bloquea_revision(self):
        e = self.editor()
        datos = json.loads(e.ruta_json().read_text())
        datos["imagen"] = "otra.png"
        e.ruta_json().write_text(json.dumps(datos))
        with patch.object(e, "dibujar"):
            e.cargar()
            self.assertTrue(e.bloqueo)
            with self.assertRaises(ValueError):
                e.confirmar_exhaustividad()

    def test_preparacion_colision_y_fallo_escritura_no_publican(self):
        from entrenamiento.dataset.preparar_revision_deteccion import cargar_sesion as real
        sentinel = self.sesion / "ajeno.txt"

        def publicar_otro(base):
            datos = real(base)
            self.sesion.mkdir()
            sentinel.write_text("ajeno")
            return datos

        with patch("entrenamiento.dataset.preparar_revision_deteccion.cargar_sesion",
                   side_effect=publicar_otro):
            with self.assertRaises(FileExistsError):
                self.crear()
        self.assertEqual(sentinel.read_text(), "ajeno")
        with patch("entrenamiento.dataset.preparar_revision_deteccion.escribir_atomico",
                   side_effect=OSError("Fallo sintético de escritura")):
            with self.assertRaises(OSError):
                preparar(self.origen, self.base / "fallida", self.fotos, self.frames)
        self.assertFalse((self.base / "fallida").exists())

    def test_legacy_gui_y_propuestas_rechazan_version_nueva(self):
        from entrenamiento.dataset.etiquetar_sam import Etiquetador
        from entrenamiento.dataset.propuestas_sam import validar_propuesta
        from entrenamiento.dataset.originales_sam import EntradaImagen
        self.crear()
        e = Etiquetador(None, [self.foto], self.sesion / "anotaciones")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            e.cargar()
        propuesta = dict(self.datos, version=1, tipo="propuesta_sam", id="foto",
                         estado_evaluacion="evaluable",
                         objetos=[diagnosticar(self.objeto, "bueno", "completa")])
        with self.assertRaises(ValueError):
            validar_propuesta(propuesta, EntradaImagen(self.foto, "foto", "foto.png"), (20, 30))

    def test_poligono_fuera_limites_y_version_historica_en_sesion(self):
        obj = diagnosticar(self.objeto, None, "no_determinada")
        obj.pop("mascara")
        obj["poligono"] = [[-1, 0], [1, 0], [1, 3]]
        with self.assertRaises(ValueError):
            validar_anotacion(dict(self.datos, version=3, objetos=[obj], exhaustividad_confirmada=False))
        e = self.editor()
        e.ruta_json().write_text(json.dumps(self.datos))
        with patch.object(e, "dibujar"):
            with self.assertRaises(ValueError):
                e.cargar()
        self.assertTrue(any("no v3" in x for x in auditar(self.sesion)["errores"]))

    def test_fallos_copia_historico_y_controles_no_publican(self):
        import shutil
        real = shutil.copyfile
        for control in (False, True):
            def copiar(src, dst):
                resultado = real(src, dst)
                if (control and Path(dst).name == "manifiesto.csv") or (
                    not control and "historicos" in Path(dst).parts
                ):
                    Path(dst).write_text("corrupción sintética")
                return resultado
            with self.subTest(control=control):
                with patch("entrenamiento.dataset.preparar_revision_deteccion.shutil.copyfile", side_effect=copiar):
                    with self.assertRaises(OSError):
                        self.crear()
                self.assertFalse(self.sesion.exists())
        (self.origen / "excluidos.csv").unlink()
        with patch("entrenamiento.dataset.preparar_revision_deteccion.validar_exclusiones"):
            with self.assertRaises(FileNotFoundError):
                self.crear()
        self.assertFalse(self.sesion.exists())

    def test_ruta_anotacion_incorrecta_y_fuentes_ambiguas(self):
        ruta = self.origen / "manifiesto.csv"
        with ruta.open(newline="") as f:
            lector = csv.DictReader(f)
            columnas, fila = lector.fieldnames, next(lector)
        with ruta.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columnas)
            w.writeheader()
            w.writerow(dict(fila, etiqueta_original="otra/foto.json"))
        with self.assertRaises(ValueError):
            self.crear()
        datos = dict(self.datos, objetos=[self.objeto, self.objeto])
        (self.origen / "anotaciones/foto.json").write_text(json.dumps(datos))
        with ruta.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columnas)
            w.writeheader()
            w.writerow(fila)
            w.writerow(dict(fila, objeto="1", origen="otra.png"))
        with self.assertRaises(ValueError):
            self.crear()

    def test_bucle_gui_simulado_errores_y_salida_sin_certificar(self):
        e = self.editor()
        teclas = [255, ord("b"), 9, ord("f"), ord("b"), ord("a"), ord("q")]
        with patch.object(e, "dibujar"), patch.object(cv2, "namedWindow"), \
                patch.object(cv2, "setMouseCallback"), \
                patch.object(cv2, "waitKey", side_effect=teclas), \
                patch.object(cv2, "getWindowProperty", return_value=1):
            e.ejecutar()
        self.assertFalse(e.exhaustividad)
        self.assertEqual(e.objetos[0]["estado_evaluacion"], "evaluable")
        with patch.object(e, "dibujar"):
            e.seleccionado = 0
            e.tecla(ord("v"))
        self.assertEqual(e.objetos, [])
        e.imagenes.append(self.foto)
        with patch.object(e, "ir_a") as ir:
            e.tecla(ord("n"))
            ir.assert_called_once_with(1)

    def test_auditoria_detecta_caja_fuente_y_ruta_inseguras(self):
        self.crear()
        ruta = self.sesion / "anotaciones/foto.json"
        datos = json.loads(ruta.read_text())
        datos["objetos"][0]["xmax"] = 20
        ruta.write_text(json.dumps(datos))
        self.assertTrue(auditar(self.sesion)["errores"])
        self.foto.write_bytes(b"alterada")
        self.assertTrue(auditar(self.sesion)["errores"])
        manifest = self.sesion / "sesion_revision.json"
        d = json.loads(manifest.read_text())
        d["imagenes"][0]["anotacion"] = "../fuera.json"
        manifest.write_text(json.dumps(d))
        with self.assertRaises(ValueError):
            cargar_sesion(self.sesion)


if __name__ == "__main__":
    unittest.main()
