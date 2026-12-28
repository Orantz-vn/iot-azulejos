import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from entrenamiento.dataset.revisar_errores_validacion import _celda, generar_revision

COLUMNAS_MANIFIESTO = [
    "recorte", "clase", "video", "imagen", "objeto", "particion",
    "tipo_origen", "origen", "etiqueta_original",
]
COLUMNAS_PREDICCIONES = [
    "imagen", "video", "clase_real", "clase_predicha", "prob_bueno", "prob_defectuoso",
]
COLUMNAS_GEOMETRIA = [
    "imagen", "video", "objeto", "clase", "particion", "vertices",
    "relacion_lados", "ocupacion_caja",
]

# (video, imagen, objeto, clase_real, clase_predicha); orden = orden del entrenador.
VALIDACION = [
    ("v1.mp4", "video_v1_t0001.50s.jpg", 0, "bueno", "bueno"),
    ("v1.mp4", "video_v1_t0001.50s.jpg", 1, "bueno", "defectuoso"),
    ("v1.mp4", "video_v1_t0001.50s.jpg", 2, "bueno", "bueno"),
    ("v2.avi", "video_v2_t0010.00s.jpg", 0, "defectuoso", "bueno"),
    ("v2.avi", "video_v2_t0010.00s.jpg", 1, "bueno", "defectuoso"),
    ("v2.avi", "video_v2_t0012.00s.jpg", 0, "defectuoso", "defectuoso"),
]


def escribir_csv(ruta: Path, columnas, filas):
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def leer_csv(ruta: Path):
    with ruta.open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


class Caso:
    """Dataset y experimento sintéticos con el formato del entrenador."""

    def __init__(self, raiz: Path, validacion=VALIDACION):
        self.raiz = raiz
        self.dataset = raiz / "dataset"
        self.experimento = raiz / "experimento"
        self.salida = raiz / "revision"
        self.manifiesto = []
        for indice, clase in enumerate(("bueno", "defectuoso")):
            self.manifiesto.append(self.fila("train", "fotos:F", f"foto_{indice}.jpg", 0, clase, "foto"))
        for video, imagen, objeto, clase, _ in validacion:
            self.manifiesto.append(self.fila("validacion", video, imagen, objeto, clase, "video"))
        self.predicciones = []
        for video, imagen, _, clase, predicha in validacion:
            prob_def = 0.9 if predicha == "defectuoso" else 0.2
            self.predicciones.append({
                "imagen": imagen, "video": video, "clase_real": clase,
                "clase_predicha": predicha, "prob_bueno": repr(1 - prob_def),
                "prob_defectuoso": repr(prob_def),
            })
        self.geometria = [
            {"imagen": f["imagen"], "video": f["video"], "objeto": f["objeto"],
             "clase": f["clase"], "particion": f["particion"], "vertices": 4,
             "relacion_lados": 0.5, "ocupacion_caja": 0.9}
            for f in self.manifiesto if f["particion"] == "train"
        ] + [
            {"imagen": f["imagen"], "video": f["video"], "objeto": f["objeto"],
             "clase": f["clase"], "particion": f["particion"], "vertices": 4,
             "relacion_lados": 0.5, "ocupacion_caja": 0.9}
            for f in self.manifiesto if f["particion"] == "validacion"
        ]
        matriz = [[0, 0], [0, 0]]
        indice = {"bueno": 0, "defectuoso": 1}
        for *_, real, predicha in validacion:
            matriz[indice[real]][indice[predicha]] += 1
        self.metricas = {
            "clases": ["bueno", "defectuoso"],
            "matriz_confusion_filas_real_columnas_predicho": matriz,
            "total": len(validacion),
            "validacion_muestras": len(validacion),
            "videos_validacion": sorted({v[0] for v in validacion}),
        }

    def fila(self, particion, video, imagen, objeto, clase, tipo):
        nombre = f"{Path(imagen).stem}_{objeto:03d}.jpg"
        return {
            "recorte": f"crops/{particion}/{clase}/{nombre}", "clase": clase,
            "video": video, "imagen": imagen, "objeto": str(objeto),
            "particion": particion, "tipo_origen": tipo,
            "origen": imagen.removeprefix("video_"),
            "etiqueta_original": f"anotaciones/{Path(imagen).stem}.json",
        }

    def escribir(self, crear_recortes=True):
        self.dataset.mkdir(parents=True, exist_ok=True)
        self.experimento.mkdir(parents=True, exist_ok=True)
        escribir_csv(self.dataset / "manifiesto.csv", COLUMNAS_MANIFIESTO, self.manifiesto)
        if crear_recortes:
            for fila in self.manifiesto:
                ruta = self.dataset / fila["recorte"]
                if (fila["recorte"].startswith(("/", "\\")) or "\\" in fila["recorte"]
                        or ".." in fila["recorte"] or ":" in fila["recorte"]):
                    continue
                ruta.parent.mkdir(parents=True, exist_ok=True)
                ruta.write_bytes(b"recorte sintetico")
        escribir_csv(self.experimento / "predicciones_validacion.csv",
                     COLUMNAS_PREDICCIONES, self.predicciones)
        escribir_csv(self.experimento / "geometria.csv", COLUMNAS_GEOMETRIA, self.geometria)
        (self.experimento / "metricas.json").write_text(json.dumps(self.metricas), encoding="utf-8")
        return self

    def generar(self, **kwargs):
        return generar_revision(self.dataset, self.experimento, self.salida, **kwargs)


class PruebasRevisionErrores(unittest.TestCase):
    def setUp(self):
        self._temporal = tempfile.TemporaryDirectory()
        self.raiz = Path(self._temporal.name)

    def tearDown(self):
        self._temporal.cleanup()

    def assert_falla_sin_salida(self, caso, excepcion=ValueError, patron=None, **kwargs):
        with self.assertRaisesRegex(excepcion, patron or ".") if patron else self.assertRaises(excepcion):
            caso.generar(**kwargs)
        self.assertFalse(caso.salida.exists())
        self.assertEqual([p.name for p in caso.salida.parent.iterdir() if p.name.startswith(".revision")], [])

    # --- Correspondencia y reporte exacto ---------------------------------
    def test_celda_neutraliza_formulas_tras_prefijos_whitespace_y_controles(self):
        peligrosos = (
            "=SUM(1,1)", "+cmd", "-2+3", "@SUM(1,1)",
            "\n=SUM(1,1)", "\r+cmd", "\t-2+3", "  @SUM(1,1)",
            "\u00a0=SUM(1,1)", "\u0085+cmd", "\u2028-2+3",
            "\u200b@SUM(1,1)", "\u200e=SUM(1,1)",
        )
        for valor in peligrosos:
            with self.subTest(valor=repr(valor)):
                self.assertEqual(_celda(valor), "'" + valor)

    def test_celda_preserva_valores_normales_y_whitespace_sin_formula(self):
        for valor in ("", "video.mp4", "  nombre", "\n texto", "\u200btexto", "texto=1"):
            with self.subTest(valor=repr(valor)):
                self.assertEqual(_celda(valor), valor)

    def test_formulas_se_neutralizan_en_ambos_csv(self):
        caso = Caso(self.raiz)
        original = "v1.mp4"
        malicioso = "\n\u200b=1+1"
        for fila in caso.manifiesto:
            if fila["video"] == original:
                fila["video"] = malicioso
        for fila in caso.predicciones:
            if fila["video"] == original:
                fila["video"] = malicioso
        for fila in caso.geometria:
            if fila["video"] == original:
                fila["video"] = malicioso
        caso.metricas["videos_validacion"] = sorted({
            fila["video"] for fila in caso.manifiesto if fila["particion"] == "validacion"
        })

        caso.escribir().generar()
        errores = leer_csv(caso.salida / "errores.csv")
        resumen = leer_csv(caso.salida / "resumen_por_video.csv")
        self.assertIn("'" + malicioso, [fila["video"] for fila in errores])
        self.assertIn("'" + malicioso, [fila["video"] for fila in resumen])

    def test_duplicados_misma_imagen_se_asignan_al_objeto_y_recorte_exactos(self):
        caso = Caso(self.raiz).escribir()
        resumen = caso.generar(fp_esperados=2, fn_esperados=1)
        errores = leer_csv(caso.salida / "errores.csv")
        self.assertEqual(
            [(e["id_error"], e["tipo_error"], e["posicion_validacion"], e["video"],
              e["imagen"], e["objeto"], e["recorte"], e["clase_real"], e["clase_predicha"])
             for e in errores],
            [
                ("E001", "FP", "2", "v1.mp4", "video_v1_t0001.50s.jpg", "1",
                 "crops/validacion/bueno/video_v1_t0001.50s_001.jpg", "bueno", "defectuoso"),
                ("E002", "FN", "4", "v2.avi", "video_v2_t0010.00s.jpg", "0",
                 "crops/validacion/defectuoso/video_v2_t0010.00s_000.jpg", "defectuoso", "bueno"),
                ("E003", "FP", "5", "v2.avi", "video_v2_t0010.00s.jpg", "1",
                 "crops/validacion/bueno/video_v2_t0010.00s_001.jpg", "bueno", "defectuoso"),
            ],
        )
        self.assertEqual(errores[0]["segundo_video"], "1.50")
        self.assertEqual(errores[0]["origen"], "v1_t0001.50s.jpg")
        self.assertEqual(errores[0]["prob_defectuoso"], "0.9")
        self.assertTrue(all(e["observacion"] == "" for e in errores))
        self.assertTrue(all(e["estado_revision"] == "pendiente" for e in errores))
        self.assertEqual(resumen["errores"], 3)
        self.assertEqual(resumen["falsos_positivos"], 2)
        self.assertEqual(resumen["falsos_negativos"], 1)
        self.assertIn("no permite detectar una permuta de scores", resumen["limitacion_correspondencia"])
        html = (caso.salida / "index.html").read_text(encoding="utf-8")
        self.assertIn("no permite detectar una permuta de scores", html)

    def test_resumen_por_video_exacto(self):
        caso = Caso(self.raiz).escribir()
        caso.generar()
        filas = leer_csv(caso.salida / "resumen_por_video.csv")
        self.assertEqual(
            [(f["video"], f["validacion_total"], f["verdaderos_negativos"], f["falsos_positivos"],
              f["falsos_negativos"], f["verdaderos_positivos"], f["errores"]) for f in filas],
            [("v1.mp4", "3", "2", "1", "0", "0", "1"),
             ("v2.avi", "3", "0", "1", "1", "1", "2")],
        )

    def test_reporte_51_fp_y_1_fn_como_experimento_real(self):
        validacion = []
        for indice in range(145):
            video = f"v{indice % 5}.mp4"
            predicha = "defectuoso" if indice < 51 else "bueno"
            validacion.append((video, f"video_{video}_t{indice // 3:04d}.00s.jpg", indice % 3,
                               "bueno", predicha))
        for indice in range(6):
            validacion.append(("v0.mp4", f"video_d_t{indice:04d}.00s.jpg", 0, "defectuoso",
                               "bueno" if indice == 0 else "defectuoso"))
        caso = Caso(self.raiz, validacion).escribir()
        resumen = caso.generar(fp_esperados=51, fn_esperados=1)
        errores = leer_csv(caso.salida / "errores.csv")
        self.assertEqual(len(errores), 52)
        self.assertEqual(sum(e["tipo_error"] == "FP" for e in errores), 51)
        self.assertEqual(sum(e["tipo_error"] == "FN" for e in errores), 1)
        self.assertEqual(len({e["id_error"] for e in errores}), 52)
        self.assertEqual(len({e["recorte"] for e in errores}), 52)
        por_video = {f["video"]: f for f in leer_csv(caso.salida / "resumen_por_video.csv")}
        self.assertEqual({v: int(f["falsos_positivos"]) for v, f in por_video.items()},
                         {"v0.mp4": 11, "v1.mp4": 10, "v2.mp4": 10, "v3.mp4": 10, "v4.mp4": 10})
        self.assertEqual(sum(int(f["falsos_negativos"]) for f in por_video.values()), 1)
        self.assertEqual(resumen["matriz"], [[94, 51], [1, 5]])
        html = (caso.salida / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('<tr class="error">'), 52)

    def test_recuentos_esperados_distintos_fallan(self):
        caso = Caso(self.raiz).escribir()
        self.assert_falla_sin_salida(caso, ValueError, "esperad", fp_esperados=51, fn_esperados=1)

    # --- Orden, longitud y clases -------------------------------------------
    def test_desorden_de_predicciones_falla(self):
        caso = Caso(self.raiz)
        caso.predicciones[2], caso.predicciones[3] = caso.predicciones[3], caso.predicciones[2]
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "desalinead")

    def test_duplicados_reordenados_en_manifiesto_tras_entrenar_fallan(self):
        caso = Caso(self.raiz)
        # Filas 2 y 3 del manifiesto: misma imagen, vídeo y clase; solo cambia el objeto.
        caso.manifiesto[2], caso.manifiesto[3] = caso.manifiesto[3], caso.manifiesto[2]
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "geometria")

    def test_geometria_reordenada_o_ausente_falla(self):
        caso = Caso(self.raiz)
        caso.geometria[2], caso.geometria[3] = caso.geometria[3], caso.geometria[2]
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "geometria")
        caso2 = Caso(self.raiz / "b").escribir()
        (caso2.experimento / "geometria.csv").unlink()
        self.assert_falla_sin_salida(caso2, FileNotFoundError)

    def test_mismatch_video_imagen_o_clase_real_falla(self):
        for campo, valor in (("video", "otro.mp4"), ("imagen", "otra.jpg"), ("clase_real", "defectuoso")):
            with self.subTest(campo=campo):
                caso = Caso(self.raiz / campo)
                caso.predicciones[1][campo] = valor
                self.assert_falla_sin_salida(caso.escribir(), ValueError, "desalinead")

    def test_clase_predicha_incoherente_con_probabilidades_falla(self):
        caso = Caso(self.raiz)
        caso.predicciones[0]["clase_predicha"] = "defectuoso"
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "argmax")

    def test_longitud_distinta_falla(self):
        caso = Caso(self.raiz)
        caso.predicciones.pop()
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "longitud|número")
        caso2 = Caso(self.raiz / "b")
        caso2.predicciones.append(dict(caso2.predicciones[-1]))
        self.assert_falla_sin_salida(caso2.escribir(), ValueError, "longitud|número")

    def test_clases_desconocidas_fallan(self):
        caso = Caso(self.raiz)
        caso.predicciones[0]["clase_predicha"] = "roto"
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "[Cc]lase")
        caso2 = Caso(self.raiz / "b")
        caso2.manifiesto[3]["clase"] = "roto"
        self.assert_falla_sin_salida(caso2.escribir(), ValueError, "[Cc]lase")

    def test_cabecera_de_predicciones_distinta_falla(self):
        caso = Caso(self.raiz).escribir()
        ruta = caso.experimento / "predicciones_validacion.csv"
        texto = ruta.read_text(encoding="utf-8").replace("prob_defectuoso", "score", 1)
        ruta.write_text(texto, encoding="utf-8")
        self.assert_falla_sin_salida(caso, ValueError, "[Cc]olumnas")

    def test_matriz_de_metricas_distinta_falla(self):
        caso = Caso(self.raiz)
        caso.metricas["matriz_confusion_filas_real_columnas_predicho"] = [[94, 51], [1, 5]]
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "metricas")

    def test_objeto_repetido_en_validacion_falla(self):
        caso = Caso(self.raiz)
        caso.manifiesto[3]["objeto"] = "0"
        caso.manifiesto[3]["recorte"] = "crops/validacion/bueno/otro.jpg"
        for fila in caso.geometria:
            if fila["imagen"] == caso.manifiesto[3]["imagen"] and fila["objeto"] == "1":
                fila["objeto"] = "0"
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "repetid")

    # --- Puntuaciones ----------------------------------------------------------
    def test_puntuaciones_invalidas_fallan(self):
        for valor in ("nan", "NaN", "inf", "-inf", "1.5", "-0.1", "abc", ""):
            with self.subTest(valor=valor):
                caso = Caso(self.raiz / f"p{abs(hash(valor))}")
                caso.predicciones[0]["prob_defectuoso"] = valor
                self.assert_falla_sin_salida(caso.escribir(), ValueError, "[Pp]robabilidad")

    def test_probabilidades_que_no_suman_uno_fallan(self):
        caso = Caso(self.raiz)
        caso.predicciones[0]["prob_bueno"] = "0.5"
        caso.predicciones[0]["prob_defectuoso"] = "0.2"
        self.assert_falla_sin_salida(caso.escribir(), ValueError, "suman")

    # --- Rutas -------------------------------------------------------------------
    def test_recortes_con_rutas_windows_o_escapes_fallan(self):
        for valor in (
            r"crops\validacion\bueno\x.jpg", r"C:\x.jpg", "C:/x.jpg", "/x.jpg",
            "crops/../../x.jpg", r"\\servidor\share\x.jpg", "//servidor/share/x.jpg",
            "otros/x.jpg", "crops/validacion/x.exe", "crops/x.jpg:ads",
        ):
            with self.subTest(valor=valor):
                caso = Caso(self.raiz / f"r{abs(hash(valor))}")
                caso.manifiesto[3]["recorte"] = valor
                self.assert_falla_sin_salida(caso.escribir(), ValueError)

    def test_recorte_ausente_falla(self):
        caso = Caso(self.raiz).escribir()
        (caso.dataset / caso.manifiesto[3]["recorte"]).unlink()
        self.assert_falla_sin_salida(caso, FileNotFoundError)

    def crear_enlace_directorio(self, enlace: Path, destino: Path):
        if os.name == "nt":
            resultado = subprocess.run(["cmd", "/c", "mklink", "/J", str(enlace), str(destino)],
                                       capture_output=True, check=False)
            if resultado.returncode != 0:
                self.skipTest("No se pudo crear junction")
        else:
            enlace.symlink_to(destino, target_is_directory=True)

    def test_recorte_dentro_de_enlace_que_sale_del_dataset_falla(self):
        caso = Caso(self.raiz).escribir()
        externo = self.raiz / "externo"
        externo.mkdir()
        (externo / "video_v1_t0001.50s_001.jpg").write_bytes(b"x")
        carpeta = caso.dataset / "crops" / "validacion" / "bueno"
        for ruta in carpeta.iterdir():
            (externo / ruta.name).write_bytes(b"x")
            ruta.unlink()
        carpeta.rmdir()
        self.crear_enlace_directorio(carpeta, externo)
        self.assert_falla_sin_salida(caso, ValueError, "fuera de la base")

    def test_metadato_enlazado_fuera_del_experimento_falla(self):
        caso = Caso(self.raiz).escribir()
        externo = self.raiz / "externo"
        externo.mkdir()
        ruta = caso.experimento / "predicciones_validacion.csv"
        (externo / "p.csv").write_bytes(ruta.read_bytes())
        ruta.unlink()
        try:
            ruta.symlink_to(externo / "p.csv")
        except OSError:
            self.skipTest("Sin permiso para crear symlinks de archivo")
        self.assert_falla_sin_salida(caso, ValueError, "fuera de la base")

    # --- Salida ------------------------------------------------------------------
    def test_salida_previa_no_se_sobrescribe(self):
        caso = Caso(self.raiz).escribir()
        caso.salida.mkdir()
        testigo = caso.salida / "notas.txt"
        testigo.write_text("previo", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            caso.generar()
        self.assertEqual(testigo.read_text(encoding="utf-8"), "previo")
        self.assertEqual([p.name for p in caso.salida.iterdir()], ["notas.txt"])

    def test_salida_dentro_de_entradas_falla(self):
        caso = Caso(self.raiz).escribir()
        for salida in (caso.dataset / "revision", caso.experimento / "revision"):
            with self.subTest(salida=salida), self.assertRaises(ValueError):
                generar_revision(caso.dataset, caso.experimento, salida)
            self.assertFalse(salida.exists())

    def test_no_modifica_entradas(self):
        caso = Caso(self.raiz).escribir()
        antes = {p: p.read_bytes() for p in self.raiz.rglob("*") if p.is_file()}
        caso.generar()
        despues = {p: p.read_bytes() for p in self.raiz.rglob("*")
                   if p.is_file() and caso.salida not in p.parents}
        self.assertEqual(antes, despues)

    # --- HTML ----------------------------------------------------------------------
    def test_html_escapa_valores_y_usa_rutas_relativas_locales(self):
        validacion = [list(v) for v in VALIDACION]
        validacion[1][0] = 'v<b>"x\'&.mp4'
        caso = Caso(self.raiz, [tuple(v) for v in validacion])
        caso.manifiesto[3]["imagen"] = 'video_<img src=x onerror=alert(1)>.jpg'
        caso.manifiesto[3]["origen"] = '<script>alert(1)</script>.jpg'
        caso.manifiesto[3]["recorte"] = "crops/validacion/bueno/a & b#1%'(x) ñ.jpg"
        caso.predicciones[1]["imagen"] = caso.manifiesto[3]["imagen"]
        caso.geometria[3]["imagen"] = caso.manifiesto[3]["imagen"]
        caso.escribir()
        caso.generar()
        html = (caso.salida / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("<b>", html)
        self.assertNotIn("<script", html.lower())
        self.assertNotIn("<img src=x", html)
        self.assertIn("v&lt;b&gt;&quot;x&#x27;&amp;.mp4", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;.jpg", html)
        esperado = "../dataset/crops/validacion/bueno/a%20%26%20b%231%25%27%28x%29%20%C3%B1.jpg"
        self.assertIn(f'src="{esperado}"', html)
        self.assertIn(f'href="{esperado}"', html)
        for prohibido in ("http:", "https:", "data:", "javascript:", "file:", "//", "@import", "base64"):
            cuerpo = html.split("Content-Security-Policy", 1)[1].split(">", 1)[1]
            self.assertNotIn(prohibido, cuerpo.lower(), prohibido)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn(str(self.raiz), html)
        self.assertIn("Experimento: experimento.", html)
        errores = leer_csv(caso.salida / "errores.csv")
        self.assertEqual(errores[0]["video"], 'v<b>"x\'&.mp4')

    def test_csv_neutraliza_formulas(self):
        caso = Caso(self.raiz)
        caso.manifiesto[3]["origen"] = "=HYPERLINK(1)"
        caso.escribir()
        caso.generar()
        errores = leer_csv(caso.salida / "errores.csv")
        self.assertEqual(errores[0]["origen"], "'=HYPERLINK(1)")

    def test_html_indica_revision_pendiente_sin_correcciones(self):
        caso = Caso(self.raiz).escribir()
        caso.generar()
        html = (caso.salida / "index.html").read_text(encoding="utf-8")
        self.assertIn("pendiente", html.lower())
        self.assertNotIn("corregid", html.lower())
        self.assertNotIn("<script", html.lower())
        self.assertNotIn("<form", html.lower())


if __name__ == "__main__":
    unittest.main()
