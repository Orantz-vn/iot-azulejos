import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from entrenamiento.dataset.entrenar_clasificador import (
    cargar_manifiesto, crear_modelo, entrenar, metricas_por_origen, ruta_pesos_cache,
)

MODULO = "entrenamiento.dataset.entrenar_clasificador"


class PruebasEvaluacionMixta(unittest.TestCase):
    def test_anotaciones_externas_v3_se_rechazan_antes_de_pesos_modelo_epocas_y_salida(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            dataset = base / "dataset"
            dataset.mkdir()
            filas = [
                dict(recorte=f"{particion}_{clase}.jpg", clase=clase,
                     video=particion, particion=particion)
                for particion in ("train", "validacion")
                for clase in ("bueno", "defectuoso")
            ]
            for fila in filas:
                (dataset / fila["recorte"]).touch()
            with (dataset / "manifiesto.csv").open("w", newline="", encoding="utf-8") as f:
                escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
                escritor.writeheader()
                escritor.writerows(filas)
            # El manifiesto histórico es válido; no hay anotaciones embebidas.
            cargar_manifiesto(dataset / "manifiesto.csv", dataset)
            self.assertFalse((dataset / "anotaciones").exists())
            externas = base / "externas"
            externas.mkdir()
            (externas / "imagen.json").write_text(json.dumps({
                "version": 3, "imagen": "imagen.jpg", "alto": 10, "ancho": 10,
                "estado": "pendiente", "objetos": [], "exhaustividad_confirmada": False,
            }), encoding="utf-8")
            salida = base / "salida"
            with patch(f"{MODULO}.ruta_pesos_cache") as pesos, patch(
                f"{MODULO}.crear_modelo", side_effect=AssertionError("modelo construido")
            ) as crear, patch(f"{MODULO}.entrenar_epoca") as epoca, patch(
                f"{MODULO}.torch.load"
            ) as cargar_pesos:
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    entrenar(dataset, externas, salida, sin_red=True)
            pesos.assert_not_called()
            cargar_pesos.assert_not_called()
            crear.assert_not_called()
            epoca.assert_not_called()
            self.assertFalse(salida.exists())

    def test_salida_previa_se_rechaza_antes_de_cargar_datos_o_pesos(self):
        with tempfile.TemporaryDirectory() as temporal:
            salida = Path(temporal)
            testigo = salida / "metricas.json"
            testigo.write_text("previo", encoding="utf-8")
            with patch(f"{MODULO}.cargar_manifiesto") as cargar, patch(
                f"{MODULO}.crear_modelo"
            ) as crear:
                with self.assertRaises(FileExistsError):
                    entrenar(salida / "dataset", salida / "anotaciones", salida, sin_red=True)
            cargar.assert_not_called()
            crear.assert_not_called()
            self.assertEqual(testigo.read_text(encoding="utf-8"), "previo")

    def test_sin_red_pesos_ausentes_no_crea_salida_ni_descarga(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            salida = base / "salida"
            with patch("torch.hub.get_dir", return_value=str(base / "cache")), patch(
                "torch.hub.download_url_to_file", side_effect=AssertionError("red")
            ) as descargar, patch(f"{MODULO}.mobilenet_v3_small") as construir:
                with self.assertRaisesRegex(FileNotFoundError, "--sin-red"):
                    entrenar(base / "dataset", base / "anotaciones", salida, sin_red=True)
                with self.assertRaises(FileNotFoundError):
                    crear_modelo(sin_red=True)
            descargar.assert_not_called()
            construir.assert_not_called()
            self.assertFalse(salida.exists())

    def test_sin_red_carga_segura_estricta_y_constructor_sin_pesos(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            cache = base / "checkpoints"
            cache.mkdir()
            pesos = cache / "mobilenet_v3_small-047dcff4.pth"
            pesos.touch()
            estado = {"peso_sintetico": 1}
            modelo = Mock()
            with patch("torch.hub.get_dir", return_value=str(base)), patch(
                f"{MODULO}.torch.load", return_value=estado
            ) as cargar, patch(
                f"{MODULO}.mobilenet_v3_small", return_value=modelo
            ) as construir, patch(
                "torch.hub.download_url_to_file", side_effect=AssertionError("red")
            ) as descargar:
                self.assertEqual(ruta_pesos_cache(), pesos)
                self.assertIs(crear_modelo(sin_red=True), modelo)
            cargar.assert_called_once_with(pesos, map_location="cpu", weights_only=True)
            construir.assert_called_once_with(weights=None)
            modelo.load_state_dict.assert_called_once_with(estado, strict=True)
            descargar.assert_not_called()

    def test_pesos_invalidos_no_permiten_alternativa_aleatoria(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            with patch(f"{MODULO}.ruta_pesos_cache", return_value=base / "invalido"), patch(
                f"{MODULO}.torch.load", side_effect=ValueError("pesos inválidos")
            ), patch(f"{MODULO}.mobilenet_v3_small") as construir:
                with self.assertRaisesRegex(ValueError, "pesos inválidos"):
                    crear_modelo(sin_red=True)
            construir.assert_not_called()

    def test_estado_incompatible_falla_antes_de_crear_salida_o_entrenar(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            salida = base / "salida"
            filas = [{"clase": clase} for clase in ("bueno", "defectuoso")]
            modelo = Mock()
            modelo.load_state_dict.side_effect = RuntimeError("estado incompatible")
            with patch(f"{MODULO}.cargar_manifiesto", return_value=(filas, filas, [])), patch(
                f"{MODULO}.ruta_pesos_cache", return_value=base / "pesos"
            ), patch(f"{MODULO}.torch.load", return_value={}), patch(
                f"{MODULO}.mobilenet_v3_small", return_value=modelo
            ), patch(f"{MODULO}.entrenar_epoca") as epoca:
                with self.assertRaisesRegex(RuntimeError, "estado incompatible"):
                    entrenar(base / "dataset", base / "anotaciones", salida, sin_red=True)
            modelo.load_state_dict.assert_called_once_with({}, strict=True)
            epoca.assert_not_called()
            self.assertFalse(salida.exists())

    def test_cli_propaga_sin_red(self):
        with patch("sys.argv", ["entrenar", "--sin-red"]), patch(
            f"{MODULO}.entrenar"
        ) as ejecutar:
            from entrenamiento.dataset.entrenar_clasificador import main
            main()
        self.assertTrue(ejecutar.call_args.kwargs["sin_red"])

    def test_metricas_separan_fotos_y_video(self):
        resultado = metricas_por_origen(
            [{"tipo_origen": "foto"}, {"tipo_origen": "video"},
             {"tipo_origen": "video"}],
            [0, 1, 0],
            [[0.8, 0.2], [0.2, 0.8], [0.1, 0.9]],
        )
        self.assertEqual(resultado["foto"]["total"], 1)
        self.assertEqual(resultado["video"]["total"], 2)
        self.assertEqual(resultado["video"]["por_clase"]["defectuoso"]["recall"], 1)
        self.assertEqual(resultado["video"]["falsas_alarmas_bueno_predicho_defectuoso"], 1)

    def test_grupo_original_no_puede_cruzar_particiones(self):
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            filas = [
                dict(recorte=f"{particion}_{clase}.jpg", clase=clase,
                     video="fotos:sesion_comun", particion=particion)
                for particion in ("train", "validacion")
                for clase in ("bueno", "defectuoso")
            ]
            for fila in filas:
                (base / fila["recorte"]).touch()
            ruta = base / "manifiesto.csv"
            with ruta.open("w", newline="", encoding="utf-8") as archivo:
                escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
                escritor.writeheader()
                escritor.writerows(filas)
            with self.assertRaisesRegex(ValueError, "train y validacion"):
                cargar_manifiesto(ruta, base)


if __name__ == "__main__":
    unittest.main()
