"""Pruebas exclusivamente sintéticas; nunca cargan pesos ni dataset industrial."""
import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image

from entrenamiento.dataset import entrenar_clasificador as e


class ModeloPequeno(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)),
            nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)),
        )
        self.classifier = nn.Linear(3, 2)

    def forward(self, x):
        return self.classifier(self.features(x))


class Variantes(unittest.TestCase):
    def test_politica_bn_baseline_historica_y_variantes_sin_entrenar(self):
        for balance, ajuste in [(False, False), (True, False), (True, True)]:
            with self.subTest(balance=balance, ajuste=ajuste):
                modelo = ModeloPequeno()
                e.configurar_entrenamiento(modelo, ajuste, 1e-3, 1e-5)
                politica = e.politica_batchnorm(balance)
                self.assertEqual(politica["congelar_bn_features"], balance)
                self.assertEqual(
                    politica["advertencia_comparacion_historica"] is not None, balance
                )
                self.assertIn("fijos" if balance else "historica", politica["batchnorm_features"])
                parametros = {n: p.clone() for n, p in modelo.named_parameters()}
                # Dos reactivaciones tras eval: como al volver de validación.
                for _ in range(2):
                    modelo.eval()
                    previo = {n: b.clone() for n, b in modelo.named_buffers()}
                    if balance:
                        e.modo_entrenamiento(
                            modelo, congelar_bn_features=politica["congelar_bn_features"]
                        )
                    else:
                        e.modo_entrenamiento(modelo)  # API sin flags histórica.
                    self.assertTrue(modelo.classifier.training)
                    for modulo in modelo.features.modules():
                        if isinstance(modulo, nn.BatchNorm1d):
                            self.assertEqual(modulo.training, not balance)
                    # Solo forward sintético: sin backward, optimizador ni entrenamiento.
                    with torch.no_grad():
                        modelo(torch.arange(24, dtype=torch.float32).reshape(8, 3) + 10)
                    for nombre, valor in modelo.named_buffers():
                        self.assertEqual(torch.equal(previo[nombre], valor), balance, nombre)
                for nombre, parametro in modelo.named_parameters():
                    self.assertTrue(torch.equal(parametros[nombre], parametro), nombre)

    def test_cli_baseline_y_variantes(self):
        for flags, balance, ajuste in [
            ([], False, False),
            (["--equilibrar-origen", "--cpu"], True, False),
            (["--equilibrar-origen", "--ajustar-ultimo-bloque", "--cpu"], True, True),
        ]:
            with self.subTest(flags=flags), patch("sys.argv", ["entrenar", *flags]), patch.object(e, "entrenar") as ejecutar:
                e.main()
            self.assertEqual(ejecutar.call_args.kwargs["equilibrar_origen"], balance)
            self.assertEqual(ejecutar.call_args.kwargs["ajustar_ultimo_bloque"], ajuste)
            self.assertEqual(ejecutar.call_args.args[3:5], (12, 16))

    def test_balance_train_y_loss_combinada(self):
        train = [{"tipo_origen": o, "clase": c} for o, c in [
            ("foto", "bueno"), ("foto", "bueno"), ("foto", "defectuoso"),
            ("video", "defectuoso"),
        ]]
        pesos = e.pesos_por_origen(train)
        self.assertEqual(pesos, {"foto": 4 / 6, "video": 2})
        self.assertAlmostEqual(3 * pesos["foto"], pesos["video"])
        clases = torch.tensor([2 / 3, 2.])
        criterio = e.PerdidaPorOrigen(clases)
        logits = torch.tensor([[2., 0.], [0., 1.]])
        etiquetas = torch.tensor([0, 1])
        origen = torch.tensor([pesos["foto"], pesos["video"]])
        esperado = (nn.functional.cross_entropy(logits, etiquetas, weight=clases, reduction="none") * origen).mean()
        self.assertTrue(torch.equal(criterio(logits, etiquetas, origen), esperado))
        with tempfile.TemporaryDirectory() as tmp:
            ds = e.DatasetImagenes(Path(tmp), train, True, pesos_origen=pesos)
            val = e.DatasetImagenes(Path(tmp), train, False)
            self.assertIs(ds.pesos_origen, pesos)
            self.assertIsNone(val.pesos_origen)
        for filas in (train[:3], [{"tipo_origen": "otro"}], [{"clase": "bueno"}]):
            with self.assertRaises(ValueError):
                e.pesos_por_origen(filas)

    def test_pipeline_sintetico_solo_train_balanceado_y_config_real(self):
        class ModeloImagen(ModeloPequeno):
            def __init__(self):
                super().__init__()
                self.classifier = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 2))

            def forward(self, x):
                return super().forward(x.mean(dim=(2, 3)))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset = base / "dataset"
            dataset.mkdir()
            filas = []
            # VALIDACION tiene otro reparto: nunca interviene en los pesos.
            for particion, origenes in [
                ("train", ["foto", "foto", "foto", "video"]),
                ("validacion", ["video", "video"]),
            ]:
                for i, origen in enumerate(origenes):
                    nombre = f"{particion}_{i}.png"
                    Image.new("RGB", (4, 4), (i * 40, 100, 150)).save(dataset / nombre)
                    filas.append(dict(recorte=nombre, imagen=nombre, video=particion,
                                      clase=e.CLASES[i % 2], particion=particion,
                                      tipo_origen=origen, objeto="0"))
            with (dataset / "manifiesto.csv").open("w", newline="", encoding="utf-8") as f:
                escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
                escritor.writeheader()
                escritor.writerows(filas)
            for balance, ajuste in [(False, False), (True, False), (True, True)]:
                salida = base / f"salida_{balance}_{ajuste}"
                with patch.object(e, "crear_modelo", side_effect=lambda *a: ModeloImagen()), patch.object(
                    e, "ruta_pesos_cache"
                ), patch.object(e, "analizar_geometria", return_value={"resumen": {}}), patch(
                    "torch.hub.download_url_to_file", side_effect=AssertionError("red")
                ), patch("torch.cuda.is_available", return_value=True), patch.object(
                    e, "entrenar_epoca", return_value=0.
                ) as epoca_simulada:
                    e.entrenar(dataset, base / "anotaciones", salida, epocas=1,
                               tamano_lote=4, sin_red=True, cpu=True,
                               equilibrar_origen=balance, ajustar_ultimo_bloque=ajuste)
                self.assertEqual(epoca_simulada.call_count, 1)
                self.assertEqual(
                    epoca_simulada.call_args.kwargs["congelar_bn_features"], balance
                )
                config = json.loads((salida / "configuracion.json").read_text(encoding="utf-8"))
                self.assertEqual(config["dispositivo"], "cpu")
                for clave, valor in e.politica_batchnorm(balance).items():
                    self.assertEqual(config[clave], valor)
                self.assertEqual(config["pesos_origen_train"], {"foto": 4 / 6, "video": 2} if balance else None)
                self.assertEqual(config["parametros_totales"], sum(p.numel() for p in ModeloImagen().parameters()))
                self.assertGreater(config["parametros_trainables"], 0)
                self.assertEqual(len(config["grupos_optimizador"]), 2 if ajuste else 1)
                informe = json.loads((salida / "metricas.json").read_text(encoding="utf-8"))
                self.assertEqual(informe["por_origen"]["foto"]["estado"], "sin_muestras")
                self.assertEqual(informe["por_video"]["validacion"]["total"], 2)
                self.assertIsNone(informe["prueba"])
                self.assertTrue((salida / "predicciones_validacion_detalladas.csv").is_file())
                with self.assertRaises(FileExistsError):
                    e.entrenar(dataset, base / "anotaciones", salida)

    def test_freeze_bn_gradientes_y_actualizacion_real(self):
        for ajuste in (False, True):
            with self.subTest(ajuste=ajuste):
                e.fijar_semilla(42)
                modelo = ModeloPequeno()
                grupos = e.configurar_entrenamiento(modelo, ajuste, 1e-3, 1e-5)
                previo = {k: v.clone() for k, v in modelo.state_dict().items()}
                opt = torch.optim.SGD(grupos)
                lotes = DataLoader(TensorDataset(torch.randn(8, 3), torch.tensor([0, 1] * 4)), batch_size=8)
                e.entrenar_epoca(modelo, lotes, opt, nn.CrossEntropyLoss(), torch.device("cpu"),
                                congelar_bn_features=True)
                for nombre, p in modelo.named_parameters():
                    activo = nombre.startswith("classifier.") or (ajuste and nombre.startswith("features.1."))
                    self.assertEqual(p.requires_grad, activo, nombre)
                    self.assertEqual(p.grad is not None, activo, nombre)
                    if not activo:
                        self.assertTrue(torch.equal(previo[nombre], p), nombre)
                self.assertFalse(torch.equal(previo["classifier.weight"], modelo.classifier.weight))
                self.assertEqual(not torch.equal(previo["features.1.0.weight"], modelo.features[1][0].weight), ajuste)
                for nombre, valor in modelo.named_buffers():
                    self.assertTrue(torch.equal(previo[nombre], valor), nombre)
                self.assertEqual([g["lr"] for g in opt.param_groups], [1e-3, 1e-5] if ajuste else [1e-3])

    def test_mobilenet_real_sin_pesos_ni_red(self):
        hilos = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for ajuste in (False, True):
                with self.subTest(ajuste=ajuste):
                    e.fijar_semilla(42)
                    modelo = e.mobilenet_v3_small(weights=None)
                    modelo.classifier[-1] = nn.Linear(modelo.classifier[-1].in_features, 2)
                    grupos = e.configurar_entrenamiento(modelo, ajuste, 1e-3, 1e-5)
                    anterior = {n: p.clone() for n, p in modelo.state_dict().items()}
                    lote = DataLoader(TensorDataset(torch.randn(2, 3, 32, 32), torch.tensor([0, 1])), batch_size=2)
                    e.entrenar_epoca(modelo, lote, torch.optim.AdamW(grupos),
                                    nn.CrossEntropyLoss(), torch.device("cpu"),
                                    congelar_bn_features=True)
                    ultimo = f"features.{len(modelo.features) - 1}."
                    for nombre, p in modelo.named_parameters():
                        activo = nombre.startswith("classifier.") or (ajuste and nombre.startswith(ultimo))
                        self.assertEqual(p.grad is not None, activo, nombre)
                        if not activo:
                            self.assertTrue(torch.equal(anterior[nombre], p), nombre)
                    self.assertTrue(any(
                        not torch.equal(anterior[n], p)
                        for n, p in modelo.named_parameters() if n.startswith("classifier.")
                    ))
                    self.assertEqual(any(
                        not torch.equal(anterior[n], p)
                        for n, p in modelo.named_parameters() if n.startswith(ultimo)
                    ), ajuste)
                    for n, b in modelo.named_buffers():
                        self.assertTrue(torch.equal(anterior[n], b), n)
        finally:
            torch.set_num_threads(hilos)

    def test_predicciones_compatibles_y_trazables(self):
        filas = [dict(imagen="misma.jpg", video="v.avi", objeto=str(i),
                      recorte=f"train/recorte_{i}.jpg", particion="validacion", tipo_origen="video") for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "predicciones.csv"
            e.guardar_predicciones(ruta, filas, [0, 1], [[.8, .2], [.1, .9]])
            with ruta.open(encoding="utf-8", newline="") as f:
                self.assertEqual(csv.DictReader(f).fieldnames, ["imagen", "video", "clase_real", "clase_predicha", "prob_bueno", "prob_defectuoso"])
            with ruta.with_stem("predicciones_detalladas").open(encoding="utf-8", newline="") as f:
                registros = list(csv.DictReader(f))
            self.assertNotEqual(registros[0]["id_muestra"], registros[1]["id_muestra"])
            self.assertEqual([r["recorte"] for r in registros], [r["recorte"] for r in filas])
            self.assertEqual([r["objeto"] for r in registros], ["0", "1"])
            with self.assertRaises(ValueError):
                e.guardar_predicciones(Path(tmp) / "mal.csv", filas, [0], [[.8, .2]])

    def test_ausencias_no_son_exito(self):
        resultado = e.metricas_por_origen([{"tipo_origen": "video"}], [0], [[.9, .1]])
        self.assertEqual(resultado["foto"]["estado"], "sin_muestras")
        self.assertIsNone(resultado["foto"]["accuracy"])
        self.assertIsNone(resultado["video"]["por_clase"]["defectuoso"]["recall"])
        self.assertEqual(e.metricas([], [])["estado"], "sin_muestras")
        self.assertEqual(e.metricas_por_video([{"video": "v"}], [0], [[.9, .1]])["v"]["total"], 1)

    def test_semilla_reproducible(self):
        def tomar():
            return random.random(), np.random.rand(), torch.rand(3)
        e.fijar_semilla(42)
        a = tomar()
        e.fijar_semilla(42)
        b = tomar()
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_flags_invalidos_antes_de_io(self):
        casos = [
            {"ajustar_ultimo_bloque": True},
            {"lr_head": 0}, {"lr_bloque": float("nan")}, {"lr_head": float("inf")},
            {"equilibrar_origen": True, "ajustar_ultimo_bloque": True, "lr_bloque": .01},
            {"epocas": 0}, {"tamano_lote": 0}, {"semilla": -1},
        ]
        for caso in casos:
            with self.subTest(caso=caso), patch.object(e, "cargar_manifiesto") as cargar:
                with self.assertRaises(ValueError):
                    e.entrenar(Path("no"), Path("no"), Path("no"), **caso)
                cargar.assert_not_called()

    def test_rutas_metadatos_rechazadas(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ruta = base / "manifiesto.csv"
            ruta.write_text("recorte,imagen,video,particion,clase,objeto\nx.jpg,../fuera.jpg,v,train,bueno,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                e.cargar_manifiesto(ruta, base)
            with self.assertRaises(ValueError):
                e.cargar_anotaciones(Path("//servidor/privado"))


if __name__ == "__main__":
    unittest.main()
