"""Entrena MobileNetV3 Small, evalúa SAM y admite prueba reservada por vídeo.

Uso desde la raíz del proyecto con el entorno .venv-sam:
    python -m entrenamiento.dataset.entrenar_clasificador
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import ColorJitter, Compose, Normalize, RandomHorizontalFlip, ToTensor

from .rutas_seguras import ruta_contenida, ruta_local, ruta_relativa, salida_nueva_local
from .anotaciones import rechazar_clasificacion, rechazar_filas_clasificacion

CLASES = ("bueno", "defectuoso")
INDICE_CLASE = {clase: indice for indice, clase in enumerate(CLASES)}
SEMILLA = 42
EPOCAS = 12
TAMANO_LOTE = 16


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def pesos_por_origen(train: list[dict[str, str]]) -> dict[str, float]:
    """Solo TRAIN: cada origen suma N/2 antes de multiplicar pesos de clase."""
    cuenta = Counter(fila.get("tipo_origen", "") for fila in train)
    if set(cuenta) != {"foto", "video"}:
        raise ValueError("El equilibrio requiere foto y video explícitos en TRAIN.")
    return {origen: len(train) / (2 * cuenta[origen]) for origen in sorted(cuenta)}


class PerdidaPorOrigen(nn.Module):
    def __init__(self, pesos_clase: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pesos_clase", pesos_clase)

    def forward(
        self, logits: torch.Tensor, etiquetas: torch.Tensor, pesos_origen: torch.Tensor
    ) -> torch.Tensor:
        individual = nn.functional.cross_entropy(
            logits, etiquetas, weight=self.pesos_clase, reduction="none"
        )
        return (individual * pesos_origen).mean()


def configurar_entrenamiento(
    modelo: nn.Module, ajustar_ultimo_bloque: bool, lr_head: float, lr_bloque: float
) -> list[dict[str, Any]]:
    for parametro in modelo.features.parameters():
        parametro.requires_grad = False
    for parametro in modelo.classifier.parameters():
        parametro.requires_grad = True
    grupos = [{"params": list(modelo.classifier.parameters()), "lr": lr_head, "nombre": "head"}]
    if ajustar_ultimo_bloque:
        for parametro in modelo.features[-1].parameters():
            parametro.requires_grad = True
        grupos.append({
            "params": list(modelo.features[-1].parameters()),
            "lr": lr_bloque, "nombre": "features_ultimo_bloque",
        })
    return grupos


def politica_batchnorm(equilibrar_origen: bool) -> dict[str, Any]:
    """El fix es opt-in con A/B; no altera la referencia sin flags."""
    return {
        "congelar_bn_features": equilibrar_origen,
        "batchnorm_features": (
            "eval siempre; running_mean/var y num_batches_tracked fijos"
            if equilibrar_origen else
            "historica: modelo.train(); running_mean/var y num_batches_tracked mutables"
        ),
        "advertencia_comparacion_historica": (
            "A/B cambian también la política BN frente a la baseline histórica; "
            "NO es una comparación causal aislada del balance."
            if equilibrar_origen else None
        ),
    }


def modo_entrenamiento(modelo: nn.Module, *, congelar_bn_features: bool = False) -> None:
    modelo.train()
    if not congelar_bn_features:
        return
    # train() reactiva BN aunque requires_grad=False. Los bloques fijos quedan
    # en eval; el último bloque opcional permite gradientes, nunca running stats.
    for bloque in modelo.features:
        if not any(p.requires_grad for p in bloque.parameters()):
            bloque.eval()
    for modulo in modelo.features.modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
            modulo.eval()


def ruta_pesos_cache() -> Path:
    pesos = MobileNet_V3_Small_Weights.DEFAULT
    nombre = Path(urlparse(pesos.url).path).name
    ruta = ruta_local(Path(torch.hub.get_dir()) / "checkpoints" / nombre)
    if not ruta.is_file():
        raise FileNotFoundError(f"--sin-red requiere pesos preentrenados en caché local: {ruta}")
    return ruta


def crear_modelo(sin_red: bool = False) -> nn.Module:
    if not sin_red:
        return mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    ruta = ruta_pesos_cache()
    estado = torch.load(ruta, map_location="cpu", weights_only=True)
    modelo = mobilenet_v3_small(weights=None)
    modelo.load_state_dict(estado, strict=True)
    return modelo


def cargar_manifiesto(
    ruta: Path, base: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    base = ruta_local(base)
    rechazar_clasificacion(base)
    ruta = ruta_contenida(base, ruta_local(ruta).relative_to(base))
    with ruta.open(encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    rechazar_filas_clasificacion(filas)
    for fila in filas:
        for campo in ("recorte", "imagen"):
            if campo in fila:
                ruta_contenida(base, ruta_relativa(fila[campo], campo))
        if "objeto" in fila and int(fila["objeto"]) < 0:
            raise ValueError("Índice de objeto negativo.")

    train = [fila for fila in filas if fila["particion"] == "train"]
    validacion = [fila for fila in filas if fila["particion"] == "validacion"]
    prueba = [fila for fila in filas if fila["particion"] == "prueba"]
    if not train or not validacion:
        raise ValueError("El manifiesto debe incluir particiones train y validacion.")
    if any(fila["particion"] not in {"train", "validacion", "prueba"} for fila in filas):
        raise ValueError("El manifiesto contiene una partición desconocida.")

    videos_por_particion = {
        "train": {fila["video"] for fila in train},
        "validacion": {fila["video"] for fila in validacion},
        "prueba": {fila["video"] for fila in prueba},
    }
    nombres = tuple(videos_por_particion)
    for indice, primera in enumerate(nombres):
        for segunda in nombres[indice + 1:]:
            if videos_por_particion[primera] & videos_por_particion[segunda]:
                raise ValueError(f"Hay vídeos compartidos entre {primera} y {segunda}.")

    for particion, grupo in (("train", train), ("validacion", validacion)):
        presentes = {fila["clase"] for fila in grupo}
        if presentes != set(CLASES):
            raise ValueError(f"{particion} debe contener ambas clases; contiene {presentes}.")
    if prueba:
        presentes = {fila["clase"] for fila in prueba}
        if presentes != set(CLASES):
            raise ValueError(f"prueba debe contener ambas clases; contiene {presentes}.")

    for fila in filas:
        if not ruta_contenida(base, ruta_relativa(fila["recorte"], "recorte")).is_file():
            raise FileNotFoundError(f"Falta el recorte: {fila['recorte']}")

    return train, validacion, prueba


def crear_transformacion(aumentar: bool) -> Compose:
    transformaciones: list[Any] = []
    if aumentar:
        transformaciones.extend(
            [
                RandomHorizontalFlip(p=0.5),
                ColorJitter(brightness=0.12, contrast=0.12),
            ]
        )
    transformaciones.extend(
        [
            ToTensor(),
            Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return Compose(transformaciones)


class DatasetImagenes(Dataset):
    def __init__(
        self, base: Path, filas: list[dict[str, str]], aumentar: bool,
        pesos_origen: dict[str, float] | None = None,
    ) -> None:
        self.base = base
        self.filas = filas
        self.transformacion = crear_transformacion(aumentar)
        self.pesos_origen = pesos_origen

    def __len__(self) -> int:
        return len(self.filas)

    def __getitem__(self, indice: int):
        fila = self.filas[indice]
        ruta = ruta_contenida(self.base, ruta_relativa(fila["recorte"], "recorte"))
        with Image.open(ruta) as origen:
            imagen = origen.convert("RGB")
        muestra = self.transformacion(imagen), INDICE_CLASE[fila["clase"]]
        if self.pesos_origen is not None:
            return *muestra, self.pesos_origen[fila["tipo_origen"]]
        return muestra


def entrenar_epoca(
    modelo: nn.Module,
    lotes: DataLoader[tuple[torch.Tensor, int]],
    optimizador: torch.optim.Optimizer,
    criterio: nn.Module,
    dispositivo: torch.device,
    *,
    congelar_bn_features: bool = False,
) -> float:
    modo_entrenamiento(modelo, congelar_bn_features=congelar_bn_features)
    perdida_total = 0.0
    muestras = 0
    for lote in lotes:
        imagenes, etiquetas = lote[:2]
        imagenes = imagenes.to(dispositivo)
        etiquetas = etiquetas.to(dispositivo)
        optimizador.zero_grad(set_to_none=True)
        logits = modelo(imagenes)
        perdida = (
            criterio(logits, etiquetas, lote[2].to(dispositivo, dtype=logits.dtype))
            if len(lote) == 3 else criterio(logits, etiquetas)
        )
        perdida.backward()
        optimizador.step()
        perdida_total += perdida.item() * etiquetas.size(0)
        muestras += etiquetas.size(0)
    return perdida_total / muestras


def predecir(
    modelo: nn.Module,
    lotes: DataLoader[tuple[torch.Tensor, int]],
    dispositivo: torch.device,
) -> tuple[list[int], list[list[float]]]:
    modelo.eval()
    reales: list[int] = []
    probabilidades: list[list[float]] = []
    with torch.inference_mode():
        for imagenes, etiquetas in lotes:
            logits = modelo(imagenes.to(dispositivo))
            probabilidades.extend(torch.softmax(logits, dim=1).cpu().tolist())
            reales.extend(etiquetas.tolist())
    return reales, probabilidades


def metricas(reales: list[int], probabilidades: list[list[float]]) -> dict[str, Any]:
    if len(reales) != len(probabilidades):
        raise ValueError("Número de etiquetas y probabilidades distinto.")
    if not reales:
        return {"estado": "sin_muestras", "total": 0, "accuracy": None, "macro_f1": None}
    predichas = [int(np.argmax(probabilidad)) for probabilidad in probabilidades]
    matriz = [[0 for _ in CLASES] for _ in CLASES]
    for real, predicha in zip(reales, predichas):
        matriz[real][predicha] += 1

    por_clase: dict[str, dict[str, float | int | None]] = {}
    f1s = []
    for indice, clase in enumerate(CLASES):
        verdaderos = matriz[indice][indice]
        falsos_positivos = sum(matriz[real][indice] for real in range(len(CLASES)) if real != indice)
        falsos_negativos = sum(matriz[indice][pred] for pred in range(len(CLASES)) if pred != indice)
        precision = verdaderos / (verdaderos + falsos_positivos) if verdaderos + falsos_positivos else 0.0
        soporte = verdaderos + falsos_negativos
        recall = verdaderos / soporte if soporte else None
        recall_f1 = recall if recall is not None else 0.0
        f1 = 2 * precision * recall_f1 / (precision + recall_f1) if precision + recall_f1 else 0.0
        por_clase[clase] = {
            "precision": precision,
            "recall": recall,
            "f1": f1 if soporte else None,
            "soporte": sum(matriz[indice]),
        }
        f1s.append(f1)

    correctas = sum(matriz[indice][indice] for indice in range(len(CLASES)))
    soportes = [sum(matriz[indice]) for indice in range(len(CLASES))]
    clase_mayoritaria = int(np.argmax(soportes))
    precision_mayoritaria = soportes[clase_mayoritaria] / len(reales)
    f1_mayoritaria = 2 * precision_mayoritaria / (1 + precision_mayoritaria)
    return {
        "estado": "evaluado",
        "clases_ausentes": [CLASES[i] for i, soporte in enumerate(soportes) if not soporte],
        "accuracy": correctas / len(reales),
        "macro_f1": sum(f1s) / len(f1s),
        "baseline_mayoritaria": {
            "clase_predicha": CLASES[clase_mayoritaria],
            "accuracy": precision_mayoritaria,
            "macro_f1": f1_mayoritaria / len(CLASES),
        },
        "clases": list(CLASES),
        "matriz_confusion_filas_real_columnas_predicho": matriz,
        "por_clase": por_clase,
        "falsas_alarmas_bueno_predicho_defectuoso": matriz[0][1],
        "falsos_negativos_defectuoso_predicho_bueno": matriz[1][0],
        "total": len(reales),
    }


def guardar_predicciones(
    ruta: Path,
    filas: list[dict[str, str]],
    reales: list[int],
    probabilidades: list[list[float]],
) -> None:
    if len(filas) != len(reales) or len(filas) != len(probabilidades):
        raise ValueError("Predicciones y muestras deben tener la misma longitud.")
    # Validar antes de escribir; no usar imagen como ID (puede contener objetos).
    ids = []
    for fila in filas:
        for campo in ("imagen", "recorte"):
            ruta_relativa(fila[campo], campo)
        objeto = int(fila["objeto"])
        if objeto < 0:
            raise ValueError("Índice de objeto negativo.")
        ids.append(json.dumps(
            [fila["particion"], fila["video"], fila["imagen"], objeto, fila["recorte"]],
            ensure_ascii=False, separators=(",", ":"),
        ))
    if len(set(ids)) != len(ids):
        raise ValueError("Identificadores de muestra duplicados.")
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        columnas = ["imagen", "video", "clase_real", "clase_predicha", "prob_bueno", "prob_defectuoso"]
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        for fila, real, probabilidades_fila in zip(filas, reales, probabilidades):
            escritor.writerow(
                {
                    "imagen": fila["imagen"],
                    "video": fila["video"],
                    "clase_real": CLASES[real],
                    "clase_predicha": CLASES[int(np.argmax(probabilidades_fila))],
                    "prob_bueno": probabilidades_fila[0],
                    "prob_defectuoso": probabilidades_fila[1],
                }
            )
    detallada = ruta.with_stem(ruta.stem + "_detalladas")
    with detallada.open("w", newline="", encoding="utf-8") as archivo:
        columnas = ["id_muestra", "particion", "tipo_origen", "video", "imagen",
                    "objeto", "recorte", "clase_real", "clase_predicha",
                    "prob_bueno", "prob_defectuoso"]
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        for fila, identidad, real, probs in zip(filas, ids, reales, probabilidades):
            escritor.writerow({
                **{c: fila.get(c, "") for c in columnas[:7]},
                "id_muestra": identidad, "clase_real": CLASES[real],
                "clase_predicha": CLASES[int(np.argmax(probs))],
                "prob_bueno": probs[0], "prob_defectuoso": probs[1],
            })


def metricas_por_origen(
    filas: list[dict[str, str]], reales: list[int], probabilidades: list[list[float]]
) -> dict[str, Any]:
    resultados = {}
    for origen in sorted({"foto", "video"} | {fila.get("tipo_origen", "desconocido") for fila in filas}):
        indices = [i for i, fila in enumerate(filas) if fila.get("tipo_origen", "desconocido") == origen]
        resultados[origen] = metricas(
            [reales[i] for i in indices], [probabilidades[i] for i in indices]
        )
    return resultados


def metricas_por_video(
    filas: list[dict[str, str]], reales: list[int], probabilidades: list[list[float]]
) -> dict[str, Any]:
    resultados = {}
    for video in sorted({fila["video"] for fila in filas}):
        indices = [i for i, fila in enumerate(filas) if fila["video"] == video]
        resultados[video] = metricas(
            [reales[i] for i in indices], [probabilidades[i] for i in indices]
        )
    return resultados


def cargar_anotaciones(directorio: Path) -> dict[str, dict[str, Any]]:
    directorio = ruta_local(directorio)
    rechazar_clasificacion(directorio)
    return {
        ruta.stem: json.loads(ruta_contenida(directorio, ruta.relative_to(directorio)).read_text(encoding="utf-8"))
        for ruta in directorio.glob("*.json")
    }


def analizar_geometria(
    filas: list[dict[str, str]],
    anotaciones_dir: Path,
    salida: Path,
) -> dict[str, Any]:
    anotaciones = cargar_anotaciones(anotaciones_dir)
    registros: list[dict[str, str | int | float]] = []
    resumen: dict[str, dict[str, dict[str, float | int]]] = defaultdict(dict)

    for fila in filas:
        imagen = ruta_relativa(fila["imagen"], "imagen")
        datos = anotaciones.get(imagen.stem)
        if datos is None:
            raise FileNotFoundError(f"Falta la anotación de {fila['imagen']}")
        indice = int(fila["objeto"])
        objetos = datos.get("objetos", [])
        if indice < 0 or indice >= len(objetos):
            raise ValueError(f"Índice de objeto fuera de rango: {fila['imagen']} #{indice}")
        objeto = objetos[indice]
        if objeto.get("clase") != fila["clase"]:
            raise ValueError(f"Clase distinta entre manifiesto y anotación: {fila['imagen']} #{indice}")

        xmin, ymin, xmax, ymax = (int(objeto[campo]) for campo in ("xmin", "ymin", "xmax", "ymax"))
        ancho, alto = xmax - xmin, ymax - ymin
        poligono = np.asarray(objeto["poligono"], dtype=np.float64)
        if poligono.ndim != 2 or poligono.shape[0] < 3 or poligono.shape[1] != 2:
            raise ValueError(f"Polígono inválido: {fila['imagen']} #{indice}")
        x, y = poligono[:, 0], poligono[:, 1]
        area = abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2
        registro = {
            "imagen": fila["imagen"],
            "video": fila["video"],
            "objeto": indice,
            "clase": fila["clase"],
            "particion": fila["particion"],
            "vertices": int(len(poligono)),
            "relacion_lados": min(ancho, alto) / max(ancho, alto),
            "ocupacion_caja": area / (ancho * alto),
        }
        registros.append(registro)

    grupos: dict[tuple[str, str], list[dict[str, str | int | float]]] = defaultdict(list)
    for registro in registros:
        grupos[(str(registro["particion"]), str(registro["clase"]))].append(registro)

    for (particion, clase), grupo in sorted(grupos.items()):
        resumen[particion][clase] = {
            "muestras": len(grupo),
            "mediana_relacion_lados": median(float(r["relacion_lados"]) for r in grupo),
            "mediana_ocupacion_caja": median(float(r["ocupacion_caja"]) for r in grupo),
            "mediana_vertices": median(int(r["vertices"]) for r in grupo),
        }

    salida.mkdir(parents=True, exist_ok=True)
    with (salida / "geometria.csv").open("w", newline="", encoding="utf-8") as archivo:
        columnas = ["imagen", "video", "objeto", "clase", "particion", "vertices", "relacion_lados", "ocupacion_caja"]
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(registros)

    informe = {
        "resumen": resumen,
        "limitacion": (
            "Los polígonos guardados por SAM se sustituyeron por su envolvente convexa; "
            "estos rasgos no miden concavidades ni irregularidad fina de una rotura."
        ),
    }
    (salida / "geometria_resumen.json").write_text(
        json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return informe


def entrenar(
    dataset: Path,
    anotaciones: Path,
    salida: Path,
    epocas: int = EPOCAS,
    tamano_lote: int = TAMANO_LOTE,
    sin_red: bool = False,
    *,
    equilibrar_origen: bool = False,
    ajustar_ultimo_bloque: bool = False,
    lr_head: float = 1e-3,
    lr_bloque: float = 1e-5,
    semilla: int = SEMILLA,
    cpu: bool = False,
) -> None:
    if epocas < 1 or tamano_lote < 1:
        raise ValueError("Épocas y tamaño de lote deben ser positivos.")
    if not 0 <= semilla < 2**32:
        raise ValueError("Semilla fuera del intervalo [0, 2**32).")
    if not all(math.isfinite(lr) and lr > 0 for lr in (lr_head, lr_bloque)):
        raise ValueError("Los LR deben ser positivos y finitos.")
    if ajustar_ultimo_bloque and (not equilibrar_origen or lr_bloque >= lr_head):
        raise ValueError("El ajuste parcial requiere equilibrio y LR bloque menor que head.")
    salida = salida_nueva_local(salida)
    dataset, anotaciones = ruta_local(dataset), ruta_local(anotaciones)
    for entrada in (dataset, anotaciones):
        if salida == entrada or entrada in salida.parents:
            raise ValueError("La salida no puede estar dentro del dataset/anotaciones.")
    anotaciones_dataset = ruta_contenida(dataset, Path("anotaciones"))
    anotaciones_efectivas = anotaciones_dataset if anotaciones_dataset.is_dir() else anotaciones
    rechazar_clasificacion(anotaciones_efectivas)
    if sin_red:
        ruta_pesos_cache()

    fijar_semilla(semilla)

    train, validacion, prueba = cargar_manifiesto(dataset / "manifiesto.csv", dataset)
    cuenta_train = Counter(fila["clase"] for fila in train)
    pesos_clase = torch.tensor(
        [len(train) / (len(CLASES) * cuenta_train[clase]) for clase in CLASES],
        dtype=torch.float32,
    )
    pesos_origen = pesos_por_origen(train) if equilibrar_origen else None
    generador = torch.Generator().manual_seed(semilla)
    loader_train = DataLoader(
        DatasetImagenes(dataset, train, aumentar=True, pesos_origen=pesos_origen),
        batch_size=tamano_lote,
        shuffle=True,
        num_workers=0,
        generator=generador,
    )
    loader_validacion = DataLoader(
        DatasetImagenes(dataset, validacion, aumentar=False),
        batch_size=tamano_lote,
        shuffle=False,
        num_workers=0,
    )

    dispositivo = torch.device("cuda" if not cpu and torch.cuda.is_available() else "cpu")
    modelo = crear_modelo(sin_red)
    modelo.classifier[-1] = nn.Linear(modelo.classifier[-1].in_features, len(CLASES))
    grupos = configurar_entrenamiento(modelo, ajustar_ultimo_bloque, lr_head, lr_bloque)
    modelo.to(dispositivo)

    criterio = (
        PerdidaPorOrigen(pesos_clase.to(dispositivo))
        if equilibrar_origen else nn.CrossEntropyLoss(weight=pesos_clase.to(dispositivo))
    )
    optimizador = torch.optim.AdamW(
        grupos,
        lr=lr_head,
        weight_decay=1e-4,
    )
    configuracion = {
        "variante": "B" if ajustar_ultimo_bloque else ("A" if equilibrar_origen else "baseline"),
        "parametros_totales": sum(p.numel() for p in modelo.parameters()),
        "parametros_trainables": sum(p.numel() for p in modelo.parameters() if p.requires_grad),
        "nombres_trainables": [n for n, p in modelo.named_parameters() if p.requires_grad],
        "grupos_optimizador": [
            {"nombre": g["nombre"], "lr": g["lr"], "weight_decay": g["weight_decay"],
             "parametros": sum(p.numel() for p in g["params"])}
            for g in optimizador.param_groups
        ],
        "equilibrar_origen": equilibrar_origen,
        "ajustar_ultimo_bloque": ajustar_ultimo_bloque,
        "bloque_ajustado": f"features.{len(modelo.features) - 1}" if ajustar_ultimo_bloque else None,
        **politica_batchnorm(equilibrar_origen),
        "pesos_origen_train": pesos_origen,
        "cuenta_origen_train": dict(Counter(f.get("tipo_origen", "desconocido") for f in train)),
        "suma_peso_combinado_por_origen": {
            origen: sum(
                (pesos_origen[origen] if pesos_origen else 1.) * float(pesos_clase[INDICE_CLASE[f["clase"]]])
                for f in train if f.get("tipo_origen", "desconocido") == origen
            )
            for origen in sorted({f.get("tipo_origen", "desconocido") for f in train})
        },
        "loss": (
            "mean_lote(w_origen * w_clase * CE_sin_pesos); sin renormalizar por lote"
            if equilibrar_origen else "CrossEntropyLoss(weight=pesos_clase, reduction=mean)"
        ),
        "muestreo": "shuffle=True; sin reemplazo, sin sobremuestreo; num_workers=0",
        "semilla": semilla, "epocas": epocas, "tamano_lote": tamano_lote,
        "dispositivo": str(dispositivo), "sin_red": sin_red,
        "pesos_clase_train": dict(zip(CLASES, pesos_clase.tolist())),
        "aumentos": "RandomHorizontalFlip(0.5), ColorJitter(brightness=0.12, contrast=0.12)",
        "preprocesamiento": "ToTensor, Normalize ImageNet; recortes existentes sin redimensionar",
        "torch": torch.__version__,
    }

    # Reserva exclusiva antes de entrenar: incluso una aparición concurrente falla.
    salida.mkdir(parents=True, exist_ok=False)
    (salida / "configuracion.json").write_text(
        json.dumps(configuracion, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    historial = []
    for epoca in range(1, epocas + 1):
        perdida = entrenar_epoca(
            modelo, loader_train, optimizador, criterio, dispositivo,
            congelar_bn_features=configuracion["congelar_bn_features"],
        )
        historial.append({"epoca": epoca, "perdida_train": perdida})
        print(f"Época {epoca}/{epocas}: pérdida train={perdida:.4f}")

    reales, probabilidades = predecir(modelo, loader_validacion, dispositivo)
    resultado = metricas(reales, probabilidades)
    resultado["por_origen"] = metricas_por_origen(validacion, reales, probabilidades)
    resultado["por_video"] = metricas_por_video(validacion, reales, probabilidades)
    resultado["configuracion"] = configuracion
    resultado.update(
        {
            "modelo": "MobileNetV3 Small ImageNet; head y último bloque ajustados" if ajustar_ultimo_bloque else "MobileNetV3 Small ImageNet, backbone congelado, clasificador ajustado",
            "epocas": epocas,
            "semilla": semilla,
            "dispositivo": str(dispositivo),
            "pesos_preentrenados": "MobileNet_V3_Small_Weights.DEFAULT",
            "sin_red": sin_red,
            "pesos_clase_train": dict(zip(CLASES, pesos_clase.tolist())),
            "train_muestras": len(train),
            "validacion_muestras": len(validacion),
            "videos_train": sorted({fila["video"] for fila in train}),
            "videos_validacion": sorted({fila["video"] for fila in validacion}),
            "advertencia": (
                "Baseline exploratorio: pocos vídeos y defectos; la validación pequeña "
                "no estima de forma fiable el rendimiento en producción."
            ),
        }
    )

    torch.save(
        {
            "arquitectura": "mobilenet_v3_small",
            "clases": list(CLASES),
            "estado": modelo.state_dict(),
            "normalizacion_media": [0.485, 0.456, 0.406],
            "normalizacion_desviacion": [0.229, 0.224, 0.225],
            "entrada": [3, 224, 224],
        },
        salida / "modelo.pth",
    )
    (salida / "historial.json").write_text(
        json.dumps(historial, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    guardar_predicciones(
        salida / "predicciones_validacion.csv", validacion, reales, probabilidades
    )

    if prueba:
        loader_prueba = DataLoader(
            DatasetImagenes(dataset, prueba, aumentar=False),
            batch_size=tamano_lote,
            shuffle=False,
            num_workers=0,
        )
        reales_prueba, probabilidades_prueba = predecir(modelo, loader_prueba, dispositivo)
        resultado_prueba = metricas(reales_prueba, probabilidades_prueba)
        resultado_prueba.update(
            {
                "modelo": resultado["modelo"],
                "train_muestras": len(train),
                "validacion_muestras": len(validacion),
                "prueba_muestras": len(prueba),
                "videos_prueba": sorted({fila["video"] for fila in prueba}),
                "advertencia": (
                    "La separación por vídeo evita compartir vídeos entre particiones, "
                    "pero no verifica si los vídeos de prueba ya se inspeccionaron o "
                    "influyeron en decisiones previas."
                ),
            }
        )
        resultado_prueba["por_video"] = metricas_por_video(prueba, reales_prueba, probabilidades_prueba)
        resultado_prueba["por_origen"] = metricas_por_origen(prueba, reales_prueba, probabilidades_prueba)
        resultado["prueba"] = resultado_prueba
        guardar_predicciones(
            salida / "predicciones_prueba.csv",
            prueba,
            reales_prueba,
            probabilidades_prueba,
        )
        print(
            "Prueba por vídeo: "
            f"recall defectuoso={resultado_prueba['por_clase']['defectuoso']['recall']:.3f}, "
            f"falsas alarmas={resultado_prueba['falsas_alarmas_bueno_predicho_defectuoso']}, "
            f"defectos omitidos={resultado_prueba['falsos_negativos_defectuoso_predicho_bueno']}"
        )
    else:
        resultado["prueba"] = None

    (salida / "metricas.json").write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    informe_geometria = analizar_geometria(
        train + validacion,
        anotaciones_efectivas,
        salida,
    )
    print(f"Validación: accuracy={resultado['accuracy']:.3f}, macro-F1={resultado['macro_f1']:.3f}")
    print(f"Falsas alarmas: {resultado['falsas_alarmas_bueno_predicho_defectuoso']}")
    print(f"Falsos negativos: {resultado['falsos_negativos_defectuoso_predicho_bueno']}")
    print(f"Métricas y modelo guardados en {salida}")
    print("Resumen geométrico por partición/clase:")
    print(json.dumps(informe_geometria["resumen"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset_entrenamiento"))
    parser.add_argument("--anotaciones", type=Path, default=Path("data/etiquetas_sam"))
    parser.add_argument("--salida", type=Path, default=Path("data/entrenamiento_mixto"))
    parser.add_argument("--epocas", type=int, default=EPOCAS)
    parser.add_argument("--tamano-lote", type=int, default=TAMANO_LOTE)
    parser.add_argument("--semilla", type=int, default=SEMILLA)
    parser.add_argument("--cpu", action="store_true", help="Fuerza CPU aunque haya CUDA.")
    parser.add_argument("--equilibrar-origen", action="store_true", help="Loss TRAIN ponderada por origen foto/video 50/50 antes del peso de clase.")
    parser.add_argument("--ajustar-ultimo-bloque", action="store_true", help="Requiere equilibrio; ajusta solo features[-1] y head; BN fija.")
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-bloque", type=float, default=1e-5)
    parser.add_argument(
        "--sin-red", action="store_true",
        help="Exige pesos preentrenados en caché local; no permite descargarlos.",
    )
    args = parser.parse_args()
    entrenar(
        args.dataset, args.anotaciones, args.salida,
        args.epocas, args.tamano_lote, sin_red=args.sin_red,
        equilibrar_origen=args.equilibrar_origen,
        ajustar_ultimo_bloque=args.ajustar_ultimo_bloque,
        lr_head=args.lr_head, lr_bloque=args.lr_bloque,
        semilla=args.semilla, cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
