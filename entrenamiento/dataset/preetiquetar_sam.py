"""Preetiquetado SAM local por cajas XML. No escribe etiquetas humanas."""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from entrenamiento.dataset.etiquetas import leer_xml
from entrenamiento.dataset.mascaras_sam import crear_objeto
from entrenamiento.dataset.originales_sam import cargar_manifiesto
from entrenamiento.dataset.propuestas_sam import escribir_atomico


def protegida(entrada, etiquetas: Path) -> bool:
    # Cualquier JSON humano, incluso pendiente/vacío/descartado, tiene prioridad.
    if (etiquetas / f"{entrada.identificador}.json").exists():
        return True
    progreso = etiquetas / "sesion/progreso.json"
    return progreso.exists() and json.loads(progreso.read_text(encoding="utf-8"))["actual"] == entrada.identificador


def generar(entrada, predictor) -> dict:
    xml = entrada.ruta.with_suffix(".xml")
    # El parser compartido normaliza a enteros; aquí se rechaza truncar decimales.
    for nodo in ET.parse(xml).findall(".//bndbox/*"):
        valor = float(nodo.text)
        if not np.isfinite(valor) or not valor.is_integer():
            raise ValueError("Coordenada XML no entera/finita")
    anotacion = leer_xml(xml)
    img = cv2.imread(str(entrada.ruta), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError("No se pudo decodificar el original")
    alto, ancho = img.shape[:2]
    if (anotacion.alto, anotacion.ancho) != (alto, ancho):
        raise ValueError("Dimensiones XML distintas del original sin EXIF")
    if not anotacion.objetos:
        raise ValueError("XML sin objetos")
    for obj in anotacion.objetos:
        if obj.clase not in ("bueno", "defectuoso"):
            raise ValueError("Clase XML no autorizada")
        if not (0 <= obj.xmin < obj.xmax <= ancho and 0 <= obj.ymin < obj.ymax <= alto):
            raise ValueError("Caja XML vacía o fuera de imagen")
    predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    objetos = []
    for obj in anotacion.objetos:
        caja = [obj.xmin, obj.ymin, obj.xmax, obj.ymax]
        mascaras, scores, _ = predictor.predict(box=np.array(caja, dtype=np.float32),
                                               multimask_output=False)
        if mascaras.shape != (1, alto, ancho) or not np.isfinite(scores).all():
            raise ValueError("Salida SAM incompatible")
        objeto = crear_objeto(mascaras[0], obj.clase)
        objeto.update(revision="pendiente", caja_xml=caja, etiqueta_xml=obj.nombre,
                      puntuacion_sam=float(scores[0]))
        objetos.append(objeto)
    return dict(version=1, tipo="propuesta_sam", id=entrada.identificador,
                origen=entrada.fuente, imagen=entrada.ruta.name, alto=alto, ancho=ancho,
                estado="pendiente", objetos=objetos, orientacion="sin_exif")


def ejecutar(manifiesto: Path, etiquetas: Path, propuestas: Path, predictor_factory,
             limite: int | None = None) -> dict:
    if limite is not None and limite < 1:
        raise ValueError("El límite debe ser positivo")
    if propuestas.resolve() == etiquetas.resolve():
        raise ValueError("Propuestas y etiquetas deben estar separadas")
    entradas = cargar_manifiesto(manifiesto)  # Revalida fuentes y parejas XML.
    resumen = dict(generadas=0, mascaras=0, omitidas=0, errores=0, intentadas=0)
    inicio = time.perf_counter()
    predictor = None
    for entrada in entradas:
        ruta = propuestas / f"{entrada.identificador}.json"
        revision = propuestas / "revisiones" / ruta.name
        if protegida(entrada, etiquetas) or ruta.exists() or revision.exists():
            resumen["omitidas"] += 1
            continue
        if limite is not None and resumen["intentadas"] >= limite:
            break
        resumen["intentadas"] += 1
        try:
            if predictor is None:
                predictor = predictor_factory()
            datos = generar(entrada, predictor)
            if protegida(entrada, etiquetas) or revision.exists():
                resumen["omitidas"] += 1
                continue
            escribir_atomico(ruta, datos, nueva=True)
            resumen["generadas"] += 1
            resumen["mascaras"] += len(datos["objetos"])
        except Exception as exc:
            resumen["errores"] += 1
            # Identificador opaco, sin imágenes ni contenido XML en logs.
            print(f"ERROR {entrada.identificador}: {type(exc).__name__}: {exc}")
    resumen["segundos"] = round(time.perf_counter() - inicio, 3)
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifiesto", type=Path, default=Path("data/originales_sam/manifiesto.json"))
    parser.add_argument("--etiquetas", type=Path, default=Path("data/etiquetas_originales_sam"))
    parser.add_argument("--propuestas", type=Path, default=Path("data/originales_sam/propuestas"))
    parser.add_argument("--pesos", type=Path, default=Path("models/sam/sam_vit_b_01ec64.pth"))
    parser.add_argument("--limite", type=int)
    args = parser.parse_args()

    def cargar():
        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=str(args.pesos))
        sam.to("cpu")
        return SamPredictor(sam)

    resumen = ejecutar(args.manifiesto, args.etiquetas, args.propuestas, cargar, args.limite)
    print(json.dumps(resumen, ensure_ascii=False))
    if resumen["errores"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
