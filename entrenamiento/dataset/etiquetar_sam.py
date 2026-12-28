"""Etiquetado asistido por SAM: clic en un azulejo -> contorno -> clase (B/D).

Se ejecuta con el entorno .venv-sam, desde la raíz del proyecto:
    python -m entrenamiento.dataset.etiquetar_sam
Guarda un JSON por imagen en data/etiquetas_sam/ sin tocar las imágenes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from typing import TYPE_CHECKING

from entrenamiento.dataset.mascaras_sam import crear_objeto, mascara_objeto
from entrenamiento.dataset.originales_sam import EntradaImagen, cargar_manifiesto
from entrenamiento.dataset.propuestas_sam import escribir_atomico, validar_propuesta

if TYPE_CHECKING:
    from segment_anything import SamPredictor

COLORES = {"bueno": (0, 200, 0), "defectuoso": (0, 0, 255), None: (145, 145, 145)}
AYUDA_SAM = "SAM: clic izq dentro | clic der fuera | M otra mascara | C modo contorno"
AYUDA_CONTORNO = "CONTORNO: clic izq punto | clic der quita el ultimo | ENTER cierra | C vuelve a SAM"
AYUDA_COMUN = "B/D clase | X descartar | A aceptar | U deshacer | R limpiar | N/P sig/ant | 1 inicio | L ultima | Q salir"
VENTANA = "Etiquetado SAM"
ALTO_CABECERA = 118
ANCHO_MIN = 900


def espacio_disponible() -> tuple[int, int]:
    """Ancho y alto máximos de la imagen para que la ventana entera quepa en pantalla."""
    try:
        import ctypes

        ancho, alto = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        ancho, alto = 1366, 768
    # Margen para la barra de título y la barra de tareas.
    return ancho - 30, alto - ALTO_CABECERA - 130


class Etiquetador:
    def __init__(self, predictor: SamPredictor, imagenes: list[Path | EntradaImagen], salida: Path,
                 propuestas: Path | None = None, *, repasar: bool = False) -> None:
        self.predictor = predictor
        self.entradas = [r if isinstance(r, EntradaImagen) else EntradaImagen(r, r.stem) for r in imagenes]
        self.imagenes = [r.ruta for r in self.entradas]
        claves = [r.identificador.casefold() for r in self.entradas]
        if not claves or len(claves) != len(set(claves)):
            raise ValueError("Entrada vacía o nombres de anotación en colisión")
        tipos = {r.fuente is not None for r in self.entradas}
        if len(tipos) != 1:
            raise ValueError("No se pueden mezclar originales y fotogramas")
        self.salida = salida
        self.indice = 0
        self.img: np.ndarray = None  # type: ignore[assignment]
        self.escala = 1.0
        self.objetos: list[dict] = []
        self.puntos: list[tuple[float, float, int]] = []
        self.mascaras: np.ndarray | None = None
        self.puntuaciones: np.ndarray | None = None
        self.mascara_activa = 0
        self.modo_contorno = False
        self.aviso = ""
        self.embebida = False
        self.vertices: list[tuple[float, float]] = []
        self.estado = "pendiente"
        self.repasar = repasar
        self.propuestas = propuestas
        if propuestas is not None and propuestas.resolve() == salida.resolve():
            raise ValueError("Propuestas y etiquetas deben estar separadas")
        self.revision: dict | None = None
        self.seleccionado: int | None = None

    def ruta_revision(self) -> Path:
        return self.propuestas / "revisiones" / self.ruta_json().name

    def ruta_json(self) -> Path:
        return self.salida / f"{self.entradas[self.indice].identificador}.json"

    @staticmethod
    def escribir_json(ruta: Path, datos: dict) -> None:
        escribir_atomico(ruta, datos)

    def reanudar(self) -> None:
        progreso = self.salida / "sesion/progreso.json"
        if progreso.exists():
            clave = json.loads(progreso.read_text(encoding="utf-8"))["actual"]
            for i, entrada in enumerate(self.entradas):
                if entrada.identificador == clave:
                    self.indice = i
                    return
        for i, entrada in enumerate(self.entradas):
            ruta = self.salida / f"{entrada.identificador}.json"
            if not ruta.exists() or json.loads(ruta.read_text(encoding="utf-8")).get(
                "estado", "pendiente" if self.repasar else None
            ) == "pendiente":
                self.indice = i
                return

    def comprobar_salida(self) -> None:
        """Impide reutilizar por accidente una carpeta de otro flujo."""
        from entrenamiento.dataset.anotaciones import rechazar_clasificacion

        rechazar_clasificacion(self.salida)
        tipo = "originales_xml" if self.entradas[0].fuente is not None else "video"
        marca = self.salida / "sesion/entrada.json"
        if marca.exists():
            if json.loads(marca.read_text(encoding="utf-8")).get("tipo") != tipo:
                raise ValueError("La carpeta de salida pertenece a otro flujo de imágenes")
            return
        # También se comprueban salidas anteriores a la introducción de la marca.
        for ruta in self.salida.glob("*.json"):
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            if ("origen" in datos) != (tipo == "originales_xml"):
                raise ValueError("La salida ya contiene etiquetas de otro flujo")
        self.escribir_json(marca, {"tipo": tipo})

    def guardar_progreso(self) -> None:
        self.escribir_json(self.salida / "sesion/progreso.json",
                           {"actual": self.entradas[self.indice].identificador})

    def cargar(self) -> None:
        self.comprobar_salida()
        ruta = self.imagenes[self.indice]
        flags = cv2.IMREAD_COLOR
        if self.entradas[self.indice].fuente is not None:
            flags |= cv2.IMREAD_IGNORE_ORIENTATION
        self.img = cv2.imread(str(ruta), flags)
        if self.img is None:
            raise OSError("No se pudo leer la imagen de entrada")
        alto, ancho = self.img.shape[:2]
        max_ancho, max_alto = espacio_disponible()
        self.escala = min(1.0, max_ancho / ancho, max_alto / alto)
        self.puntos, self.mascaras, self.puntuaciones = [], None, None
        self.vertices = []
        self.objetos = []
        self.estado = "pendiente"
        self.revision = None
        self.seleccionado = None
        if self.ruta_json().exists():
            datos = json.loads(self.ruta_json().read_text(encoding="utf-8"))
            if datos.get("imagen") != ruta.name or (datos["alto"], datos["ancho"]) != (alto, ancho):
                raise ValueError("Anotación incompatible con la imagen")
            fuente = self.entradas[self.indice].fuente
            if fuente is not None and datos.get("origen") != fuente:
                raise ValueError("Anotación perteneciente a otro original")
            self.objetos = datos["objetos"]
            estado_anterior = "aceptada" if self.objetos else "revisada"
            self.estado = datos.get("estado", "pendiente" if self.repasar else estado_anterior)
        elif self.propuestas is not None:
            propuesta = self.propuestas / self.ruta_json().name
            revision = self.ruta_revision()
            origen = revision if revision.exists() else propuesta
            if origen.exists():
                datos = json.loads(origen.read_text(encoding="utf-8"))
                validar_propuesta(datos, self.entradas[self.indice], (alto, ancho))
                self.revision = datos
                self.objetos = datos["objetos"]
                self.estado = datos.get("estado", "pendiente")
        self.embebida = False
        self.guardar_progreso()
        self.dibujar()

    def ir_a(self, indice: int) -> None:
        self.guardar()
        self.indice = indice
        self.cargar()

    def ultima_etiquetada(self) -> int | None:
        hechas = [i for i, r in enumerate(self.entradas) if (self.salida / f"{r.identificador}.json").exists()]
        return hechas[-1] if hechas else None

    def guardar(self, forzar: bool = False, *, nueva: bool = False) -> None:
        self.guardar_progreso()
        if self.revision is not None:
            # N/P/Q nunca promocionan propuestas, ni siquiera objetos corregidos.
            self.revision.update(objetos=self.objetos, estado=self.estado)
            escribir_atomico(self.ruta_revision(), self.revision)
            return
        if forzar and self.estado == "pendiente" and not self.repasar:
            self.estado = "aceptada" if self.objetos else "revisada"
        # Sin marcas no se crea JSON al navegar; solo N ("revisada") lo fuerza.
        if not (self.objetos or forzar or self.ruta_json().exists()):
            return
        alto, ancho = self.img.shape[:2]
        datos = {"version": 2, "imagen": self.imagenes[self.indice].name,
                 "ancho": ancho, "alto": alto, "objetos": self.objetos, "estado": self.estado}
        entrada = self.entradas[self.indice]
        if entrada.fuente is not None:
            datos.update(origen=entrada.fuente, id=entrada.identificador,
                         orientacion="sin_exif")
        if nueva:
            escribir_atomico(self.ruta_json(), datos, nueva=True)
        else:
            self.escribir_json(self.ruta_json(), datos)

    def descartar(self) -> None:
        # Se conservan los objetos para permitir revertir sin perder trabajo.
        self.estado = "descartada"
        self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
        self.guardar(forzar=True)
        self.aviso = "Descarte guardado. N: siguiente | A: recuperar si tiene objetos"
        self.dibujar()

    def aceptar(self) -> None:
        if self.revision is not None:
            for objeto in self.objetos:
                objeto["revision"] = "aceptada"
            self.estado = "aceptada" if self.objetos else "revisada"
            self.guardar()
            self.publicar_revision(permitir_vacia=True)
            self.aviso = "Revision ACEPTADA explicitamente"
            self.dibujar()
            return
        if not self.objetos and self.repasar:
            self.estado = "revisada"
            self.guardar(forzar=True)
            self.aviso = "Imagen vacia REVISADA explicitamente"
        elif not self.objetos:
            self.aviso = "Para aceptar, confirma al menos un objeto con B/D"
        else:
            self.estado = "aceptada"
            self.guardar()
            self.aviso = "Imagen ACEPTADA"
        self.dibujar()

    def publicar_revision(self, permitir_vacia: bool = False) -> None:
        """Solo se llama tras una acción explícita sobre todos/último objeto."""
        if self.estado == "descartada" or any(o["revision"] == "pendiente" for o in self.objetos):
            return
        if not self.objetos and not permitir_vacia:
            return  # El conjunto vacío requiere A explícita para revisión final.
        self.estado = "aceptada" if self.objetos else "revisada"
        self.guardar()
        revision = self.revision
        self.revision = None
        # No sustituir una etiqueta aparecida durante la revisión.
        if self.ruta_json().exists():
            self.revision = revision
            raise FileExistsError("Ya existe una etiqueta humana; recargue la imagen")
        try:
            self.guardar(forzar=True, nueva=True)
        except Exception:
            self.revision = revision
            raise

    def revisar_objeto(self, accion: str) -> None:
        if self.revision is None or self.seleccionado is None or not self.objetos:
            return
        if accion == "eliminar":
            self.objetos.pop(self.seleccionado)
            self.seleccionado = None
        else:
            self.objetos[self.seleccionado]["revision"] = "aceptada"
        if self.estado != "descartada":
            self.estado = "pendiente"
        self.guardar()
        self.publicar_revision()
        self.dibujar()

    def predecir(self) -> None:
        if not self.embebida:
            # El cálculo de SAM (~10 s en CPU) solo se hace al usar SAM, no al navegar.
            self.aviso = "Calculando SAM (unos segundos)..."
            self.dibujar()
            cv2.waitKey(1)
            self.predictor.set_image(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
            self.embebida = True
            self.aviso = ""
        coords = np.array([[x, y] for x, y, _ in self.puntos], dtype=np.float32)
        etiquetas = np.array([e for _, _, e in self.puntos], dtype=np.int32)
        self.mascaras, self.puntuaciones, _ = self.predictor.predict(
            point_coords=coords, point_labels=etiquetas, multimask_output=True
        )
        self.mascara_activa = int(np.argmax(self.puntuaciones))

    def confirmar(self, clase: str) -> None:
        if self.revision is not None and self.seleccionado is not None and self.mascaras is None:
            self.objetos[self.seleccionado]["clase"] = clase
            self.revisar_objeto("aceptar")
            return
        if self.mascaras is None:
            self.aviso = "No hay contorno: en modo SAM haz clic en el azulejo; en modo CONTORNO cierra con ENTER"
            self.dibujar()
            return
        mascara = self.mascaras[self.mascara_activa]
        if not mascara.any():
            self.aviso = "La mascara esta vacia, repite el contorno"
            self.dibujar()
            return
        objeto = crear_objeto(mascara, clase)
        if self.revision is not None:
            objeto["revision"] = "aceptada"
        if self.revision is not None and self.seleccionado is not None:
            self.objetos[self.seleccionado] = objeto
        else:
            self.objetos.append(objeto)
        self.estado = "pendiente" if self.revision is not None or self.repasar else "aceptada"
        self.puntos, self.mascaras, self.puntuaciones = [], None, None
        self.aviso = f"GUARDADO como {clase} (objetos en esta imagen: {len(self.objetos)})"
        self.guardar()
        if self.revision is not None:
            self.publicar_revision()
        self.dibujar()

    def cerrar_contorno(self) -> None:
        if len(self.vertices) < 3:
            self.aviso = "Hacen falta al menos 3 vertices"
            self.dibujar()
            return
        alto, ancho = self.img.shape[:2]
        mascara = np.zeros((alto, ancho), dtype=np.uint8)
        cv2.fillPoly(mascara, [np.round(self.vertices).astype(np.int32)], 1)
        self.mascaras = mascara[None].astype(bool)
        self.mascara_activa = 0
        self.vertices = []
        self.dibujar()

    def dibujar(self, mensaje: str | None = None) -> None:
        lienzo = self.img.copy()
        relleno = lienzo.copy()
        for o in self.objetos:
            relleno[mascara_objeto(o, self.img.shape[:2])] = COLORES[o["clase"]]
        lienzo = cv2.addWeighted(lienzo, 0.7, relleno, 0.3, 0)
        for o in self.objetos:
            contornos, _ = cv2.findContours(mascara_objeto(o, self.img.shape[:2]).astype(np.uint8),
                                            cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(lienzo, contornos, -1, COLORES[o["clase"]], 2)
        if self.mascaras is not None:
            capa = np.zeros_like(lienzo)
            capa[self.mascaras[self.mascara_activa]] = (255, 160, 0)
            lienzo = cv2.addWeighted(lienzo, 1.0, capa, 0.45, 0)
        for x, y, e in self.puntos:
            cv2.circle(lienzo, (int(x), int(y)), 7, (0, 255, 0) if e else (0, 0, 255), -1)
            cv2.circle(lienzo, (int(x), int(y)), 7, (255, 255, 255), 2)
        if self.vertices:
            pts = np.round(self.vertices).astype(np.int32)
            cv2.polylines(lienzo, [pts], False, (0, 255, 255), 2)
            for x, y in pts:
                cv2.circle(lienzo, (int(x), int(y)), 6, (0, 255, 255), -1)
                cv2.circle(lienzo, (int(x), int(y)), 6, (0, 0, 0), 2)
        if self.escala != 1.0:
            lienzo = cv2.resize(lienzo, None, fx=self.escala, fy=self.escala, interpolation=cv2.INTER_AREA)
        if lienzo.shape[1] < ANCHO_MIN:
            # Los vídeos verticales dan ventanas estrechas y la cabecera quedaba cortada.
            lienzo = cv2.copyMakeBorder(lienzo, 0, 0, 0, ANCHO_MIN - lienzo.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
        lienzo = cv2.copyMakeBorder(lienzo, ALTO_CABECERA, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(lienzo, mensaje or self.aviso or f"{self.imagenes[self.indice].name}  ({self.indice + 1}/{len(self.imagenes)})  {self.estado}  objetos: {len(self.objetos)}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if self.aviso else (255, 255, 255), 1)
        cv2.putText(lienzo, AYUDA_CONTORNO if self.modo_contorno else AYUDA_SAM, (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255) if self.modo_contorno else (255, 200, 0), 1)
        cv2.putText(lienzo, AYUDA_COMUN, (8, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        descartada = self.estado == "descartada"
        estado = "DESCARTADA - excluida del dataset | N: siguiente" if descartada else f"Estado: {self.estado.upper()}"
        cv2.putText(lienzo, estado, (8, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255) if descartada else (255, 255, 255), 2)
        if self.repasar and self.revision is None:
            cv2.putText(lienzo, "REPASO: A acepta toda la imagen | X descarta | N/P/Q no aceptan",
                        (8, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 2)
        if self.revision is not None:
            pendientes = sum(o["revision"] == "pendiente" for o in self.objetos)
            texto = f"PROPUESTA SIN VALIDAR: {pendientes} pendientes | TAB objeto | G acepta uno | V elimina | B/D clase"
            cv2.putText(lienzo, texto, (8, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 2)
            # Numeración estable mientras no se eliminen objetos.
            for i, objeto in enumerate(self.objetos):
                texto = f"{i+1}: {objeto['revision']}" + (" <" if i == self.seleccionado else "")
                cv2.putText(lienzo, texto,
                            (int(objeto["xmin"] * self.escala), ALTO_CABECERA + int(objeto["ymin"] * self.escala) + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
        self.pintar_estado_revision(lienzo)
        cv2.imshow(VENTANA, lienzo)

    def pintar_estado_revision(self, lienzo: np.ndarray) -> None:
        """Punto de extensión del flujo versionado, sin cambiar el histórico."""

    def raton(self, evento: int, x: int, y: int, *_: object) -> None:
        if evento not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        y -= ALTO_CABECERA
        if y < 0:
            return
        if not (0 <= x / self.escala < self.img.shape[1] and 0 <= y / self.escala < self.img.shape[0]):
            return
        self.aviso = ""
        if self.modo_contorno:
            if evento == cv2.EVENT_LBUTTONDOWN:
                self.vertices.append((x / self.escala, y / self.escala))
            elif self.vertices:
                self.vertices.pop()
            self.dibujar()
            return
        self.puntos.append((x / self.escala, y / self.escala, 1 if evento == cv2.EVENT_LBUTTONDOWN else 0))
        self.predecir()
        self.dibujar()

    def ejecutar(self) -> None:
        try:
            self._ejecutar()
        finally:
            cv2.destroyAllWindows()

    def _ejecutar(self) -> None:
        cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(VENTANA, self.raton)
        self.cargar()
        while True:
            tecla = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                self.guardar()
                break
            if tecla == 255:
                continue
            letra = chr(tecla).lower()
            self.aviso = ""
            if tecla == 9 and self.revision is not None and self.objetos:
                self.seleccionado = 0 if self.seleccionado is None else (self.seleccionado + 1) % len(self.objetos)
                self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
                self.dibujar()
            elif letra == "g":
                self.revisar_objeto("aceptar")
            elif letra == "v":
                self.revisar_objeto("eliminar")
            elif tecla == 13:
                self.cerrar_contorno()
            elif letra == "c":
                self.modo_contorno = not self.modo_contorno
                self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
                self.dibujar()
            elif letra == "b":
                self.confirmar("bueno")
            elif letra == "d":
                self.confirmar("defectuoso")
            elif letra == "x":
                self.descartar()
            elif letra == "a":
                self.aceptar()
            elif letra == "m" and self.mascaras is not None:
                self.mascara_activa = (self.mascara_activa + 1) % len(self.mascaras)
                self.dibujar()
            elif letra == "r":
                self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
                self.dibujar()
            elif letra == "u" and self.objetos:
                if self.revision is not None:
                    self.seleccionado = len(self.objetos) - 1
                    self.revisar_objeto("eliminar")
                    continue
                self.objetos.pop()
                if self.estado != "descartada":
                    self.estado = "aceptada" if self.objetos and not self.repasar else "pendiente"
                self.guardar()
                self.dibujar()
            elif letra in ("n", " ") and self.indice < len(self.imagenes) - 1:
                self.guardar(forzar=True)
                self.indice += 1
                self.cargar()
            elif letra == "p" and self.indice > 0:
                self.ir_a(self.indice - 1)
            elif letra == "1":
                self.ir_a(0)
            elif letra == "l":
                destino = self.ultima_etiquetada()
                if destino is None:
                    self.aviso = "Todavia no hay ninguna imagen etiquetada"
                    self.dibujar()
                else:
                    self.ir_a(destino)
            elif letra in ("n", " ", "p"):
                if letra != "p":
                    self.guardar(forzar=True)
                self.aviso = "Ultima imagen" if letra != "p" else "Primera imagen, no hay anterior"
                self.dibujar()
            elif letra == "q":
                self.guardar()
                break


def main() -> None:
    p = argparse.ArgumentParser()
    entrada = p.add_mutually_exclusive_group()
    entrada.add_argument("--entrada", type=Path, default=Path("data/frames_etiquetar"))
    entrada.add_argument("--manifiesto", type=Path, help="Originales autorizados; no se mezcla con --entrada")
    p.add_argument("--salida", type=Path)
    p.add_argument("--propuestas", type=Path, default=Path("data/originales_sam/propuestas"))
    p.add_argument("--pesos", type=Path, default=Path("models/sam/sam_vit_b_01ec64.pth"))
    p.add_argument("--repasar", action="store_true",
                   help="Revisar etiquetas de video: A acepta; N/P/Q no aceptan.")
    args = p.parse_args()
    if args.repasar and args.manifiesto:
        p.error("--repasar es para etiquetas de video, no para originales XML")

    imagenes = cargar_manifiesto(args.manifiesto) if args.manifiesto else sorted(args.entrada.glob("*.jpg"))
    if not imagenes:
        raise SystemExit(f"No hay imágenes en {args.entrada}")
    salida = args.salida or Path("data/etiquetas_originales_sam" if args.manifiesto else "data/etiquetas_sam")
    if args.manifiesto and salida.resolve() == Path("data/etiquetas_sam").resolve():
        p.error("Use una salida distinta de la carpeta de etiquetas de vídeo")
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=str(args.pesos))
    sam.to("cpu")
    etiquetador = Etiquetador(SamPredictor(sam), imagenes, salida,
                            args.propuestas if args.manifiesto else None, repasar=args.repasar)
    etiquetador.reanudar()
    etiquetador.ejecutar()


if __name__ == "__main__":
    main()
