"""GUI de localización v3. No exporta ni entrena; históricos solo en lectura."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .anotaciones import VERSION, diagnosticar, validar_anotacion
from .etiquetar_sam import Etiquetador, VENTANA, ALTO_CABECERA, espacio_disponible
from .mascaras_sam import crear_objeto
from .originales_sam import EntradaImagen
from .preparar_revision_deteccion import (
    cargar_sesion, fuente_sesion, leer_json, verificar_fuente,
)
from .propuestas_sam import escribir_atomico
from .rutas_seguras import ruta_contenida, ruta_local, ruta_relativa


class EtiquetadorRevision(Etiquetador):
    def __init__(self, predictor, sesion: Path) -> None:
        self.base = ruta_local(sesion)
        self.sesion = cargar_sesion(self.base)
        entradas = [EntradaImagen(fuente_sesion(self.sesion, e), Path(e["anotacion"]).stem)
                    for e in self.sesion["imagenes"]]
        super().__init__(predictor, entradas, self.base / "anotaciones", repasar=True)
        self.datos: dict = {}
        self.exhaustividad = False
        self.integridad: str | None = None
        self.confirmacion_pendiente = False
        self.bloqueo = ""
        self.modo_contorno = predictor is None

    def ruta_json(self) -> Path:
        return ruta_contenida(self.base, ruta_relativa(
            self.sesion["imagenes"][self.indice]["anotacion"], "anotacion"))

    def guardar_progreso(self) -> None:
        escribir_atomico(self.base / "sesion/progreso.json",
                         {"actual": self.entradas[self.indice].identificador})

    def reanudar(self) -> None:
        ruta = self.base / "sesion/progreso.json"
        if ruta.exists():
            clave = leer_json(ruta)["actual"]
            for i, e in enumerate(self.entradas):
                if e.identificador == clave:
                    self.indice = i
                    return

    def cargar(self) -> None:
        self.datos = leer_json(self.ruta_json())
        validar_anotacion(self.datos)
        if self.datos.get("version") != VERSION:
            raise ValueError("La revisión exige anotaciones v3")
        self.objetos = self.datos["objetos"]
        self.estado = self.datos["estado"]
        self.exhaustividad = self.datos["exhaustividad_confirmada"]
        self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
        self.integridad = self.seleccionado = None
        self.confirmacion_pendiente = self.embebida = False
        self.bloqueo = ""
        entrada = self.sesion["imagenes"][self.indice]
        try:
            ruta = verificar_fuente(self.sesion, entrada)
            if self.datos.get("imagen") != ruta.name:
                raise ValueError("Nombre de fuente distinto de la anotación")
        except ValueError as error:
            self.bloqueo = str(error)
        else:
            flags = cv2.IMREAD_COLOR
            if entrada["tipo_origen"] == "foto":
                flags |= cv2.IMREAD_IGNORE_ORIENTATION
            self.img = cv2.imread(str(ruta), flags)
            if self.img is None:
                self.bloqueo = "Fuente completa ilegible"
            elif (self.datos["alto"], self.datos["ancho"]) != self.img.shape[:2]:
                self.bloqueo = "Dimensiones de fuente incompatibles"
        if self.bloqueo:
            # Panel neutro, nunca reconstrucción desde crops ni visualización parcial.
            self.img = np.zeros((300, 900, 3), np.uint8)
        alto, ancho = self.img.shape[:2]
        max_ancho, max_alto = espacio_disponible()
        self.escala = min(1.0, max_ancho / ancho, max_alto / alto)
        self.guardar_progreso()
        self.dibujar()

    def exigir_fuente(self) -> None:
        if self.bloqueo:
            raise ValueError(self.bloqueo)
        verificar_fuente(self.sesion, self.sesion["imagenes"][self.indice])

    def invalidar(self) -> None:
        self.exhaustividad = False
        self.confirmacion_pendiente = False
        self.estado = "pendiente"

    def guardar(self, forzar: bool = False, *, nueva: bool = False) -> None:
        self.datos.update(objetos=self.objetos, estado=self.estado,
                          exhaustividad_confirmada=self.exhaustividad)
        validar_anotacion(self.datos)
        escribir_atomico(self.ruta_json(), self.datos)
        self.guardar_progreso()

    def confirmar(self, clase: str | None) -> None:
        self.exigir_fuente()
        if self.integridad is None:
            raise ValueError("Declare integridad: F completa / I incompleta / O no determinada")
        if self.mascaras is not None:
            # crear_objeto mantiene el contrato geométrico histórico; el diagnóstico
            # versionado se asigna después, nunca persiste la clase provisional.
            objeto = crear_objeto(self.mascaras[self.mascara_activa], "defectuoso")
        elif self.seleccionado is not None:
            objeto = self.objetos[self.seleccionado]
        else:
            raise ValueError("Seleccione con TAB o cierre un contorno antes de diagnosticar")
        objeto = diagnosticar(objeto, clase, self.integridad)
        if self.seleccionado is None:
            objeto["indice_original"] = None
            self.objetos.append(objeto)
        else:
            objeto["indice_original"] = self.objetos[self.seleccionado]["indice_original"]
            self.objetos[self.seleccionado] = objeto
        self.invalidar()
        self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
        self.seleccionado = self.integridad = None
        self.guardar()
        self.aviso = "Objeto guardado; exhaustividad PENDIENTE"
        self.dibujar()

    def aceptar(self) -> None:
        # A es estado de trabajo, nunca revisión de objetos ni cierre exhaustivo.
        self.exigir_fuente()
        self.estado = "aceptada" if self.objetos else "revisada"
        self.guardar()
        self.aviso = "Estado de trabajo guardado; A NO confirma exhaustividad"
        self.dibujar()

    def publicar_revision(self, permitir_vacia: bool = False) -> None:
        self.guardar()  # No promoción ni certificación implícita de propuestas.

    def confirmar_exhaustividad(self) -> None:
        self.exigir_fuente()
        if self.puntos or self.vertices or self.mascaras is not None:
            raise ValueError("Hay contorno/puntos pendientes")
        if any(o.get("revision") != "aceptada" or "estado_evaluacion" not in o
               for o in self.objetos):
            raise ValueError("Revise individualmente todos los objetos")
        if self.datos.get("instancias_ambiguas"):
            raise ValueError("Instancias ambiguas: resolver criterio humano antes del cierre")
        self.datos.update(objetos=self.objetos, exhaustividad_confirmada=True,
                          estado="aceptada" if self.objetos else "revisada")
        validar_anotacion(self.datos)
        self.exhaustividad = True
        self.estado = self.datos["estado"]
        self.confirmacion_pendiente = False
        self.guardar()
        self.aviso = "Exhaustividad CONFIRMADA por accion humana E + Enter"
        self.dibujar()

    def revisar_objeto(self, accion: str) -> None:
        if accion != "eliminar":
            raise ValueError("Use integridad y B/D/J para revisar individualmente")
        self.exigir_fuente()
        if self.seleccionado is not None:
            self.objetos.pop(self.seleccionado)
            self.seleccionado = self.integridad = None
            self.invalidar()
            self.guardar()
            self.dibujar()

    def descartar(self) -> None:
        self.exigir_fuente()
        self.invalidar()
        self.estado = "descartada"
        self.guardar()
        self.dibujar()

    def raton(self, evento: int, x: int, y: int, *args: object) -> None:
        if self.bloqueo:
            return
        self.confirmacion_pendiente = False
        if (evento in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN)
                and 0 <= x / self.escala < self.img.shape[1]
                and 0 <= (y - ALTO_CABECERA) / self.escala < self.img.shape[0]):
            self.exigir_fuente()
            self.invalidar()
            self.guardar()
        super().raton(evento, x, y, *args)

    def dibujar(self, mensaje: str | None = None) -> None:
        if not self.bloqueo:
            super().dibujar(mensaje)
            return
        lienzo = np.zeros((ALTO_CABECERA + 300, 900, 3), np.uint8)
        self.pintar_estado_revision(lienzo)
        cv2.imshow(VENTANA, lienzo)

    def pintar_estado_revision(self, lienzo: np.ndarray) -> None:
        lienzo[:ALTO_CABECERA] = 0
        textos = [
            f"{self.indice+1}/{len(self.imagenes)} | {self.estado} | Exhaustividad: "
            + ("CONFIRMADA" if self.exhaustividad else "PENDIENTE"),
            "TAB seleccion | F completa / I incompleta / O no determinada | B bueno / D rotura / J unknown",
            "C SAM/contorno | Enter cierra | V borra seleccionado | U borra ultimo | R limpia contorno",
            "E + Enter confirma TODAS | H ambiguedad | A estado | X descarte | N/P navega | Q salir",
            self.bloqueo or ("ENTER: confirmo que estan TODAS las piezas visibles" if self.confirmacion_pendiente
                            else f"Integridad: {self.integridad or 'sin declarar'} | {self.aviso}"),
        ]
        for i, texto in enumerate(textos):
            cv2.putText(lienzo, texto, (8, 20 + i*22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (180, 180, 180) if self.bloqueo else (0, 220, 255), 1)
        if not self.bloqueo:
            for i, o in enumerate(self.objetos):
                texto = f"{i+1} {o.get('estado_evaluacion', 'PENDIENTE')}"
                if i == self.seleccionado:
                    texto += " < SELECCION"
                cv2.putText(lienzo, texto, (int(o["xmin"]*self.escala),
                            ALTO_CABECERA + int(o["ymin"]*self.escala) + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)

    def tecla(self, tecla: int) -> bool:
        letra = chr(tecla).lower()
        confirmar = tecla == 13 and self.confirmacion_pendiente
        self.confirmacion_pendiente = False
        if letra == "q":
            self.guardar()
            return False
        if letra in ("n", " ", "p"):
            destino = self.indice + (-1 if letra == "p" else 1)
            if 0 <= destino < len(self.imagenes):
                self.ir_a(destino)
                # Después de ir_a, si hay bloqueo, saltear automáticamente
                while self.bloqueo and 0 <= self.indice + (-1 if letra == "p" else 1) < len(self.imagenes):
                    siguiente = self.indice + (-1 if letra == "p" else 1)
                    self.ir_a(siguiente)
            else:
                self.guardar(forzar=True)
            return True
        self.exigir_fuente()
        if confirmar:
            self.confirmar_exhaustividad()
        elif letra == "e":
            self.confirmacion_pendiente = True
        elif tecla == 9 and self.objetos:
            self.seleccionado = 0 if self.seleccionado is None else (self.seleccionado+1) % len(self.objetos)
            self.integridad = None
            self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
        elif letra in ("f", "i", "o"):
            self.integridad = {"f": "completa", "i": "incompleta", "o": "no_determinada"}[letra]
        elif letra in ("b", "d", "j"):
            self.confirmar({"b": "bueno", "d": "defectuoso", "j": None}[letra])
        elif letra == "v":
            self.revisar_objeto("eliminar")
        elif letra == "u" and self.objetos:
            self.seleccionado = len(self.objetos)-1
            self.revisar_objeto("eliminar")
        elif letra == "a":
            self.aceptar()
        elif letra == "x":
            self.descartar()
        elif letra == "h":
            self.datos["instancias_ambiguas"] = not self.datos.get("instancias_ambiguas", False)
            self.invalidar()
            self.guardar()
            self.aviso = f"Instancias ambiguas: {self.datos['instancias_ambiguas']}"
        elif tecla == 13:
            self.cerrar_contorno()
        elif letra == "c":
            self.modo_contorno = not self.modo_contorno if self.predictor is not None else True
            self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
        elif letra == "r":
            self.puntos, self.vertices, self.mascaras, self.puntuaciones = [], [], None, None
        elif letra == "m" and self.mascaras is not None:
            self.mascara_activa = (self.mascara_activa+1) % len(self.mascaras)
        self.dibujar()
        return True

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
            try:
                if not self.tecla(tecla):
                    break
            except ValueError as error:
                self.aviso = str(error)
                self.dibujar()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sesion", type=Path, required=True)
    p.add_argument("--pesos", type=Path, default=Path("models/sam/sam_vit_b_01ec64.pth"))
    p.add_argument("--solo-contorno", action="store_true", help="No carga SAM ni pesos")
    a = p.parse_args()
    predictor = None
    if not a.solo_contorno:
        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=str(a.pesos))
        sam.to("cpu")
        predictor = SamPredictor(sam)
    editor = EtiquetadorRevision(predictor, a.sesion)
    editor.modo_contorno = a.solo_contorno
    editor.reanudar()
    editor.ejecutar()


if __name__ == "__main__":
    main()
