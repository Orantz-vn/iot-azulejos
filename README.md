# Detector de azulejos rotos - IoT

Prototipo para detectar azulejos rotos en una linea de transporte con camara,
inferencia local TensorFlow Lite y avisos opcionales por Telegram.
No conectar a actuadores ni a funciones de seguridad de la maquinaria.

Estado: beta DEMO. El modelo actual NO esta validado (pocos defectos reales en
validacion); fases 3, 4 y 5 abiertas. Historial y decisiones en [PROYECTO.md](PROYECTO.md).

## Componentes

| Parte | Carpeta | Guia |
|---|---|---|
| App Android (grabacion + inspeccion DEMO + Telegram) | `android/` | [android/README_ANDROID.md](android/README_ANDROID.md) |
| Inspeccion local en Raspberry Pi (Python) | `src/` (raiz) | [RASPBERRY_PI_README.md](RASPBERRY_PI_README.md) |
| Preparacion de datos y entrenamiento | `src/dataset/`, `src/deteccion/` | [ENTRENAMIENTO_README.md](ENTRENAMIENTO_README.md) |
| Bot de Telegram | - | [MANUAL_TELEGRAM.md](MANUAL_TELEGRAM.md) |

## Entornos Python

- `.venv`: captura, inspeccion, tests y entrenamiento TFLite (`requirements.txt` + `tensorflow`).
- `.venv-sam`: etiquetado SAM y modelo PyTorch de la demo de escritorio (`requirements-sam.txt`).
- `.venv-deteccion-auditoria`: auditoria de anotaciones (`requirements-deteccion-auditoria.txt`).

## Privacidad

Las imagenes se procesan y guardan localmente. No subir capturas, datos ni
tokens a repositorios o servicios externos. Telegram envia solo texto y esta
desactivado por defecto.