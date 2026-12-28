# Raspberry Pi - inspeccion local en Python

Estado: captura, visor de ROI, configuracion, coordinador, episodios y
Telegram estan implementados y probados con datos sinteticos. Falta el
predictor TFLite en Python: `iniciar_inspeccion --run` termina con
"Modelo no disponible" sin abrir la camara. No se ha probado en una Raspberry Pi
real ni medido su latencia. Detalle en [PROYECTO.md](PROYECTO.md).

## Codigo (`src/`)

| Modulo | Funcion |
|---|---|
| `capture_camera.py` | Captura una imagen de prueba y la guarda en `data/captures` |
| `video_source.py` | Lectura y liberacion de camara o video local |
| `visor_detector.py` | Visor local y seleccion/guardado de la ROI |
| `configuracion_inspeccion.py` | Validacion del JSON de inspeccion (`inspeccion.example.json`) |
| `detector.py` | ROI, `TileDetector` y protocolo `Predictor` (sin implementacion TFLite aun) |
| `eventos_defecto.py` | Gestor de episodios (confirmar / rearmar) |
| `coordinador_inspeccion.py` | Une captura, inferencia y episodios |
| `iniciar_inspeccion.py` | Comando de arranque (`--check` / `--run`) |
| `alertas_telegram.py` | Envio de avisos Telegram con TLS, reintentos y enfriamiento |
| `demo_video_telegram.py` | Demo solo PC Windows con el modelo PyTorch A (no para la Pi) |

Raiz: `probar_telegram.py` (asistente de envio de prueba) y
`telegram.env.example` (plantilla de variables).

## Tecnologia

Python 3.10 o superior (desarrollo con 3.13), OpenCV, LiteRT (`ai-edge-litert`,
sucesor de tflite-runtime), `requests`. Comprobar en la Pi que existe rueda de
`ai-edge-litert` para su version de Python y arquitectura (aarch64) antes de instalar.

## Instalacion

No hay compilacion: es Python interpretado.

```bash
# Raspberry Pi OS (64 bits)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows (desarrollo)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uso (desde la raiz del proyecto)

```bash
# 1. Probar la camara
python -m src.capture_camera --camera 0
# 2. Definir la ROI (abre ventana)
python -m src.visor_detector --camera 0 --config data/visor/roi-camera.json --select-roi
# 3. Crear la configuracion una sola vez
cp inspeccion.example.json data/visor/inspection.json
# 4. Validar configuracion sin abrir dispositivos
python -m src.iniciar_inspeccion --config data/visor/inspection.json --check
# 5. Arrancar (hoy devuelve "Modelo no disponible")
python -m src.iniciar_inspeccion --config data/visor/inspection.json --run
```

Telegram (desactivado por defecto): definir `TELEGRAM_ALERTS_ENABLED=true`,
`TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID` en el entorno, nunca en el codigo.
Ver [MANUAL_TELEGRAM.md](MANUAL_TELEGRAM.md).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q --ignore=tests/test_demo_video_telegram.py --ignore=tests/test_entrenar_clasificador.py --ignore=tests/test_variantes_entrenamiento.py --ignore=tests/test_revision_deteccion.py
```

Los tests excluidos importan PyTorch y se ejecutan en `.venv-sam`:

```powershell
.\.venv-sam\Scripts\python.exe -m unittest tests.test_demo_video_telegram tests.test_entrenar_clasificador tests.test_variantes_entrenamiento tests.test_revision_deteccion
```

## Pendiente

Predictor LiteRT que use `clasificador_azulejos.tflite` y su `contrato.json`,
prueba en hardware real, medicion de latencia y servicio systemd (fase 5).
