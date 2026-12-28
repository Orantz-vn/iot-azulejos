# Raspberry Pi - inspeccion local en Python

Estado: captura, visor de ROI, configuracion, coordinador, episodios, Telegram
y predictor LiteRT estan implementados. El unico modelo disponible esta
marcado `DEMO_NO_VALIDADO`; no es apto para operar la linea ni enviar avisos
reales. No se ha probado en una Raspberry Pi real ni medido su latencia.
Detalle en [PROYECTO.md](../PROYECTO.md).

## Codigo (`raspberry/src/`)

| Modulo | Funcion |
|---|---|
| `capture_camera.py` | Captura una imagen de prueba y la guarda en `data/captures` |
| `video_source.py` | Lectura y liberacion de camara o video local |
| `visor_detector.py` | Visor local y seleccion/guardado de la ROI |
| `configuracion_inspeccion.py` | Validacion del JSON de inspeccion (`inspeccion.example.json`) |
| `detector.py` | ROI, `TileDetector` y protocolo `Predictor` |
| `predictor_tflite.py` | Verificacion del contrato y SHA-256, preprocesado e inferencia LiteRT |
| `eventos_defecto.py` | Gestor de episodios (confirmar / rearmar) |
| `coordinador_inspeccion.py` | Une captura, inferencia y episodios |
| `iniciar_inspeccion.py` | Comando de arranque (`--check` / `--run`) |
| `alertas_telegram.py` | Envio de avisos Telegram con TLS, reintentos y enfriamiento |
| `probar_telegram.py` | Asistente de envio de prueba |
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
python -m raspberry.src.capture_camera --camera 0
# 2. Definir la ROI (abre ventana)
python -m raspberry.src.visor_detector --camera 0 --config data/visor/roi-camera.json --select-roi
# 3. Crear la configuracion una sola vez
cp inspeccion.example.json data/visor/inspection.json
# 4. Validar configuracion sin abrir dispositivos
python -m raspberry.src.iniciar_inspeccion --config data/visor/inspection.json --check
# 5. Arrancar con modelo y contrato locales
python -m raspberry.src.iniciar_inspeccion --config data/visor/inspection.json --run --model data/clasificador_tflite_20261201/clasificador_azulejos.tflite
```

Telegram (desactivado por defecto): definir `TELEGRAM_ALERTS_ENABLED=true`,
`TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID` en el entorno, nunca en el codigo.
Ver [MANUAL_TELEGRAM.md](MANUAL_TELEGRAM.md).

## Predictor LiteRT

Copiar el modelo y su `contrato.json` al equipo local; por defecto el contrato
se busca junto al modelo. El arranque valida el SHA-256 y las formas/tipos de
los tensores antes de abrir la camara. Desde la raiz:

```powershell
python -m raspberry.src.iniciar_inspeccion --config data\visor\inspection.json --run --model data\clasificador_tflite_20261201\clasificador_azulejos.tflite
```

Para un contrato en otra ruta, anadir `--contract RUTA\contrato.json`.
La entrada es un recorte BGR de un azulejo: letterbox 224x224 con relleno 114,
conversion a RGB y float32 0..255 (la normalizacion vive dentro del modelo).
`--check` sigue validando solo la configuracion y no abre ni carga dispositivos
o modelo. El estado DEMO del modelo limita su uso a pruebas locales controladas.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q --ignore=tests/test_demo_video_telegram.py --ignore=tests/test_entrenar_clasificador.py --ignore=tests/test_variantes_entrenamiento.py --ignore=tests/test_revision_deteccion.py
```

Los tests excluidos importan PyTorch y se ejecutan en `.venv-sam`:

```powershell
.\.venv-sam\Scripts\python.exe -m unittest tests.test_demo_video_telegram tests.test_entrenar_clasificador tests.test_variantes_entrenamiento tests.test_revision_deteccion
```

## Pendiente

Prueba en hardware real, medicion de latencia y servicio systemd (fase 5).
