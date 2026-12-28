# Entrenamiento del clasificador

Esta carpeta contiene las herramientas de preparacion de datos, deteccion y
entrenamiento. No incluye el codigo de ejecucion en Raspberry Pi.

Modelo vigente (DEMO, no validado): MobileNetV3Small preentrenada en ImageNet
(congelada) + Dense(2) softmax. Entrada RGB float32 0..255 de 224x224 con la
normalizacion incluida en el modelo; salida [p(bueno), p(defectuoso)].
Se exporta a TFLite float32 y se usa en la app Android.
Historial y decisiones en [PROYECTO.md](../PROYECTO.md).

## Datos necesarios

Solo imagenes autorizadas y etiquetas revisadas por una persona. No se
aceptan como etiquetas las predicciones automaticas (SAM u otro modelo).

Dataset por defecto: `data/depuracion_revision_humana_20261103/dataset`
(1671 recortes). Estructura obligatoria:

```
dataset/
  manifiesto.csv
  crops/<particion>/<clase>/<imagen>.jpg
  anotaciones/...
```

Columnas de `manifiesto.csv`:
`recorte,clase,video,imagen,objeto,particion,tipo_origen,origen,etiqueta_original`

- `clase`: `bueno` o `defectuoso`.
- `particion`: `train`, `validacion` o `prueba`.
- `train` y `validacion` deben contener ambas clases.
- Un mismo video no puede aparecer en dos particiones (el script lo rechaza).
- Cada recorte debe encuadrar un unico azulejo con unos 5 % de margen; se
  redimensiona con letterbox a 224x224 (relleno 114).

Limitacion actual: la validacion solo tiene 4 defectuosos y no hay particion
de prueba. Para un modelo utilizable hacen falta mas defectos reales,
especialmente de video, y una particion `prueba` independiente.

## Entorno

Python 3.13 en `.venv` con TensorFlow 2.21 / Keras 3 (ademas de
`requirements.txt`). La primera ejecucion descarga los pesos publicos de
MobileNetV3 de Keras; no se sube ningun dato.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt tensorflow
```

## Reentrenar

```powershell
.\.venv\Scripts\python.exe -m entrenamiento.dataset.entrenar_clasificador_tflite --salida data\clasificador_tflite_AAAAMMDD
```

Opciones: `--dataset RUTA` (por defecto el indicado arriba), `--epocas 12`,
`--tamano-lote 16`, `--semilla 42`. La carpeta de salida debe ser nueva; no se
sobrescribe.

Salida:

| Archivo | Contenido |
|---|---|
| `clasificador_azulejos.tflite` | Modelo para Android / Pi |
| `contrato.json` | SHA-256, entrada/salida, preprocesado, metricas y limitaciones |
| `modelo.keras` | Modelo Keras original |
| `metricas.json` | Matriz de confusion, falsas alarmas, falsos negativos, paridad Keras/TFLite |
| `predicciones_validacion.csv` | Prediccion por recorte |

Revisar `metricas.json` (falsas alarmas y falsos negativos) antes de usar el
modelo. Para llevarlo a la app, ver [android/README_ANDROID.md](android/README_ANDROID.md).

## Preparar un dataset nuevo (herramientas en `entrenamiento/dataset/`)

Flujo usado hasta ahora (detalles y comandos en PROYECTO.md, "Datos de entrenamiento"):

1. `inventario` y `frames_video` / `muestreo_frames`: inventario de fotos y extraccion de fotogramas.
2. `originales_sam`, `preetiquetar_sam`, `etiquetar_sam`: propuestas SAM y etiquetado manual (`.venv-sam`).
3. `preparar_dataset_sam` / `preparar_dataset_mixto`: recortes por objeto.
4. `repartir_dataset_explicito`: reparto train/validacion por video.
5. `revisar_errores_validacion` y `aplicar_revision_humana`: revision humana de errores y dataset depurado.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_entrenar_clasificador_tflite.py -q
```
