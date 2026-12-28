# App Android - resumen

Estado: beta DEMO. El modelo incluido NO esta validado; no usar para operar la
linea ni como aviso real. Nada se ha ejecutado todavia en un movil fisico.
Detalle completo de la grabacion en [README.md](README.md) y del historial en
[PROYECTO.md](../PROYECTO.md) (seccion "Beta DEMO Android").

## Funcionalidades

1. Grabacion de video local (pantalla principal): vista previa, inicio/parada,
   calidad y fps, listado y exportacion de videos y metadatos JSON.
2. Inspeccion DEMO (boton "Inspeccion DEMO"): camara -> ROI dibujada a mano ->
   recorte letterbox 224x224 -> clasificador TFLite (bueno/defectuoso) ->
   gestor de episodios (3 defectos confirman, 3 buenos rearman, confianza 0,8).
   Muestra clase, p(defectuoso), latencia, estado del episodio y la miniatura
   que ve el modelo. Fallos de camara, modelo o inferencia se muestran como
   ERROR / SIN DATOS, nunca como "bueno". No guarda ni envia imagenes.
3. Avisos Telegram de texto (opcional, apagado por defecto): token cifrado con
   Android Keystore, solo chats privados, HTTPS, reintentos limitados,
   deduplicacion y enfriamiento de 60 s, registro local `avisos.csv`.

## Codigo (`app/src/main/java/es/iot/azulejos/`)

| Archivo | Funcion |
|---|---|
| `MainActivity.kt`, `CameraBindGate.kt` | Pantalla de grabacion, acceso a la inspeccion y traspaso de camara |
| `RecorderApplication.kt`, `RecordingSession.kt` | Estado de grabacion compartido |
| `RecordingFiles.kt`, `RecordingGate.kt`, `VideoFileMetadata.kt` | Archivos, control de espacio y metadatos |
| `inspeccion/InspectionActivity.kt` | Pantalla de inspeccion DEMO |
| `inspeccion/ClasificadorAzulejos.kt` | Carga del `.tflite`, verificacion SHA-256 con `contrato.json`, inferencia |
| `inspeccion/Preprocesado.kt` | Letterbox identico al de Python (`entrenamiento/dataset/recortes.py`) |
| `inspeccion/GestorEpisodios.kt` | Puerto de `raspberry/src/eventos_defecto.py` |
| `inspeccion/RoiOverlay.kt` | Dibujo de la ROI sobre la vista previa |
| `alertas/*.kt` | Ajustes, credenciales cifradas, cliente y registro de Telegram |

Modelo: `app/src/main/assets/clasificador_azulejos.tflite` y `contrato.json`
(generados por el entrenamiento, ver [ENTRENAMIENTO_README.md](../ENTRENAMIENTO_README.md)).

## Tecnologia

Kotlin 2.1.20, Android Gradle Plugin 8.9.2, compileSdk/targetSdk 35, minSdk 26,
JDK 17, CameraX 1.4.2, TensorFlow Lite 2.14.0, OkHttp 4.12.0, Gson 2.10.1,
JUnit 4 y Mockito para tests JVM.

## Compilar (Windows, PowerShell, desde `android/`)

Requisitos: JDK 17 y Android SDK con la plataforma 35.

```powershell
# Solo APK de depuracion
.\compilar.ps1 -JavaHome "<carpeta JDK 17>" -SdkRoot "<carpeta Android SDK>"
# APK + tests unitarios + lint
.\compilar.ps1 -JavaHome "<carpeta JDK 17>" -SdkRoot "<carpeta Android SDK>" -Validar
```

Salida: `app/build/outputs/apk/debug/app-debug.apk`.

## Instalar y usar

```powershell
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

1. Abrir la app y conceder el permiso de camara.
2. Pulsar "Inspeccion DEMO" y dibujar la ROI arrastrando sobre un unico azulejo.
3. (Opcional) En ajustes de Telegram introducir token y `chat_id` de un chat
   privado y activar el interruptor. Ver [MANUAL_TELEGRAM.md](../MANUAL_TELEGRAM.md).
4. Tras instalar, desactivar la depuracion USB (la APK es depurable).

## Actualizar el modelo

Copiar `clasificador_azulejos.tflite` y `contrato.json` de la carpeta de salida
del entrenamiento a `app/src/main/assets/` y recompilar. Si el SHA-256 no
coincide con el contrato, la app muestra ERROR y no clasifica.
