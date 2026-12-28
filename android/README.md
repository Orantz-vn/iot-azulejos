# Android: grabación local limpia

Aplicación nativa Kotlin, UI programática con `ComponentActivity` y CameraX.
Identificador y namespace: `es.iot.azulejos`. Android mínimo 8.0 (API 26).
Compila/apunta a API 35. No usa Compose, AppCompat, Telegram, entrenamiento ni
inferencia. No contiene servidor, proveedor de archivos ni función de compartir.

## Compilar en Windows

Requisitos: **JDK 17**, Android SDK con **platforms;android-35**,
**build-tools;35.0.0** y platform-tools. Las herramientas se preparan fuera de
`app`; no hay rutas específicas de un equipo en este módulo.

Desde esta carpeta (`android\`), en PowerShell:

```powershell
.\compilar.ps1 -JavaHome "<carpeta JDK 17>" -SdkRoot "<carpeta Android SDK>" -Validar
```

`-Validar` solicita `assembleDebug`, `testDebugUnitTest` y `lintDebug`. Sin ese
parámetro se solicita solo la APK. El script restaura las variables de entorno
al salir. Si una política de ejecución bloquea el `.ps1`, **no es necesario
cambiarla ni eludirla**: usa el wrapper `.bat` directamente. Con las variables
preparadas solo para el proceso actual:

```powershell
$previousJavaHome = $env:JAVA_HOME
$previousAndroidHome = $env:ANDROID_HOME
$previousSdkRoot = $env:ANDROID_SDK_ROOT
try {
    $env:JAVA_HOME = "<carpeta JDK 17>"
    $env:ANDROID_HOME = "<carpeta Android SDK>"
    $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
    .\gradlew.bat --no-daemon --console=plain :app:assembleDebug :app:testDebugUnitTest :app:lintDebug
    if ($LASTEXITCODE -ne 0) {
        throw "Gradle terminó con código $LASTEXITCODE."
    }
} finally {
    $env:JAVA_HOME = $previousJavaHome
    $env:ANDROID_HOME = $previousAndroidHome
    $env:ANDROID_SDK_ROOT = $previousSdkRoot
}
```

No se modifica la política de ejecución ni se establecen variables persistentes
de usuario o de sistema.

Configuración raíz acordada: AGP 8.9.2, Gradle 8.11.1 y Kotlin 2.1.20.
Dependencias del módulo: CameraX 1.4.2 (core, camera2, lifecycle, video, view),
activity-ktx 1.10.1, lifecycle-runtime-ktx 2.9.0, core-ktx 1.16.0 y JUnit 4.13.2
solo para tests.

APK prevista: `app\build\outputs\apk\debug\app-debug.apk`.
Informes de pruebas: `app\build\reports\tests\testDebugUnitTest\index.html`.
Informe lint: `app\build\reports\lint-results-debug.html`.

## Instalar la APK de prueba

1. Comprueba en Ajustes del móvil que usa Android 8.0 o posterior.
2. Copia `app\build\outputs\apk\debug\app-debug.apk` al móvil mediante USB,
   sin servicios de nube. Es una APK de depuración firmada para pruebas,
   no una publicación de producción.
3. Abre el archivo y, si Android lo requiere, autoriza temporalmente instalar
   aplicaciones desde ese gestor de archivos. Revoca esa autorización después.
   No desactives protecciones del dispositivo; respeta la política de la empresa.
4. Abre **Azulejos · Vídeo local**, concede acceso a cámara y prueba primero con
   una escena no industrial: graba diez segundos, para, exporta a una carpeta
   local y comprueba la reproducción en el PC autorizado.
5. Comprueba también que salir de la aplicación detiene la grabación. No borres
   originales hasta verificar la copia exportada. Desinstalar elimina los
   originales privados.

## Uso y límites

1. Concede **CAMERA**. Si Android deja de mostrar la solicitud, usa el botón de
   permiso y abre Ajustes. No se solicita `RECORD_AUDIO` ni permisos de
   almacenamiento compartido; no se declara `INTERNET`.
2. Comprueba el encuadre de la cámara trasera y pulsa **Iniciar**. No grabes
   personas, documentos, pantallas, credenciales u otras capturas sensibles.
3. Pulsa **Parar** y espera la finalización. Solo aparecen en la lista los MP4
   que han recibido `VideoRecordEvent.Finalize` sin error y se han publicado.
4. **MP4** exporta el vídeo y **JSON** sus metadatos, mediante selecciones
   independientes y explícitas de `ACTION_CREATE_DOCUMENT`.
5. **Borrar** pide confirmación y elimina el MP4 y su JSON privados.

No se añaden overlays a los fotogramas. Los controles/estado están separados del
vídeo. No hay pista de audio. Los originales se guardan en `filesDir\videos`,
almacenamiento interno privado, no en la galería.

**No hay grabación en segundo plano**, servicio ni reinicio automático. `onStop`
solicita parada, también al cambiar de aplicación, bloquear pantalla o recrear
la Activity (por ejemplo, rotación). El estado vive a nivel de aplicación para
no iniciar otra grabación hasta recibir `Finalize` y terminar de guardar.
Un `LifecycleOwner` de sesión mantiene la fuente de cámara solo durante el
drenaje de esa parada y la desactiva al recibir `Finalize` si la Activity sigue
detenida. Esto evita que el lifecycle de la Activity cierre la fuente antes de
tramitar la parada. No se crea ninguna grabación al regresar: hay que pulsar
Iniciar de nuevo.

### Calidad, fps y metadatos

El objetivo es **FHD / 30 fps**, no una garantía:

- Se consultan las calidades SDR de la cámara trasera.
- Se intenta FHD, HD, SD y, solo como último recurso si las inferiores no
  funcionan/no existen, UHD. La UI muestra la calidad seleccionada.
- Se solicita el rango 30–30 únicamente si los rangos anunciados por la cámara
  contienen 30. Si ese binding falla se intenta la misma calidad con fps
  automáticos antes de pasar a la siguiente calidad.
- La cámara/codificador, las condiciones de luz y el móvil pueden cambiar los
  fps efectivos. **No se presentan como medidos los 30 fps solicitados.**

Cada nombre combina fecha UTC y UUID. El JSON separado contiene las fechas UTC
de solicitud/inicio/finalización, objetivo y calidad seleccionada, calidades y
rangos anunciados, fps solicitados si procede, duración y bytes de CameraX,
ausencia de audio y ancho/alto/rotación extraídos del MP4 finalizado mediante
`MediaMetadataRetriever`, en el hilo de I/O y con liberación en `finally`.
El ancho y alto codificados no se intercambian: hay que tener en cuenta la
rotación al mostrar el vídeo. Los datos no conocidos
se guardan como `null`; `actualFps` queda `null`, no se inventa una medición.
Si falla la extracción o liberación, se muestra una advertencia explícita y
se registra en `metadataWarning` del JSON, sin descartar el vídeo válido.
Para evaluar fps/dimensiones codificados, inspecciona el MP4 exportado en un PC
autorizado.

### Espacio, errores y protección de originales

Se comprueba el espacio antes de crear cada grabación: mínimo 100 MiB libres,
con límite de tamaño preventivo dejando aproximadamente 50 MiB de reserva.
No garantiza evitar que otro proceso agote el disco. Los errores de CameraX,
permisos, inicio, almacenamiento y exportación se muestran explícitamente.

Mientras se inicia/graba/finaliza se bloquean nuevas grabaciones, exportaciones
y borrados. Una exportación reserva el original desde antes de abrir el
selector hasta que termina la copia o se cancela; durante ese intervalo tampoco
se puede grabar ni borrar. Las copias y el trabajo de archivos se ejecutan en
I/O background, no en el hilo de UI, y sobreviven a la recreación de la Activity.
No sobreviven a la muerte del proceso.

Los parciales propios de un inicio fallido o de un `Finalize` con error se
eliminan; nunca se publican como vídeos válidos, aunque un error de límite de
tamaño pudiera contener fotogramas reproducibles. Si no se pueden borrar, se
muestra el error. Si `Finalize` es correcto pero falla la publicación, se
conserva el archivo. Si falla solo el JSON, el MP4 válido sigue disponible y
se informa del problema.

Un cierre inesperado o error de publicación puede dejar archivos `.pending-`.
Se muestran **aparte**, no en la lista de grabaciones válidas, sin exportación
normal. No se borran silenciosamente: podrían incluir una finalización correcta
cuyo renombrado falló. Su eliminación requiere confirmación que advierte de
esa posibilidad. La recuperación de esos casos excepcionales requeriría acceso
técnico autorizado al almacenamiento privado; no hay una función que dé por
válido un archivo cuya publicación no se pudo completar.

### Exportación y privacidad

Elige **solo almacenamiento local autorizado, nunca nube**. La app muestra
esta advertencia antes de cada selección. El selector de Android puede ofrecer
proveedores remotos de otras aplicaciones: `ACTION_CREATE_DOCUMENT` **no permite
demostrar que cualquier destino elegido sea local**. Si no puedes verificar
el destino, cancela. No hay exportación automática ni transmisión propia de la
app. El permiso de escritura es el de la selección explícita; no se conserva
un permiso persistente ni se inicia ninguna sincronización.

La exportación copia bytes sin recodificar ni alterar el original privado.
Si falla, este se conserva; el proveedor puede haber dejado un documento
incompleto, que debes eliminar manualmente. Exportar el JSON de un MP4 cuyo
JSON no se pudo guardar muestra error y no afecta al vídeo.

`android:allowBackup="false"` y exclusiones de extracción para backup en nube
y transferencia entre dispositivos protegen los originales de las rutas de
backup estándar. No sustituyen la seguridad del dispositivo, ni controlan
copias de documentos que el usuario ya haya exportado.

**Desinstalar la app o borrar sus datos elimina los originales privados.**
Antes, exporta manualmente MP4 y JSON a una carpeta local autorizada y transfiere
manualmente al PC autorizado, por ejemplo por USB. Comprueba allí reproducción,
integridad y metadatos antes de borrar el original. No uses servicios de nube.

## Pruebas y estado de validación

Se añadieron pruebas JVM puras:

- `RecordingGateTest`: permisos lógicos de inicio (foreground/cámara lista),
  exclusión de exportación, inicio/parada, parada antes de Start, rechazo de
  callbacks obsoletos y bloqueo hasta el Finalize de la sesión correcta.
- `RecordingFilesTest`: nombres únicos, publicación exclusivamente explícita,
  JSON separado, errores/limpieza, protección ante archivos ajenos, colisión de
  nombres, conservación del vídeo si falla JSON y pendientes no publicados.
- `VideoFileMetadataTest`: interpretación de dimensiones/rotación del MP4,
  valores ausentes, inválidos y fuera de rango, sin inventar datos.

Validación ejecutada en Windows x64 el 2026-10-28, con JDK 17 y SDK 35:

- `:app:assembleDebug :app:testDebugUnitTest :app:lintDebug`: **BUILD SUCCESSFUL**.
- **16 tests JVM superados**, sin fallos, errores ni omisiones (8 archivos,
  4 estado de grabación, 4 metadatos). No se ha medido cobertura.
- Lint: **0 errores y 16 advertencias**: 8 versiones más recientes disponibles,
  1 icono propio pendiente, 1 sugerencia KTX y 6 de internacionalización.
  Se mantienen las versiones fijadas para esta compilación; no se han ocultado
  advertencias ni creado una baseline.
- APK generada, firma v2 comprobada con `apksigner`; sin permisos de Internet ni
  micrófono. AndroidX añade un permiso interno de receptor no exportado.
- Revisión independiente QA estática del flujo de grabación, archivos y
  privacidad: sin hallazgos bloqueantes. No equivale a validación física.
- Se corrigieron los errores de compilación de metadatos y se sustituyó una
  consulta experimental de cámara por filtrado de `availableCameraInfos`,
  sin desactivar las comprobaciones lint.

Persiste un aviso de herramientas SDK (lector XML hasta versión 3 frente a
XML versión 4), sin bloquear la compilación. En el primer empaquetado no se
pudieron eliminar símbolos de bibliotecas JNI de imagen/superficie; se
empaquetaron intactas. No se han suprimido los avisos.
No hay ningún móvil conectado por adb en esta validación. No se ha probado
la aplicación en emulador ni en dispositivo físico.

### Pruebas físicas pendientes (móvil aún desconocido)

- Instalación/inicio API 26 y API 35; UI con barras del sistema, recortes,
  tamaños pequeños y rotación. Revisar también pantalla horizontal.
- Permiso concedido, denegado, denegado permanentemente y revocado en Ajustes.
- Cámara trasera ocupada/no disponible, errores y recuperación por reintento.
- FHD y fallback en dispositivos sin FHD; verificar que la calidad mostrada y
  los datos conocidos del JSON corresponden al stream. Medir fps efectivos
  fuera de la app; comprobar MP4 sin audio ni overlays.
- Inicio/parada rápidos y repetidos; parar antes de Start; Home, bloqueo,
  rotación y regreso rápido mientras se espera Finalize. No debe empezar otra
  grabación automáticamente ni antes de finalizar la anterior.
- Exportación MP4/JSON a un destino local, cancelación, falta de selector,
  fallo de escritura/proveedor y poco espacio en destino. Verificar UI fluida
  y originales intactos; recrear Activity durante selector y copia.
- Espacio interno por debajo del umbral, agotamiento durante grabación y límite
  de tamaño. Comprobar mensajes, limpieza y conservación de otros vídeos.
- Muerte forzada del proceso: pendientes separados sin publicación automática;
  revisar confirmación de borrado y conservación de vídeos ya finalizados.
- Borrado confirmado/cancelado, exclusión durante exportación, reproducción de
  copia USB en PC autorizado y verificación de exclusión de backups/transfer.

Las pruebas JVM no sustituyen estas comprobaciones de CameraX y lifecycle real.
