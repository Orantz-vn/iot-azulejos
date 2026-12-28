# Plan: inspeccion de varios azulejos en una linea de transporte

## Objetivo para la siguiente IA

Modificar el programa existente para que una camara que ve una cinta con cinco
o seis filas pueda localizar y evaluar **cada azulejo visible por separado**,
en Android y en Raspberry Pi. El resultado debe identificar cada pieza como
`BUENO`, `ROTO` o `INDETERMINADO`, mostrar su posicion y evitar que un fallo de
camara, una zona vacia o una prediccion dudosa se presente como pieza buena.

La inspeccion es visual y de aviso. Este alcance **no incluye accionar,
detener ni controlar maquinaria**.

## Instrucciones de trabajo para la IA

1. Leer este plan y revisar el codigo vigente antes de editarlo. Mantener los
   patrones, validaciones y pruebas del proyecto.
2. Implementar por fases, con cambios pequenos y pruebas focalizadas. Actualizar
   la documentacion directamente relacionada.
3. No reutilizar scripts, modelos, pesos, etiquetas automaticas ni datasets de
   experimentos multipieza que fueron retirados o invalidados.
4. No entrenar ni declarar util un modelo hasta disponer de imagenes autorizadas
   con anotaciones humanas exhaustivas y un conjunto de prueba independiente.
   Si faltan datos o medidas de la linea, dejar ese bloqueo visible y preguntar
   por la informacion imprescindible; no inventarla.
5. No subir imagenes de la fabrica, credenciales, videos ni modelos a servicios
   externos. No incluir secretos en codigo, APK, configuraciones versionadas ni
   registros.
6. Mantener Telegram desactivado por defecto, limitarlo a avisos de texto y no
   habilitar avisos operativos hasta superar los criterios de validacion.
7. No cambiar el estado DEMO a operativo ni presentar metricas sinteticas como
   resultados reales.

## Situacion actual verificada

- **Android**: `InspectionActivity` toma imagenes con CameraX, aplica una sola
  ROI dibujada a mano, recorta esa zona y ejecuta `ClasificadorAzulejos`.
  `Preprocesado` convierte el recorte en 224x224 y el modelo entrega una unica
  probabilidad para bueno/defectuoso. `GestorEpisodios` mantiene una racha
  global; no asigna resultados a piezas individuales. La pantalla actual es
  una DEMO.
- **Raspberry Pi**: `TileDetector` recorta una ROI rectangular configurada y
  llama una vez al predictor por fotograma. `InspectionCoordinator` coordina
  una sola secuencia de predicciones con un `EpisodeManager` global. La
  configuracion actual solo admite una ROI.
- **Modelo TFLite actual**: MobileNetV3Small, entrada `[1,224,224,3]`,
  salida `[1,2]`, clases `bueno` y `defectuoso`. Su contrato exige que la ROI
  contenga un unico azulejo. Esta marcado `DEMO_NO_VALIDADO`; no es un detector
  de objetos ni sabe responder "no hay azulejo".
- **Datos**: la documentacion registra 1.671 recortes historicos, solo cuatro
  defectuosos en validacion y ninguna prueba independiente. La auditoria
  historica no acredito exhaustividad de las cajas: una imagen podia quedar
  aceptada sin anotar todos los azulejos visibles. El directorio `data/` no
  esta presente en la copia de trabajo actual. No se debe suponer que los
  originales, videos o anotaciones citados sigan disponibles.
- `entrenamiento/dataset/localizador.py` es un prototipo clasico por umbral y
  morfologia, no una solucion validada para esta cinta.
- El trabajo multipieza anterior se retiro en diciembre de 2026; sus scripts,
  modelos y anotaciones automaticas no son una base confiable. `PROYECTO.md`
  conserva el historial y los motivos del bloqueo.
- El usuario ya ha probado la APK DEMO en un Samsung A20 con Android 11. Esto
  confirma que esa APK se instala y se abre, no que la inspeccion sea precisa
  ni que el telefono pueda procesar una linea a la velocidad requerida.
- El modelo exacto de Raspberry Pi, la camara industrial, la lente, la
  iluminacion y la velocidad real de cinta aun no estan especificados.

## Comportamiento requerido

1. Analizar el fotograma completo o la zona de la cinta calibrada; no pedir una
   ROI manual por pieza.
2. Localizar todas las instancias de azulejo visibles en las cinco o seis
   filas. Cada resultado representa una pieza, con caja o mascara, fila/carril,
   confianza y estado individual.
3. Clasificar cada pieza. Una zona vacia, pieza parcialmente visible,
   oclusion, perdida de fotograma, confianza insuficiente o fallo de inferencia
   produce `INDETERMINADO`/estado de error, nunca `BUENO`.
4. No dar un solo resultado para un fotograma con varias piezas. Dibujar las
   detecciones y su estado sobre la vista previa; mostrar contadores por fila y
   la latencia/FPS efectivos.
5. Si una pieza aparece en varios fotogramas, asociar sus observaciones a una
   misma identidad temporal y emitir como maximo un evento de defecto por
   pieza. La evidencia de una pieza no debe confirmar, rearmar ni ocultar el
   resultado de otra.
6. Funcionar con video local para desarrollo y con camara en vivo. Permitir
   calibrar/guardar la geometria de la cinta. Si la geometria cambia, requerir
   recalibracion explicita y mostrar error.
7. Android y Raspberry deben compartir un contrato versionado de modelo,
   preprocesado, coordenadas y resultados; verificar SHA-256 y compatibilidad
   antes de inferir. No duplicar semanticas divergentes en Kotlin y Python.
8. El uso de Telegram sigue siendo opcional. Cuando se habilite tras validacion,
   el aviso de texto debe identificar fila/posicion, hora, estado y confianza,
   sin enviar imagenes ni tokens.

## Arquitectura que se debe evaluar

No escoger la arquitectura solo por comodidad de entrenamiento. Preparar un
benchmark local con datos representativos antes de fijar el modelo:

- **Opcion de referencia**: detector de instancias sobre el fotograma que
  localice cada azulejo, seguido de un clasificador por recorte de pieza.
- **Alternativa**: detector de una etapa que devuelva una deteccion por pieza
  con clase `BUENO` o `ROTO`.
- Si las roturas son grietas, desconchados o fragmentos pequenos, evaluar si la
  resolucion permite verlos. Puede requerirse un modelo de deteccion de danos,
  segmentacion o analisis de recortes de mayor resolucion; clasificar el azulejo
  completo a 224x224 puede eliminar el detalle necesario.
- Dado que hay cinco/seis carriles relativamente estables, se puede evaluar
  calibracion por carriles/poligonos como ayuda de localizacion o comprobacion.
  No debe sustituir la deteccion de instancias si la posicion, separacion o
  alineacion de las piezas varia.
- Medir cada opcion en Android y en el modelo concreto de Raspberry antes de
  decidir. La cuantizacion solo se acepta tras comparar falsos negativos,
  falsos positivos y paridad con el modelo de referencia.

La salida comun de aplicacion deberia normalizar cada deteccion, aunque el
formato interno del modelo se decida en el benchmark:

```text
TileDetection:
  bbox_normalizada: [x_min, y_min, x_max, y_max]
  fila: identificador de carril o desconocido
  clase: BUENO | ROTO | INDETERMINADO
  confianza_localizacion: [0, 1]
  confianza_estado: [0, 1] o desconocida
  track_id: identidad temporal, si se pudo asociar
```

El contrato del modelo debe especificar como minimo: version y SHA-256,
plataformas/runtime probado, forma y tipo de entrada/salida, orden de color,
normalizacion, letterbox/recorte, convención de coordenadas, clases, NMS u otro
postprocesado, umbrales calibrados, estado de validacion y limitaciones. No
copiar sin cambios el contrato DEMO de dos clases.

## Datos y anotaciones que hacen falta

Antes de entrenar, localizar o capturar material autorizado de la **misma
linea**, camara, lente e iluminacion previstas:

- Fotogramas completos de la cinta con las cinco/seis filas, incluyendo cinta
  vacia,   piezas buenas, piezas rotas, filas incompletas, sombras, reflejos,
  suciedad, cambios de iluminacion, piezas en bordes y piezas parcialmente tapadas.
- Videos de la velocidad normal y de los extremos previstos de produccion.
  Registrar resolucion, FPS, velocidad de cinta, fecha/sesion, camara,
  iluminacion y, si existe, encoder.
- Anotar manualmente **todas** las piezas visibles en cada imagen (cajas o
  mascaras) y su estado. Revisar de forma separada las piezas parciales,
  piezas pegadas/solapadas, huecos, bordes, grietas y fragmentos sueltos.
  Documentar que se considera exactamente "roto".
- Marcar como desconocido/ocluido aquello que no pueda juzgarse; no forzar
  bueno/roto. Conservar procedencia, version de anotacion y hash de archivos.
- Revisar exhaustividad por imagen antes de permitir entrenamiento. Una etiqueta
  automatica, prediccion de otro modelo o recorte sin fotograma completo no
  demuestra que todas las piezas visibles esten anotadas.
- Separar train/validacion/prueba por video, dia/sesion, lote y, cuando sea
  posible, azulejo fisico; nunca repartir fotogramas vecinos del mismo azulejo
  entre particiones. Crear una prueba independiente de produccion que no se use
  para ajustar umbrales.

Si faltan las imagenes completas y los defectos reales, el siguiente paso es
capturar y anotar datos; no crear una APK que parezca diagnosticar roturas.

## Informacion que debe obtenerse antes de cerrar el diseno

No asumir respuestas. Confirmar con el usuario/instalador:

- Camara mirando desde arriba o en angulo; modelo, resolucion, lente, distancia,
  orientacion y campo de vision que cubre todo el ancho de la cinta.
- Dimensiones de azulejo, ancho de la cinta, numero real de filas (cinco o
  seis), separacion, rotacion y posibilidad de contacto/solapamiento.
- Velocidad minima/maxima de cinta, cadencia de piezas, direccion de avance y
  tiempo/espacio disponible para detectar cada pieza. Indicar si hay encoder.
- Iluminacion disponible, reflejos, polvo, vibraciones y tamano minimo de rotura
  que debe detectarse. Comprobar que ese defecto ocupa suficientes pixeles.
- Definicion de "roto" y severidad; objetivo aceptable de falsos positivos y,
  especialmente, falsos negativos. Estos limites deben acordarse antes de
  evaluar la prueba independiente.
- Modelo exacto de Raspberry Pi, RAM, sistema operativo, acelerador si existe,
  y si Android (Samsung A20) es una alternativa de ejecucion, monitor o ambos.
- Comportamiento cuando haya una fila sin piezas, una fila desaparezca, el
  encuadre cambie o la camara se obstruya.

## Fases de implementacion

### Fase 0 - Requisitos y viabilidad optica

- Medir encuadre y pixels por azulejo para la camara real y las seis filas.
- Estimar FPS/exposicion necesarios a partir de velocidad, longitud visible y
  tamano minimo de rotura. Revisar desenfoque de movimiento e iluminacion.
- Definir estados y limites de decision con el usuario. Si la camara no resuelve
  el defecto minimo, detener el desarrollo de modelo y proponer ajustar optica,
  distancia o iluminacion.

### Fase 1 - Captura y auditoria del dataset

- Implementar/adaptar captura local y un formato de anotacion exhaustiva
  versionado con cajas/mascaras, estado, fila y metadatos.
- Añadir auditoria que compruebe archivos, coordenadas, clases, objetos fuera de
  imagen, cajas duplicadas, imagenes vacias y completitud revisada por persona.
- Crear un visor para comprobar que cada fotograma conserva contexto y que
  ninguna pieza visible queda sin revisar.
- Solo habilitar entrenamiento cuando la auditoria y la revision humana lo
  permitan expresamente.

### Fase 2 - Benchmark de modelo

- Comparar detector de piezas + clasificador con un detector conjunto y, si
  hace falta, segmentacion/deteccion de dano a mayor resolucion.
- Usar conjuntos separados por sesion/video y prueba independiente. Reportar
  metricas por pieza, por fila, por tipo/tamano de rotura y condiciones de
  captura.
- Comparar FP32 e INT8 solo en hardware objetivo; medir carga del modelo,
  latencia p50/p95, throughput, memoria, uso de CPU, temperatura y fotogramas
  perdidos.
- Registrar modelo elegido, licencia/dependencias, preprocesado y resultados
  reproducibles. Si no cumple los limites acordados, mantener estado DEMO.

### Fase 3 - Pipeline Raspberry Pi

- Evolucionar `raspberry/src/detector.py` de una ROI a una interfaz que procese
  el fotograma completo y devuelva una lista de detecciones.
- Evolucionar `predictor_tflite.py`, `configuracion_inspeccion.py` e
  `iniciar_inspeccion.py` para cargar/validar el contrato nuevo y calibracion de
  la cinta, manteniendo `--check` sin abrir camara ni cargar dispositivos.
- Sustituir la racha global de `eventos_defecto.py` por evidencia y eventos por
  pieza/track. Un frame sin detecciones no significa que todas las piezas sean
  buenas.
- Actualizar `visor_detector.py` para dibujar cajas, carriles, IDs y estados;
  permitir probar videos y mostrar errores de forma explicita.
- Mantener la camara liberada ante error/parada y acotar colas para no procesar
  resultados atrasados como si fueran actuales.

### Fase 4 - Pipeline Android

- Evolucionar `InspectionActivity.kt` de un unico recorte y una miniatura a
  detecciones multiples por fotograma, sin bloquear UI ni retener `ImageProxy`.
- Reemplazar o versionar `ClasificadorAzulejos.kt` y el contrato/activos de
  `app/src/main/assets/`; comprobar dimensiones, tipos, etiquetas y SHA-256 al
  arrancar.
- Ampliar `Preprocesado.kt` solo segun el contrato validado. Mantener paridad de
  color, geometria, normalizacion y coordenadas con Python.
- Sustituir la ROI unica de `RoiOverlay.kt` por vista de calibracion/detecciones
  y dibujar una etiqueta por pieza. `GestorEpisodios.kt` debe gestionar pistas
  por pieza, no una racha global.
- Medir el Samsung A20 con la resolucion/velocidad reales. Mantener
  `STRATEGY_KEEP_ONLY_LATEST` o una politica explicita de cola acotada; nunca
  mostrar resultados viejos como estado actual.
- Telegram se conserva desactivado por defecto y texto-only; cada aviso debe
  tener deduplicacion por pieza/evento, no por un episodio global de la escena.

### Fase 5 - Pruebas integradas y despliegue controlado

- Ejecutar los mismos fotogramas golden en Python y Android y comparar
  detecciones, estados, coordenadas y confianza dentro de tolerancias definidas.
- Probar cinta vacia, 1-6 filas, varias piezas defectuosas simultaneas, sin
  defectos, bordes, solapamiento, cambios de iluminacion, movimiento rapido,
  camara desconectada, perdida de modelo, inferencia lenta y detencion.
- Probar secuencias de video completas para comprobar que cada pieza genera
  como maximo un aviso y que las piezas adyacentes no se mezclan.
- Hacer una prueba en sombra: mostrar resultados a un operador sin accionar
  maquinaria. Revisar falsos positivos/negativos contra inspeccion humana.
- Solo emitir avisos reales tras aprobacion expresa y superar todos los
  criterios; nunca conectar un actuador dentro de este alcance.
- Documentar instalacion, configuracion, calibracion, actualizacion, rollback,
  logs, tratamiento de errores y procedimiento de parada segura.

## Modulos y pruebas a revisar

### Raspberry y entrenamiento

- `raspberry/src/detector.py`
- `raspberry/src/predictor_tflite.py`
- `raspberry/src/coordinador_inspeccion.py`
- `raspberry/src/configuracion_inspeccion.py`
- `raspberry/src/eventos_defecto.py`
- `raspberry/src/iniciar_inspeccion.py`
- `raspberry/src/visor_detector.py`
- `entrenamiento/dataset/entrenar_clasificador_tflite.py`
- `entrenamiento/dataset/recortes.py`
- Nuevos modulos/tests de anotacion exhaustiva, detector multipieza, tracking,
  entrenamiento/exportacion y contrato, segun la arquitectura seleccionada.
- Regresion de `tests/test_detector.py`, `tests/test_predictor_tflite.py`,
  `tests/test_coordinador_inspeccion.py`, `tests/test_eventos_defecto.py`,
  `tests/test_configuracion_inspeccion.py` y los tests de entrenamiento.

### Android

- `android/app/src/main/java/es/iot/azulejos/inspeccion/InspectionActivity.kt`
- `ClasificadorAzulejos.kt`, `Preprocesado.kt`, `RoiOverlay.kt` y
  `GestorEpisodios.kt`
- `android/app/src/main/assets/contrato.json` y el modelo exportado
- Tests existentes `PreprocesadoTest`, `GestorEpisodiosTest` y nuevos tests de
  contrato, multiples detecciones, coordenadas, asociaciones de pistas y cola
  de fotogramas.

La IA debe buscar llamadas adicionales antes de editar y mantener consistentes
todos los consumidores del formato de resultado.

## Criterios de aceptacion (bloquean puesta en produccion)

- Cada azulejo visible y evaluable tiene exactamente un resultado por pieza; no
  se devuelve un unico veredicto para la escena completa.
- La localizacion cubre las cinco/seis filas y los bordes del campo calibrado.
  Las piezas parciales o tapadas y los estados desconocidos no se etiquetan
  como buenas.
- La prueba independiente, revisada por personas, alcanza los limites de
  deteccion, falsos negativos y falsas alarmas acordados antes de medir.
- No hay fuga de fotogramas/piezas entre particiones ni datos de entrenamiento
  sin procedencia/revision.
- El throughput sostenido cumple la velocidad real de cinta en Raspberry y en
  el Samsung A20 si se exige ese dispositivo; no se acumulan fotogramas viejos
  ni se pierden piezas silenciosamente.
- Python y Android cargan el mismo contrato/modelo compatible y coinciden en
  pruebas golden dentro de la tolerancia acordada.
- Camara, modelo, ROI/calibracion, falta de luz, baja confianza y errores de
  inferencia se muestran como error/indeterminado, nunca como "bueno".
- Alertas, si se habilitan, son por pieza, deduplicadas, texto-only y probadas
  sin enviar imagenes ni activar maquinaria.

Hasta que se cumplan los criterios y se validen en la linea real, la aplicacion
y el sistema Raspberry deben seguir etiquetados como DEMO/no validados.
