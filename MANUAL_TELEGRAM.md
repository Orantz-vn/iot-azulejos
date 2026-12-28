# Telegram: crear el bot y comprobar una alerta

Este manual permite crear un bot exclusivo para el proyecto y comprobar que un
mensaje llega al teléfono. La prueba envía **solo texto de ensayo**: no usa la
cámara, no necesita el modelo y no transmite imágenes industriales.

No hay que instalar un servidor de Telegram: el programa Python realiza
peticiones HTTPS salientes para las alertas y los botones limitados de pausa y
reanudación. No se necesitan puertos entrantes ni webhook.

## 1. Crear el bot en Telegram

1. Instala Telegram en el teléfono e inicia sesión.
2. Abre el [BotFather oficial](https://t.me/BotFather). Comprueba que sea
   exactamente `@BotFather`, no otro bot con un nombre parecido.
3. Envía `/newbot`.
4. Elige un nombre visible, por ejemplo `Alertas de azulejos`.
5. Elige un nombre de usuario disponible que termine en `bot`.
6. BotFather devolverá un **token**. Es la contraseña del bot: no lo pegues en
   este chat, en código, capturas, repositorios ni documentos compartidos.
7. Abre el enlace a tu nuevo bot y pulsa **Iniciar / Start**.
8. En ese chat privado, envía exactamente `PRUEBA AZULEJOS`.

El asistente de prueba solo identifica el chat y envía un texto de ensayo.
Los botones de control estarán operativos cuando el integrador inicie también
el receptor de controles descrito en la sección 7. Usa un chat privado
autorizado, no un grupo.

## 2. Comprobar el entorno del proyecto

Abre una terminal **PowerShell** en VS Code, situada en la raíz del proyecto.
El proyecto ya dispone de `.venv`. Comprueba su Python y la dependencia HTTP:

```powershell
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -c "import requests; print('requests disponible')"
```

Si el segundo comando falla específicamente con `No module named 'requests'`,
instala únicamente esa dependencia en el entorno virtual:

```powershell
& .\.venv\Scripts\python.exe -m pip install requests
```

Para esta prueba no hacen falta OpenCV, LiteRT, SAM ni descargar modelos.
No instales paquetes globalmente. Estas instrucciones son para el PC Windows
actual; en Raspberry Pi hay que comprobar por separado Python, arquitectura y
dependencias antes del despliegue.

## 3. Ejecutar el archivo de prueba

Los scripts antes incluidos en este manual están reunidos en
[probar_telegram.py](probar_telegram.py). Ejecuta:

```powershell
& .\.venv\Scripts\python.exe .\probar_telegram.py
```

El asistente te guiará:

1. **Token:** cuando lo pida, pega el token de BotFather y pulsa Enter.
   La entrada es oculta: no verás los caracteres. No tienes que editar el archivo
   ni configurar variables de entorno.
2. **Consulta de chats:** el asistente consulta `getUpdates` directamente a
   Telegram y muestra los identificadores de chats privados donde aparezca
   `PRUEBA AZULEJOS`. No usa bots intermediarios.
3. **Destino:** escribe tu chat ID autorizado de entre los candidatos.
   Es numérico, no el nombre de usuario ni el token. Si no reconoces tu chat,
   cancela con Ctrl+C: **no elijas uno al azar**.
4. **Confirmación:** comprueba el destino y escribe exactamente `ENVIAR`.
   Cualquier otra respuesta cancela sin enviar el mensaje.
5. **Comprobación:** abre el chat del bot en el teléfono y comprueba que aparece:
   `PRUEBA AZULEJOS: envio de alertas operativo. No es un defecto real.`

**La consulta contacta Telegram y la confirmación envía un mensaje real**, pero
no se transmite ninguna foto. El token solo se mantiene en memoria durante la
ejecución: no se escribe en archivos ni se guarda en variables de entorno.
Ejecuta en una terminal normal, no en la consola de depuración o de salida.
No actives depuración HTTP. Si copiaste el token, limpia el portapapeles.

Si aparecen varios chats que no puedes identificar, utiliza un bot exclusivo
para la prueba. Otro consumidor de actualizaciones o un webhook activo puede
impedir obtener el mensaje. No cambies la configuración de un bot compartido o
de producción. Esta consulta de alta no inicia la recepción de controles; los
botones limitados de pausa y reanudación requieren la integración descrita en
la sección 7.

## 4. Interpretar el resultado y proteger el token

- La terminal debe indicar `Telegram acepto el mensaje...`.
- Comprueba visualmente el mensaje en Telegram: la respuesta de la API significa
  que Telegram aceptó el envío, **no que el operario lo haya leído**.
- Si aparece en el chat pero no hay notificación sonora, revisa silencio,
  permisos de notificación y modo no molestar del teléfono.
- Cada ejecución usa un evento distinto y puede generar otro aviso.
- El módulo reintenta fallos transitorios hasta tres veces por defecto; un
  timeout ambiguo puede causar duplicados.

Esta prueba no valida detección de defectos, latencia industrial ni
funcionamiento en Raspberry Pi. No persiste la configuración del servicio:
las alertas integradas seguirán usando `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID`.

El token en memoria sigue siendo accesible para usuarios con privilegios sobre
el equipo. Para un servicio permanente, utiliza el archivo protegido descrito
en la sección 6 y valida los permisos durante la fase de despliegue.
Si el token se expone, revócalo o regénéralo desde BotFather.

Si ya configuraste variables con la versión anterior del manual, puedes
eliminarlas de aquella terminal o cerrarla:

```powershell
Remove-Item Env:\TELEGRAM_BOT_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:\TELEGRAM_CHAT_ID -ErrorAction SilentlyContinue
```

## 5. Problemas habituales

| Resultado | Comprobación |
|---|---|
| HTTP 401 | Token incorrecto o revocado; vuelve a introducirlo desde BotFather. |
| HTTP 400 al enviar | Revisa el chat ID y que hayas pulsado Start en el bot correcto. |
| HTTP 403 | El bot puede estar bloqueado o no tener permiso para escribir al destino. |
| HTTP 409 al consultar | Puede haber otro consumidor o un webhook activo; usa un bot exclusivo. |
| HTTP 429 | Deja de repetir la prueba y espera antes de reintentar. |
| Error de red o TLS | Revisa conexión, fecha, certificados y proxy; no desactives TLS. |
| No aparecen chats | Envía otra vez el texto exacto al bot correcto; las actualizaciones antiguas pueden haber expirado o haber sido consumidas. |
| No hay entrada oculta | Ejecuta el archivo desde la terminal PowerShell, no desde una consola de salida. |
| No existe el ejecutable de `.venv` | Este manual presupone el entorno del proyecto actual; no continúes con instalaciones globales. |

Para comprobar únicamente la lógica local, sin contactar Telegram:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 6. Configuración futura en producción: Raspberry Pi

La plantilla [telegram.env.example](telegram.env.example) contiene las variables
de configuración sin secretos. **No pongas credenciales reales en la plantilla.**
El módulo no lee archivos `.env` automáticamente: en producción será `systemd`
quien cargue el archivo mediante `EnvironmentFile`.
El asistente de prueba sigue pidiendo las credenciales de forma interactiva.

Esta sección prepara la configuración; no instala ni activa el detector.
Todavía hay que definir y validar su servicio, usuario sin privilegios,
dependencias compatibles con la Raspberry e integración con el detector.

### 6.1. Instalar el archivo protegido

Los siguientes comandos son para una terminal **Linux en la Raspberry Pi**,
no para PowerShell. Ejecútalos desde la raíz de la copia del proyecto en la Pi,
con la plantilla disponible:

```bash
sudo install -d -o root -g root -m 700 /etc/iot-azulejos
sudo test ! -e /etc/iot-azulejos/telegram.env && sudo install -o root -g root -m 600 telegram.env.example /etc/iot-azulejos/telegram.env
sudo nano /etc/iot-azulejos/telegram.env
```

El segundo comando solo crea el archivo si todavía no existe; no sobrescribe
una configuración previa. Si ya existe, edítalo conservando sus valores.
Si algún comando falla por otro motivo, resuelve el error antes de continuar.

Dentro del editor, completa:

- `TELEGRAM_ALERTS_ENABLED`: ahora debe permanecer en `false`. Solo cámbialo a
  `true` después de integrar y validar el detector/modelo; habilitarlo permite
  enviar alertas reales al chat configurado. No se recomienda activarlo para el
  baseline experimental actual.
- `TELEGRAM_BOT_TOKEN`: token del bot exclusivo autorizado.
- `TELEGRAM_CHAT_ID`: identificador numérico del destino autorizado, comprobado
  durante el alta del bot. No uses un nombre de usuario.
- `TELEGRAM_ALERT_STATE_PATH` (opcional): ruta absoluta del archivo local para
  persistir la pausa y el cursor de controles. Si se deja vacío, se usa
  `~/.local/state/iot-azulejos/telegram-alerts.json` dentro del hogar del usuario
  del servicio. El programa crea el directorio con permisos `700` y el archivo
  con permisos `600` en Linux; si el directorio ya existe, debe tener permisos
  `700`. No guardes esta ruta en un directorio compartido.

Conserva una asignación por línea, sin `export` ni espacios alrededor de `=`.
No pegues el token en comandos, chats ni documentos: evita que quede en el
historial de la terminal. Protege también cualquier copia de respaldo o
archivo temporal del editor.

Confirma propietario y permisos sin mostrar el contenido:

```bash
sudo chown root:root /etc/iot-azulejos /etc/iot-azulejos/telegram.env
sudo chmod 700 /etc/iot-azulejos
sudo chmod 600 /etc/iot-azulejos/telegram.env
sudo stat -c '%a %U:%G %n' /etc/iot-azulejos /etc/iot-azulejos/telegram.env
```

El resultado esperado es `700 root:root` para el directorio y `600 root:root`
para el archivo. El archivo queda fuera del proyecto. Las reglas de
[.gitignore](.gitignore) excluyen el nombre `telegram.env` y algunas copias
habituales si se crean accidentalmente dentro del proyecto; esto no cifra los
secretos ni protege archivos ya versionados.

### 6.2. Cargarlo desde el servicio

Cuando exista la unidad de sistema del detector, añade un complemento a ese
servicio. En este ejemplo su nombre futuro es `iot-azulejos.service`; sustitúyelo
si el despliegue adopta otro nombre:

```bash
sudo systemctl edit iot-azulejos.service
```

Introduce:

```ini
[Service]
EnvironmentFile=/etc/iot-azulejos/telegram.env
```

No escribas el token en la unidad. Tampoco añadas un guion delante de la ruta:
el archivo es obligatorio y su ausencia debe impedir el arranque.
El administrador de servicios del sistema lee el archivo como root y pasa las
variables al proceso; **Python debe ejecutarse con un usuario sin privilegios**,
no con root. Este esquema no corresponde a una unidad `systemctl --user`.

El detector debe crear el emisor con `TelegramAlerter.from_environment()`.
Antes debe comprobar `telegram_alerts_enabled_from_environment()` y crear el
emisor/iniciar los controles solo si devuelve `true`. El interruptor acepta
`true`/`false` (también `1`/`0`, `yes`/`no` y `on`/`off`); un valor inválido
produce un error explícito. `from_environment()` rechaza la creación si el
interruptor está desactivado o faltan credenciales. Alertas activas por omisión
se decidirá al integrar un detector y un modelo validados; la plantilla actual
usa `false` para impedir envíos prematuros.

Cuando el servicio y el detector estén preparados y su arranque autorizado:

```bash
sudo systemctl daemon-reload
sudo systemctl restart iot-azulejos.service
sudo systemctl is-active iot-azulejos.service
```

Un estado activo no demuestra que Telegram funcione ni que un aviso llegue al
operario. Programa una prueba explícita de **solo texto de ensayo**, confirma
su recepción en el chat autorizado y comprueba fallos de red en la Raspberry.
No ejecutes estos pasos para activar un detector que aún no se haya validado.

### 6.3. Renovación y límites de protección

- Para cambiar token o destino, edita el archivo protegido y reinicia el
  servicio autorizado. Cambiar solo el archivo no actualiza un proceso en marcha.
- Si el token se expone, revócalo o regénéralo en BotFather; no basta con borrar
  el archivo que lo contenía.
- No uses comandos que impriman el archivo o el entorno completo del proceso,
  ni actives depuración HTTP. Los logs nunca deben incluir credenciales.
- El archivo no está cifrado. Root y otros procesos con permisos suficientes
  pueden acceder al secreto o al entorno; usa una cuenta dedicada para el
  detector y protege el dispositivo y sus copias de seguridad.
- Estas variables no autorizan ni activan el envío de fotografías.
  Cualquier envío de imágenes debe respetar la aprobación de privacidad
  vigente y ser solicitado explícitamente por el detector.

Esta configuración queda documentada, pero **no se ha instalado ni probado en
una Raspberry Pi y no completa las fases 4 ni 5**.

## 7. Controles de pausa y reanudación

Cada alerta incorpora botones **Ya lo sé / pausar 30 min** y **Reanudar avisos**.
El bot responde en Telegram cuando cambia el estado: confirma la pausa e indica
la hora local de vencimiento, la reanudación manual o la reanudación automática
al cumplirse 30 minutos. La pausa afecta a todos los avisos de defectos enviados
por Telegram; **no detiene la detección local**. Los defectos ocurridos durante
la pausa no se acumulan ni generan un resumen posterior.

Los botones solo se aceptan desde el chat privado y el usuario cuyo identificador
coincide con `TELEGRAM_CHAT_ID`. No uses un grupo para estos controles. La pausa
y su vencimiento se guardan en el archivo local indicado arriba para conservar
los 30 minutos pendientes tras un reinicio. Si el reloj del dispositivo no está
ajustado, la hora mostrada y el vencimiento pueden no corresponder al tiempo real.
Un archivo de estado ilegible o inválido produce un error explícito; no se
reactivan avisos silenciosamente.

Para recibir los botones, el integrador debe mantener activo
`TelegramAlerter.run_control_loop(stop_event)` en un hilo de control del proceso,
además de invocar `send_alert(...)` para los defectos. Debe señalar la parada
ordenada con `stop_event` y llamar a `close()` al cerrar el emisor. El bucle usa
`getUpdates` por HTTPS saliente: no abre puertos ni configura un webhook. El bot
debe ser exclusivo de este proceso; no ejecutes simultáneamente otro lector de
actualizaciones, el asistente de prueba u otro servicio sobre el mismo bot.
Si Telegram no está disponible, los errores de recepción/confirmación se anotan
en el log; el aviso de estado pendiente se conserva para reintentar. Esto no
garantiza la entrega de una alerta durante un fallo de red.

El módulo y las pruebas simuladas implementan estos controles, pero aún no están
conectados al detector ni probados en Telegram real o en Raspberry Pi. Existe un
esqueleto de detector en `raspberry/src/detector.py`, pero no incluye un predictor real y
está deliberadamente separado de Telegram. No inicies el receptor de controles
en producción hasta completar esa integración y su validación operativa.

## 8. Demo de escritorio con vídeo (solo texto, opt-in)

`entrenamiento/demo_video_telegram.py` es una **DEMO en el PC** con el modelo A PyTorch
no validado y una ROI fija (detalles en [PROYECTO.md](PROYECTO.md)). Solo
contacta Telegram si se lanza con `--telegram`; sin esa opción no envía nada.
Con `--telegram` envía mensajes **reales de solo texto** al chat configurado:
sin fotos, sin botones de pausa, sin `getUpdates` ni controles remotos.
El texto no incluye imágenes, rutas ni nombres de vídeo.

Usa la configuración de entorno existente (`TELEGRAM_ALERTS_ENABLED`,
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`). Si ya están definidas en la terminal,
omite las tres primeras líneas. En PowerShell, en la **misma** terminal:

```powershell
.\cargar_token_telegram.ps1                   # token con entrada oculta, solo esta sesión
$env:TELEGRAM_CHAT_ID = Read-Host "Chat ID autorizado"
$env:TELEGRAM_ALERTS_ENABLED = "true"
.\.venv-sam\Scripts\python.exe -m src.demo_video_telegram --video "ruta\ensayo.mp4" --config "data\visor\roi-demo.json" --telegram
Remove-Item Env:\TELEGRAM_BOT_TOKEN, Env:\TELEGRAM_CHAT_ID, Env:\TELEGRAM_ALERTS_ENABLED -ErrorAction SilentlyContinue
```

No imprimas esas variables ni el entorno. La ventana muestra el estado real:
`ENVIANDO`, `ENVIADO` (la API aceptó; no implica lectura), `SUPRIMIDO`
(enfriamiento, por defecto 60 s y mínimo 30 s con `--enfriamiento`, o envío
anterior en curso), `FALLO` o `DESACTIVADO`. Un fallo nunca se presenta como
entregado. El envío no congela la ventana, pero al cerrarla la demo espera a
que termine el envío en curso mediante `shutdown(wait=True)`, antes de cerrar
la sesión HTTP. **No hay una cota absoluta de tiempo de cierre.** Los timeouts
de `requests` (conexión/lectura) no son un plazo total de la petición: una
respuesta lenta que siga entregando bytes (slow-drip) puede prolongarla, aunque
el número de intentos sea limitado. No se abandonan hilos ni sesiones para
aparentar un cierre acotado. No ejecutes a la vez otro proceso que use el bot.

Los fallos de lectura/validación y guardado de ROI en la demo se notifican como
`[ROI_LECTURA]` y `[ROI_GUARDADO]`, sin imprimir la excepción del visor, rutas,
nombres de archivo ni credenciales. Terminan con código distinto de cero, sin
inferencia ni envíos; se liberan los recursos abiertos. El visor independiente
conserva sus mensajes existentes.

## Referencias

- [Tutorial oficial: creación del bot y token](https://core.telegram.org/bots/tutorial).
- [API oficial: getUpdates](https://core.telegram.org/bots/api#getupdates).
- [API oficial: sendMessage](https://core.telegram.org/bots/api#sendmessage).
- [Emisor del proyecto](src/alertas_telegram.py).
- [Decisiones y estado del proyecto](PROYECTO.md).
