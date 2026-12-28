"""Envío de alertas de defectos confirmados mediante Telegram."""

import json
import logging
import math
import mimetypes
import os
import re
import stat
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


_API_URL = "https://api.telegram.org/bot{token}/{method}"
_MAX_PHOTO_BYTES = 10 * 1024 * 1024
_RETRYABLE_STATUSES = {408, 429}
_PAUSE_SECONDS = 30 * 60
_POLL_TIMEOUT_SECONDS = 25
_POLL_RETRY_SECONDS = 5
_LOGGER = logging.getLogger(__name__)


def telegram_alerts_enabled_from_environment() -> bool:
    """Lee el interruptor de alertas; por omisión permanece desactivado."""
    setting = os.environ.get("TELEGRAM_ALERTS_ENABLED", "false").strip().lower()
    if setting in {"true", "1", "yes", "on"}:
        return True
    if setting in {"false", "0", "no", "off"}:
        return False
    raise TelegramConfigurationError(
        "TELEGRAM_ALERTS_ENABLED debe ser true o false."
    )


class TelegramAlertError(RuntimeError):
    """Error seguro de configuración o entrega de una alerta Telegram."""


class TelegramConfigurationError(TelegramAlertError):
    """La configuración del bot no es válida o está incompleta."""


class TelegramDeliveryError(TelegramAlertError):
    """Telegram no confirmó la entrega de una alerta."""


class TelegramAlerter:
    """Envía texto y, opcionalmente, una imagen a un chat autorizado."""

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        cooldown_seconds: float = 60,
        max_attempts: int = 3,
        timeout: tuple[float, float] = (3, 10),
        session: requests.Session | None = None,
        control_session: requests.Session | None = None,
        state_path: Path | None = None,
        send_only: bool = False,
    ) -> None:
        """send_only=True: solo texto, sin botones, getUpdates ni estado persistente."""
        if not re.fullmatch(r"\d+:[A-Za-z0-9_-]+", token or ""):
            raise TelegramConfigurationError("El token de Telegram no es válido.")
        if not re.fullmatch(r"-?\d+", chat_id or ""):
            raise TelegramConfigurationError("TELEGRAM_CHAT_ID debe ser un identificador numérico.")
        if (
            isinstance(cooldown_seconds, bool)
            or not isinstance(cooldown_seconds, (int, float))
            or not math.isfinite(cooldown_seconds)
            or cooldown_seconds < 0
        ):
            raise TelegramConfigurationError("El enfriamiento no puede ser negativo.")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise TelegramConfigurationError("Se requiere al menos un intento de envío.")
        if (
            not isinstance(timeout, tuple)
            or len(timeout) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
                for value in timeout
            )
        ):
            raise TelegramConfigurationError("El timeout debe incluir dos valores positivos.")
        if not isinstance(send_only, bool):
            raise TelegramConfigurationError("send_only debe ser booleano.")

        self._token = token
        self._send_only = send_only
        self._chat_id = chat_id
        self._cooldown_seconds = cooldown_seconds
        self._max_attempts = max_attempts
        self._timeout = timeout
        self._session = session if session is not None else requests.Session()
        self._control_session = (
            control_session if control_session is not None else requests.Session()
        )
        self._state_path = (
            Path(state_path)
            if state_path is not None
            else Path.home()
            / ".local"
            / "state"
            / "iot-azulejos"
            / "telegram-alerts.json"
        )
        self._last_sent: dict[str, float] = {}
        self._paused_until: float | None = None
        self._update_offset = 0
        self._pending_state_notices: list[str] = []
        self._lock = threading.RLock()
        if not send_only:
            self._load_state()

    @classmethod
    def from_environment(cls, **kwargs: Any) -> "TelegramAlerter":
        """Crea el emisor leyendo el token y el chat autorizado del entorno."""
        if not telegram_alerts_enabled_from_environment():
            raise TelegramConfigurationError(
                "Las alertas de Telegram están desactivadas "
                "(TELEGRAM_ALERTS_ENABLED=false)."
            )
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
        if not token or not chat_id:
            raise TelegramConfigurationError(
                "Configura TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en el entorno."
            )
        if "state_path" not in kwargs:
            configured_path = os.environ.get("TELEGRAM_ALERT_STATE_PATH", "")
            if configured_path:
                kwargs["state_path"] = Path(configured_path)
        return cls(token, chat_id, **kwargs)

    def send_alert(
        self,
        event_id: str,
        message: str,
        image_path: Path | None = None,
    ) -> bool:
        """Envía un aviso; devuelve False durante la pausa o el enfriamiento."""
        if not event_id or not event_id.strip():
            raise ValueError("event_id no puede estar vacío.")
        if not message or not message.strip():
            raise ValueError("El mensaje de alerta no puede estar vacío.")
        if self._send_only and image_path is not None:
            raise ValueError("El modo solo envío no admite imágenes.")
        if len(message) > (1024 if image_path is not None else 4096):
            raise ValueError("El mensaje supera el límite admitido por Telegram.")

        photo: Path | None = None
        if image_path is not None:
            photo = self._validate_image(image_path)

        self._expire_pause_if_due()
        try:
            self._flush_pending_state_notices()
        except TelegramDeliveryError as error:
            _LOGGER.warning("No se pudo enviar el aviso de estado de Telegram: %s", error)

        with self._lock:
            if self._paused_until is not None:
                return False
            now = time.monotonic()
            self._discard_expired_events(now)
            last_sent = self._last_sent.get(event_id)
            if (
                last_sent is not None
                and now - last_sent < self._cooldown_seconds
            ):
                return False

            method = "sendPhoto" if photo is not None else "sendMessage"
            data = {"chat_id": self._chat_id}
            if photo is None:
                data["text"] = message
            else:
                data["caption"] = message
            if not self._send_only:
                data["reply_markup"] = self._control_keyboard()

            self._post_with_retry(method, data, photo)
            if self._cooldown_seconds:
                self._last_sent[event_id] = time.monotonic()
            return True

    @staticmethod
    def _control_keyboard() -> str:
        return json.dumps(
            {
                "inline_keyboard": [
                    [
                        {
                            "text": "Ya lo sé / pausar 30 min",
                            "callback_data": "alerts:pause",
                        }
                    ],
                    [
                        {
                            "text": "Reanudar avisos",
                            "callback_data": "alerts:resume",
                        }
                    ],
                ]
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )

    def close(self) -> None:
        """Libera la sesión HTTP persistente."""
        self._session.close()
        self._control_session.close()

    def poll_once(self) -> None:
        """Consulta y procesa una tanda de acciones de Telegram."""
        self._reject_controls_in_send_only()
        self._expire_pause_if_due()
        try:
            response = self._control_session.get(
                _API_URL.format(token=self._token, method="getUpdates"),
                params={
                    "offset": self._update_offset,
                    "timeout": _POLL_TIMEOUT_SECONDS,
                    "allowed_updates": json.dumps(["callback_query"]),
                },
                timeout=(3, _POLL_TIMEOUT_SECONDS + 5),
                verify=True,
                allow_redirects=False,
            )
        except requests.exceptions.SSLError:
            raise TelegramDeliveryError(
                "No se pudo verificar la conexión TLS con Telegram."
            ) from None
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ):
            raise TelegramDeliveryError(
                "No se pudo consultar Telegram tras el timeout de conexión."
            ) from None
        except requests.exceptions.RequestException:
            raise TelegramDeliveryError(
                "No se pudo preparar la consulta de controles a Telegram."
            ) from None
        if response.status_code < 200 or response.status_code >= 300:
            raise TelegramDeliveryError(
                f"Telegram rechazó la consulta de controles (HTTP {response.status_code})."
            )
        try:
            payload = response.json()
        except ValueError:
            raise TelegramDeliveryError(
                "Telegram devolvió una respuesta de controles no válida."
            ) from None
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise TelegramDeliveryError(
                "Telegram no confirmó la consulta de controles."
            )
        updates = payload.get("result")
        if not isinstance(updates, list):
            raise TelegramDeliveryError(
                "Telegram devolvió una lista de controles no válida."
            )

        for update in updates:
            self._process_update(update)

        try:
            self._flush_pending_state_notices()
        except TelegramDeliveryError as error:
            _LOGGER.warning("No se pudo enviar el aviso de estado de Telegram: %s", error)

    def run_control_loop(self, stop_event: threading.Event) -> None:
        """Mantiene la recepción de botones hasta que se solicite la parada."""
        self._reject_controls_in_send_only()
        while not stop_event.is_set():
            try:
                self._expire_pause_if_due()
            except TelegramDeliveryError as error:
                _LOGGER.warning("No se pudo notificar el estado de Telegram: %s", error)
            try:
                self._flush_pending_state_notices()
            except TelegramDeliveryError as error:
                _LOGGER.warning("No se pudo enviar el aviso de estado de Telegram: %s", error)
            try:
                self.poll_once()
            except TelegramDeliveryError as error:
                _LOGGER.warning("No se pudieron consultar los controles de Telegram: %s", error)
                stop_event.wait(_POLL_RETRY_SECONDS)

    def _reject_controls_in_send_only(self) -> None:
        if self._send_only:
            raise TelegramConfigurationError(
                "El modo solo envío no consulta getUpdates ni acepta controles remotos."
            )

    def _process_update(self, update: Any) -> None:
        if not isinstance(update, dict):
            raise TelegramDeliveryError("Telegram devolvió un control no válido.")
        update_id = update.get("update_id")
        if isinstance(update_id, bool) or not isinstance(update_id, int) or update_id < 0:
            raise TelegramDeliveryError("Telegram devolvió un identificador de control no válido.")
        callback = update.get("callback_query")
        if not isinstance(callback, dict):
            self._advance_update_offset(update_id)
            return

        callback_id = callback.get("id")
        data = callback.get("data")
        sender = callback.get("from")
        message = callback.get("message")
        chat = message.get("chat") if isinstance(message, dict) else None
        sender_id = sender.get("id") if isinstance(sender, dict) else None
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        authorized = (
            str(sender_id) == self._chat_id
            and str(chat_id) == self._chat_id
        )
        transition_notice: str | None = None
        callback_answer = "Acción no reconocida."

        with self._lock:
            if authorized and data == "alerts:pause":
                if self._paused_until is None:
                    self._paused_until = time.time() + _PAUSE_SECONDS
                    resume_time = datetime.fromtimestamp(
                        self._paused_until
                    ).astimezone().strftime("%H:%M")
                    transition_notice = (
                        f"Avisos de defectos pausados hasta las {resume_time}."
                    )
                    callback_answer = "Avisos pausados durante 30 minutos."
                else:
                    callback_answer = "Los avisos ya están pausados."
            elif authorized and data == "alerts:resume":
                if self._paused_until is not None:
                    self._paused_until = None
                    transition_notice = "Avisos de defectos reanudados manualmente."
                    callback_answer = "Avisos reanudados."
                else:
                    callback_answer = "Los avisos ya están activos."
            elif not authorized:
                callback_answer = "Acción no autorizada."

            if transition_notice is not None:
                self._pending_state_notices.append(transition_notice)
            self._update_offset = update_id + 1
            self._save_state()

        if isinstance(callback_id, str) and callback_id:
            self._post_with_retry(
                "answerCallbackQuery",
                {"callback_query_id": callback_id, "text": callback_answer},
                None,
                session=self._control_session,
            )

    def _advance_update_offset(self, update_id: int) -> None:
        with self._lock:
            self._update_offset = update_id + 1
            self._save_state()

    def _expire_pause_if_due(self) -> None:
        with self._lock:
            if self._paused_until is None or time.time() < self._paused_until:
                return
            self._paused_until = None
            self._pending_state_notices.append(
                "Avisos de defectos reanudados automáticamente al cumplirse "
                "el plazo de 30 minutos."
            )
            self._save_state()

    def _flush_pending_state_notices(self) -> None:
        while True:
            with self._lock:
                if not self._pending_state_notices:
                    return
                notice = self._pending_state_notices[0]
            self._post_with_retry(
                "sendMessage",
                {"chat_id": self._chat_id, "text": notice},
                None,
                session=self._control_session,
            )
            with self._lock:
                if self._pending_state_notices and self._pending_state_notices[0] == notice:
                    del self._pending_state_notices[0]
                    self._save_state()

    def _load_state(self) -> None:
        try:
            raw_state = self._state_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError:
            raise TelegramConfigurationError(
                "No se pudo leer el estado local de las alertas."
            ) from None
        try:
            state = json.loads(raw_state)
        except (TypeError, ValueError):
            raise TelegramConfigurationError(
                "El archivo local de estado de las alertas no es válido."
            ) from None
        if not isinstance(state, dict):
            raise TelegramConfigurationError(
                "El archivo local de estado de las alertas no es válido."
            )

        paused_until = state.get("paused_until")
        if paused_until is not None and (
            isinstance(paused_until, bool)
            or not isinstance(paused_until, (int, float))
            or not math.isfinite(paused_until)
        ):
            raise TelegramConfigurationError(
                "El vencimiento guardado de la pausa no es válido."
            )
        update_offset = state.get("update_offset", 0)
        notices = state.get("pending_state_notices", [])
        if (
            isinstance(update_offset, bool)
            or not isinstance(update_offset, int)
            or update_offset < 0
            or not isinstance(notices, list)
            or any(not isinstance(notice, str) for notice in notices)
        ):
            raise TelegramConfigurationError(
                "El estado local de las alertas no es válido."
            )
        self._paused_until = paused_until
        self._update_offset = update_offset
        self._pending_state_notices = notices

    def _save_state(self) -> None:
        state = {
            "paused_until": self._paused_until,
            "update_offset": self._update_offset,
            "pending_state_notices": self._pending_state_notices,
        }
        try:
            self._state_path.parent.mkdir(
                parents=True,
                exist_ok=True,
                mode=0o700,
            )
            if os.name == "posix":
                directory_mode = stat.S_IMODE(self._state_path.parent.stat().st_mode)
                if directory_mode & 0o077:
                    raise TelegramConfigurationError(
                        "El directorio del estado de alertas debe tener permisos 700."
                    )
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._state_path.parent,
                prefix=f".{self._state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                json.dump(state, temporary_file, ensure_ascii=True)
                temporary_path = Path(temporary_file.name)
            if os.name == "posix":
                os.chmod(temporary_path, 0o600)
            os.replace(temporary_path, self._state_path)
        except TelegramConfigurationError:
            raise
        except OSError:
            try:
                if "temporary_path" in locals():
                    temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise TelegramConfigurationError(
                "No se pudo guardar el estado local de las alertas."
            ) from None

    def _discard_expired_events(self, now: float) -> None:
        expired = [
            event_id
            for event_id, sent_at in self._last_sent.items()
            if now - sent_at >= self._cooldown_seconds
        ]
        for event_id in expired:
            del self._last_sent[event_id]

    @staticmethod
    def _validate_image(image_path: Path) -> Path:
        path = Path(image_path)
        try:
            valid_file = path.is_file()
            size = path.stat().st_size if valid_file else 0
        except OSError:
            valid_file = False
            size = 0
        if (
            not valid_file
            or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            or size <= 0
            or size > _MAX_PHOTO_BYTES
        ):
            raise ValueError("La imagen debe ser un archivo JPG/PNG válido de hasta 10 MB.")
        return path

    def _post_with_retry(
        self,
        method: str,
        data: dict[str, str],
        image_path: Path | None,
        *,
        session: requests.Session | None = None,
    ) -> None:
        url = _API_URL.format(token=self._token, method=method)
        client = session if session is not None else self._session
        for attempt in range(self._max_attempts):
            try:
                if image_path is None:
                    response = client.post(
                        url,
                        data=data,
                        timeout=self._timeout,
                        verify=True,
                        allow_redirects=False,
                    )
                else:
                    with image_path.open("rb") as image_file:
                        response = client.post(
                            url,
                            data=data,
                            files={
                                "photo": (
                                    image_path.name,
                                    image_file,
                                    mimetypes.guess_type(image_path.name)[0]
                                    or "application/octet-stream",
                                )
                            },
                            timeout=self._timeout,
                            verify=True,
                            allow_redirects=False,
                        )
            except requests.exceptions.SSLError:
                raise TelegramDeliveryError(
                    "No se pudo verificar la conexión TLS con Telegram."
                ) from None
            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ):
                if attempt + 1 == self._max_attempts:
                    raise TelegramDeliveryError(
                        "No se pudo contactar con Telegram tras los intentos limitados."
                    ) from None
                time.sleep(self._backoff_seconds(attempt))
                continue
            except requests.exceptions.RequestException:
                raise TelegramDeliveryError(
                    "No se pudo preparar la solicitud a Telegram."
                ) from None
            except OSError:
                raise TelegramDeliveryError(
                    "No se pudo leer el archivo de imagen de la alerta."
                ) from None

            if response.status_code in _RETRYABLE_STATUSES or 500 <= response.status_code < 600:
                if attempt + 1 < self._max_attempts:
                    time.sleep(self._retry_delay(response, attempt))
                    continue
                raise TelegramDeliveryError(
                    f"Telegram no aceptó la alerta (HTTP {response.status_code}) "
                    "tras los intentos limitados."
                )
            if response.status_code < 200 or response.status_code >= 300:
                raise TelegramDeliveryError(
                    f"Telegram rechazó la alerta (HTTP {response.status_code})."
                )

            try:
                payload = response.json()
            except ValueError:
                raise TelegramDeliveryError(
                    "Telegram devolvió una respuesta no válida."
                ) from None
            if not isinstance(payload, dict) or payload.get("ok") is not True:
                raise TelegramDeliveryError("Telegram no confirmó la entrega de la alerta.")
            return

    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        return min(0.5 * (2**attempt), 2.0)

    @classmethod
    def _retry_delay(cls, response: requests.Response, attempt: int) -> float:
        delay = cls._backoff_seconds(attempt)
        try:
            payload = response.json()
            parameters = payload.get("parameters", {})
            retry_after = parameters.get("retry_after")
            if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool):
                return min(max(retry_after, 0), 30.0)
        except (AttributeError, TypeError, ValueError):
            pass
        return delay
