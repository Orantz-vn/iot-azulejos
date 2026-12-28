"""Asistente interactivo para enviar un aviso de texto de prueba a Telegram."""

import getpass
import re
import sys
import warnings
from uuid import uuid4

import requests

from raspberry.src.alertas_telegram import TelegramAlerter, TelegramAlertError


def obtener_chats(token: str) -> list[int]:
    """Consulta los chats privados que enviaron el texto de prueba."""
    if not re.fullmatch(r"\d+:[A-Za-z0-9_-]+", token):
        raise ValueError("El formato del token no es valido.")
    try:
        with requests.post(
            f"https://api.telegram.org/bot{token}/getUpdates",
            json={"timeout": 0, "allowed_updates": ["message"]},
            timeout=(3, 10),
            verify=True,
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise TelegramAlertError(
                    f"Telegram rechazo la consulta: HTTP {response.status_code}."
                )
            try:
                payload = response.json()
            except ValueError:
                raise TelegramAlertError("Telegram devolvio una respuesta no valida.") from None
    except requests.exceptions.RequestException:
        raise TelegramAlertError(
            "No se pudo consultar Telegram. Comprueba red, TLS y proxy."
        ) from None

    if (
        not isinstance(payload, dict)
        or payload.get("ok") is not True
        or not isinstance(payload.get("result"), list)
    ):
        raise TelegramAlertError("Telegram no confirmo la consulta.")

    chat_ids: set[int] = set()
    for update in payload["result"]:
        if not isinstance(update, dict):
            continue
        message = update.get("message")
        if not isinstance(message, dict):
            continue
        chat = message.get("chat")
        if not isinstance(chat, dict):
            continue
        chat_id = chat.get("id")
        if (
            chat.get("type") == "private"
            and message.get("text") == "PRUEBA AZULEJOS"
            and type(chat_id) is int
        ):
            chat_ids.add(chat_id)
    return sorted(chat_ids)


def main() -> int:
    print("PRUEBA TELEGRAM - solo texto, sin fotos ni camara.")
    print("Abre tu bot, pulsa Start y enviale: PRUEBA AZULEJOS")
    try:
        # No permitir que getpass recurra a una entrada que muestre el token.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            token = getpass.getpass("Token de BotFather (entrada oculta): ").strip()
        chats = obtener_chats(token)
        if not chats:
            print("No aparece la prueba. Envia PRUEBA AZULEJOS al bot y repite.")
            return 1

        print("Chats privados candidatos (no elijas uno al azar):")
        for chat_id in chats:
            print(f"  {chat_id}")
        selected = input("Escribe tu chat ID privado autorizado: ").strip()
        if selected not in {str(chat_id) for chat_id in chats}:
            print("El chat seleccionado no figura entre los candidatos. No se envio nada.")
            return 1
        confirmation = input(
            f"Se enviara un mensaje real al chat {selected}. Escribe ENVIAR para confirmar: "
        )
        if confirmation.strip() != "ENVIAR":
            print("Prueba cancelada. No se envio ningun mensaje.")
            return 0

        alerter = TelegramAlerter(token, selected)
        try:
            sent = alerter.send_alert(
                event_id=f"prueba-manual-{uuid4().hex}",
                message="PRUEBA AZULEJOS: envio de alertas operativo. No es un defecto real.",
            )
        finally:
            alerter.close()
        if not sent:
            print("No se envio: evento suprimido por enfriamiento.")
            return 1
        print("Telegram acepto el mensaje. Comprueba que aparece en tu telefono.")
        return 0
    except getpass.GetPassWarning:
        print("No hay entrada oculta disponible. Ejecuta el archivo en una terminal.")
        return 1
    except (TelegramAlertError, ValueError) as error:
        print(f"No se completo la prueba: {error}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nPrueba interrumpida; si ya empezo el envio, comprueba el chat antes de repetir.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
