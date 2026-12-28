import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from raspberry.src.alertas_telegram import (
    TelegramAlerter,
    TelegramConfigurationError,
    TelegramDeliveryError,
    telegram_alerts_enabled_from_environment,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"ok": True}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses=None, get_responses=None):
        self.responses = list(responses or [])
        self.get_responses = list(
            get_responses
            if get_responses is not None
            else [FakeResponse(payload={"ok": True, "result": []})]
        )
        self.calls = []
        self.get_calls = []
        self.closed = False

    def post(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def get(self, *args, **kwargs):
        self.get_calls.append((args, kwargs))
        response = self.get_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        self.closed = True


class TelegramAlerterTests(unittest.TestCase):
    def make_alerter(self, session, *, chat_id="-100123456789", **kwargs):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        kwargs.setdefault("state_path", Path(temporary_directory.name) / "state.json")
        return TelegramAlerter(
            "123456:example-token",
            chat_id,
            session=session,
            **kwargs,
        )

    @staticmethod
    def make_callback_update(update_id, data, *, sender_id=123456789, chat_id=123456789):
        return {
            "update_id": update_id,
            "callback_query": {
                "id": f"callback-{update_id}",
                "data": data,
                "from": {"id": sender_id},
                "message": {"chat": {"id": chat_id}},
            },
        }

    def test_sends_text_using_authorized_chat_and_tls(self):
        session = FakeSession([FakeResponse()])
        alerter = self.make_alerter(session)

        self.assertTrue(alerter.send_alert("defect-1", "Defecto confirmado"))

        args, kwargs = session.calls[0]
        self.assertEqual(
            args[0],
            "https://api.telegram.org/bot123456:example-token/sendMessage",
        )
        self.assertEqual(kwargs["data"]["chat_id"], "-100123456789")
        self.assertEqual(kwargs["data"]["text"], "Defecto confirmado")
        keyboard = json.loads(kwargs["data"]["reply_markup"])["inline_keyboard"]
        self.assertEqual(keyboard[0][0]["callback_data"], "alerts:pause")
        self.assertEqual(keyboard[1][0]["callback_data"], "alerts:resume")
        self.assertTrue(kwargs["verify"])
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["timeout"], (3, 10))

    def test_sends_image_only_when_caller_provides_one(self):
        session = FakeSession([FakeResponse()])
        alerter = self.make_alerter(session)
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "defecto.jpg"
            image.write_bytes(b"synthetic-image")

            self.assertTrue(
                alerter.send_alert("defect-2", "Defecto confirmado", image)
            )

        args, kwargs = session.calls[0]
        self.assertTrue(args[0].endswith("/sendPhoto"))
        self.assertEqual(kwargs["data"]["caption"], "Defecto confirmado")
        self.assertIn("photo", kwargs["files"])
        self.assertEqual(kwargs["files"]["photo"][2], "image/jpeg")
        self.assertTrue(kwargs["files"]["photo"][1].closed)

    def test_retries_transient_server_error_and_then_succeeds(self):
        session = FakeSession([FakeResponse(503), FakeResponse()])
        alerter = self.make_alerter(session)

        with patch("raspberry.src.alertas_telegram.time.sleep") as sleep:
            self.assertTrue(alerter.send_alert("defect-3", "Defecto confirmado"))

        self.assertEqual(len(session.calls), 2)
        sleep.assert_called_once_with(0.5)

    def test_honors_rate_limit_delay_with_a_bounded_wait(self):
        session = FakeSession(
            [
                FakeResponse(
                    429,
                    {"ok": False, "parameters": {"retry_after": 300}},
                ),
                FakeResponse(),
            ]
        )
        alerter = self.make_alerter(session)

        with patch("raspberry.src.alertas_telegram.time.sleep") as sleep:
            self.assertTrue(alerter.send_alert("rate-limited", "Defecto confirmado"))

        sleep.assert_called_once_with(30.0)

    def test_deduplicates_successful_event_during_cooldown(self):
        session = FakeSession([FakeResponse()])
        alerter = self.make_alerter(session)

        self.assertTrue(alerter.send_alert("same-event", "Defecto confirmado"))
        self.assertFalse(alerter.send_alert("same-event", "Defecto confirmado"))
        self.assertEqual(len(session.calls), 1)

    def test_failed_delivery_does_not_mark_event_as_sent(self):
        session = FakeSession([FakeResponse(400), FakeResponse()])
        alerter = self.make_alerter(session, max_attempts=1)

        with self.assertRaises(TelegramDeliveryError):
            alerter.send_alert("retry-event", "Defecto confirmado")
        self.assertTrue(alerter.send_alert("retry-event", "Defecto confirmado"))
        self.assertEqual(len(session.calls), 2)

    def test_retries_connection_error_with_a_bounded_attempt_count(self):
        session = FakeSession(
            [
                requests.exceptions.ConnectionError(
                    "error containing private URL"
                ),
                requests.exceptions.ConnectionError(
                    "error containing private URL"
                ),
            ]
        )
        alerter = self.make_alerter(session, max_attempts=2)

        with patch("raspberry.src.alertas_telegram.time.sleep"):
            with self.assertRaises(TelegramDeliveryError) as raised:
                alerter.send_alert("network-event", "Defecto confirmado")

        self.assertNotIn("private URL", str(raised.exception))
        self.assertEqual(len(session.calls), 2)

    def test_requires_credentials_from_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(TelegramConfigurationError):
                TelegramAlerter.from_environment()

    def test_alerts_are_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(telegram_alerts_enabled_from_environment())
            with self.assertRaisesRegex(
                TelegramConfigurationError,
                "están desactivadas",
            ):
                TelegramAlerter.from_environment()

    def test_environment_can_enable_alerts_and_supply_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            session = FakeSession([])
            control_session = FakeSession([])
            environment = {
                "TELEGRAM_ALERTS_ENABLED": "true",
                "TELEGRAM_BOT_TOKEN": "123456:example-token",
                "TELEGRAM_CHAT_ID": "-100123456789",
            }
            with patch.dict(os.environ, environment, clear=True):
                self.assertTrue(telegram_alerts_enabled_from_environment())
                alerter = TelegramAlerter.from_environment(
                    session=session,
                    control_session=control_session,
                    state_path=Path(directory) / "state.json",
                )
                alerter.close()

            self.assertTrue(session.closed)
            self.assertTrue(control_session.closed)

    def test_invalid_alert_activation_setting_is_rejected(self):
        with patch.dict(
            os.environ,
            {"TELEGRAM_ALERTS_ENABLED": "sometimes"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                TelegramConfigurationError,
                "TELEGRAM_ALERTS_ENABLED",
            ):
                telegram_alerts_enabled_from_environment()
            with self.assertRaises(TelegramConfigurationError):
                TelegramAlerter.from_environment()

    def test_rejects_token_that_could_change_api_url(self):
        session = FakeSession([])
        with self.assertRaises(TelegramConfigurationError):
            TelegramAlerter(
                "123:token/other-host",
                "-100123456789",
                session=session,
            )
        self.assertEqual(session.calls, [])

    def test_rejects_invalid_image_before_network_call(self):
        session = FakeSession([])
        alerter = self.make_alerter(session)
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "not-an-image.txt"
            image.write_text("synthetic", encoding="utf-8")

            with self.assertRaises(ValueError):
                alerter.send_alert("invalid-image", "Defecto confirmado", image)

        self.assertEqual(session.calls, [])

    def test_close_releases_http_session(self):
        session = FakeSession([])
        control_session = FakeSession([])
        self.make_alerter(session, control_session=control_session).close()
        self.assertTrue(session.closed)
        self.assertTrue(control_session.closed)

    def test_worker_can_pause_alerts_and_gets_a_telegram_confirmation(self):
        control_session = FakeSession(
            [FakeResponse(), FakeResponse()],
            get_responses=[
                FakeResponse(
                    payload={
                        "ok": True,
                        "result": [self.make_callback_update(7, "alerts:pause")],
                    }
                )
            ],
        )
        alert_session = FakeSession([])
        alerter = self.make_alerter(
            alert_session,
            chat_id="123456789",
            control_session=control_session,
        )

        with patch("raspberry.src.alertas_telegram.time.time", return_value=1_800_000_000):
            alerter.poll_once()

        self.assertEqual(alerter._paused_until, 1_800_001_800)
        self.assertFalse(alerter.send_alert("new-defect", "Defecto confirmado"))
        self.assertEqual(alert_session.calls, [])
        self.assertEqual(len(control_session.calls), 2)
        self.assertTrue(
            control_session.calls[1][1]["data"]["text"].startswith(
                "Avisos de defectos pausados hasta las "
            )
        )

    def test_worker_can_resume_alerts_and_gets_a_telegram_confirmation(self):
        control_session = FakeSession(
            [FakeResponse(), FakeResponse(), FakeResponse(), FakeResponse()],
            get_responses=[
                FakeResponse(
                    payload={
                        "ok": True,
                        "result": [self.make_callback_update(1, "alerts:pause")],
                    }
                ),
                FakeResponse(
                    payload={
                        "ok": True,
                        "result": [self.make_callback_update(2, "alerts:resume")],
                    }
                ),
            ],
        )
        alerter = self.make_alerter(
            FakeSession([]),
            chat_id="123456789",
            control_session=control_session,
        )

        with patch("raspberry.src.alertas_telegram.time.time", return_value=1_800_000_000):
            alerter.poll_once()
        with patch("raspberry.src.alertas_telegram.time.time", return_value=1_800_000_100):
            alerter.poll_once()

        self.assertIsNone(alerter._paused_until)
        self.assertEqual(
            control_session.calls[3][1]["data"]["text"],
            "Avisos de defectos reanudados manualmente.",
        )

    def test_pause_survives_restart_and_expires_automatically_with_notice(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "telegram-state.json"
            first_control_session = FakeSession(
                [FakeResponse(), FakeResponse()],
                get_responses=[
                    FakeResponse(
                        payload={
                            "ok": True,
                            "result": [self.make_callback_update(1, "alerts:pause")],
                        }
                    )
                ],
            )
            first_alerter = self.make_alerter(
                FakeSession([]),
                chat_id="123456789",
                control_session=first_control_session,
                state_path=state_path,
            )

            with patch("raspberry.src.alertas_telegram.time.time", return_value=1_800_000_000):
                first_alerter.poll_once()

            restarted_control_session = FakeSession(
                [FakeResponse()],
                get_responses=[FakeResponse(payload={"ok": True, "result": []})],
            )
            restarted_alerter = self.make_alerter(
                FakeSession([]),
                chat_id="123456789",
                control_session=restarted_control_session,
                state_path=state_path,
            )
            self.assertEqual(restarted_alerter._paused_until, 1_800_001_800)

            with patch("raspberry.src.alertas_telegram.time.time", return_value=1_800_001_800):
                restarted_alerter.poll_once()

            self.assertIsNone(restarted_alerter._paused_until)
            self.assertEqual(
                restarted_control_session.calls[0][1]["data"]["text"],
                "Avisos de defectos reanudados automáticamente al cumplirse "
                "el plazo de 30 minutos.",
            )

    def test_control_from_another_user_is_rejected(self):
        control_session = FakeSession(
            [FakeResponse()],
            get_responses=[
                FakeResponse(
                    payload={
                        "ok": True,
                        "result": [
                            self.make_callback_update(
                                1,
                                "alerts:pause",
                                sender_id=987654321,
                                chat_id=123456789,
                            )
                        ],
                    }
                )
            ],
        )
        alerter = self.make_alerter(
            FakeSession([]),
            chat_id="123456789",
            control_session=control_session,
        )

        alerter.poll_once()

        self.assertIsNone(alerter._paused_until)
        self.assertEqual(len(control_session.calls), 1)
        self.assertEqual(
            control_session.calls[0][1]["data"]["text"],
            "Acción no autorizada.",
        )

    def test_failed_state_notice_remains_pending_and_is_retried(self):
        control_session = FakeSession(
            [FakeResponse(), FakeResponse(500), FakeResponse()],
            get_responses=[
                FakeResponse(
                    payload={
                        "ok": True,
                        "result": [self.make_callback_update(1, "alerts:pause")],
                    }
                ),
                FakeResponse(payload={"ok": True, "result": []}),
            ],
        )
        alerter = self.make_alerter(
            FakeSession([]),
            chat_id="123456789",
            control_session=control_session,
            max_attempts=1,
        )

        with self.assertLogs("raspberry.src.alertas_telegram", level="WARNING"):
            alerter.poll_once()
        self.assertEqual(len(alerter._pending_state_notices), 1)

        alerter.poll_once()

        self.assertEqual(alerter._pending_state_notices, [])
        self.assertEqual(len(control_session.calls), 3)

    def test_rejects_corrupted_local_state_instead_of_resuming_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "telegram-state.json"
            state_path.write_text("{invalid", encoding="utf-8")

            with self.assertRaises(TelegramConfigurationError):
                self.make_alerter(FakeSession([]), state_path=state_path)


if __name__ == "__main__":
    unittest.main()
