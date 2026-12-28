import unittest
from unittest.mock import patch

import requests

import probar_telegram
from raspberry.src.alertas_telegram import TelegramAlertError


class ProbarTelegramTests(unittest.TestCase):
    @patch("probar_telegram.requests.post")
    def test_only_lists_matching_private_chats(self, post):
        response = post.return_value.__enter__.return_value
        response.status_code = 200
        response.json.return_value = {
            "ok": True,
            "result": [
                {"message": {"text": "PRUEBA AZULEJOS", "chat": {"type": "private", "id": 123}}},
                {"message": {"text": "PRUEBA AZULEJOS", "chat": {"type": "private", "id": 123}}},
                {"message": {"text": "PRUEBA AZULEJOS", "chat": {"type": "group", "id": -456}}},
                {"message": {"text": "otro", "chat": {"type": "private", "id": 789}}},
            ],
        }
        self.assertEqual(probar_telegram.obtener_chats("123:synthetic"), [123])
        self.assertTrue(post.call_args.kwargs["verify"])
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(post.call_args.kwargs["timeout"], (3, 10))

    @patch("probar_telegram.requests.post")
    def test_rejects_bad_token_before_request(self, post):
        with self.assertRaises(ValueError):
            probar_telegram.obtener_chats("invalid/token")
        post.assert_not_called()

    @patch("probar_telegram.requests.post")
    def test_network_error_does_not_expose_token(self, post):
        post.side_effect = requests.ConnectionError("private token in URL")
        with self.assertRaises(TelegramAlertError) as raised:
            probar_telegram.obtener_chats("123:synthetic")
        self.assertNotIn("private token", str(raised.exception))

    @patch("probar_telegram.requests.post")
    def test_rejects_invalid_api_result(self, post):
        response = post.return_value.__enter__.return_value
        response.status_code = 200
        response.json.return_value = {"ok": False}
        with self.assertRaises(TelegramAlertError):
            probar_telegram.obtener_chats("123:synthetic")

    def run_assistant(self, answers):
        with (
            patch("probar_telegram.getpass.getpass", return_value="123:synthetic"),
            patch("probar_telegram.obtener_chats", return_value=[123]),
            patch("builtins.input", side_effect=answers),
            patch("builtins.print"),
            patch("probar_telegram.TelegramAlerter") as alerter,
        ):
            alerter.return_value.send_alert.return_value = True
            result = probar_telegram.main()
        return result, alerter

    def test_does_not_send_without_confirmation(self):
        result, alerter = self.run_assistant(["123", "no"])
        self.assertEqual(result, 0)
        alerter.assert_not_called()

    def test_does_not_send_to_unknown_chat(self):
        result, alerter = self.run_assistant(["456"])
        self.assertEqual(result, 1)
        alerter.assert_not_called()

    def test_confirmed_test_sends_only_text_and_closes(self):
        result, alerter = self.run_assistant(["123", "ENVIAR"])
        self.assertEqual(result, 0)
        alerter.assert_called_once_with("123:synthetic", "123")
        kwargs = alerter.return_value.send_alert.call_args.kwargs
        self.assertNotIn("image_path", kwargs)
        self.assertIn("No es un defecto real", kwargs["message"])
        alerter.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
