import unittest

from raspberry.src.detector import DetectorError, Prediction
from raspberry.src.eventos_defecto import EpisodeConfiguration, EpisodeManager


class EpisodeManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = EpisodeManager()
        self.defect = Prediction("defectuoso", 0.8)
        self.good = Prediction("bueno", 0.8)

    def confirm(self):
        self.assertIsNone(self.manager.update(self.defect))
        self.assertIsNone(self.manager.update(self.defect))
        event = self.manager.update(self.defect)
        self.assertIsNotNone(event)
        return event

    def test_confirms_at_exact_count_and_confidence_threshold(self):
        event = self.confirm()
        self.assertTrue(self.manager.episode_active)
        self.assertEqual(event.prediction, self.defect)
        self.assertTrue(event.event_id)

    def test_persistent_defect_emits_only_one_event(self):
        self.confirm()
        for _ in range(100):
            self.assertIsNone(self.manager.update(self.defect))
        self.assertTrue(self.manager.episode_active)

    def test_rearms_only_after_three_consecutive_good_predictions(self):
        first = self.confirm()
        for _ in range(2):
            self.assertIsNone(self.manager.update(self.good))
            self.assertTrue(self.manager.episode_active)
        self.assertIsNone(self.manager.update(self.good))
        self.assertFalse(self.manager.episode_active)
        second = self.confirm()
        self.assertNotEqual(first.event_id, second.event_id)

    def test_good_prediction_interrupts_confirmation(self):
        self.manager.update(self.defect)
        self.manager.update(self.defect)
        self.manager.update(self.good)
        self.confirm()

    def test_defect_interrupts_rearming(self):
        self.confirm()
        self.manager.update(self.good)
        self.manager.update(self.good)
        self.manager.update(self.defect)
        self.manager.update(self.good)
        self.manager.update(self.good)
        self.assertTrue(self.manager.episode_active)
        self.manager.update(self.good)
        self.assertFalse(self.manager.episode_active)

    def test_low_confidence_of_either_class_interrupts_confirmation(self):
        for label in ("bueno", "defectuoso"):
            with self.subTest(label=label):
                self.manager = EpisodeManager()
                self.manager.update(self.defect)
                self.manager.update(self.defect)
                self.manager.update(Prediction(label, 0.799999))
                self.confirm()

    def test_low_confidence_does_not_rearm_active_episode(self):
        self.confirm()
        self.manager.update(self.good)
        self.manager.update(Prediction("bueno", 0.79))
        self.manager.update(self.good)
        self.manager.update(self.good)
        self.assertTrue(self.manager.episode_active)
        self.manager.update(self.good)
        self.assertFalse(self.manager.episode_active)

    def test_error_interrupts_confirmation_and_is_logged(self):
        self.manager.update(self.defect)
        self.manager.update(self.defect)
        with self.assertLogs("raspberry.src.eventos_defecto", level="ERROR"):
            self.manager.report_error()
        self.confirm()

    def test_error_does_not_rearm_and_interrupts_good_streak(self):
        self.confirm()
        self.manager.update(self.good)
        self.manager.update(self.good)
        with self.assertLogs("raspberry.src.eventos_defecto", level="ERROR"):
            self.manager.report_error()
        self.assertTrue(self.manager.episode_active)
        self.assertIsNone(self.manager.update(self.defect))
        for _ in range(2):
            self.manager.update(self.good)
        self.assertTrue(self.manager.episode_active)
        self.manager.update(self.good)
        self.assertFalse(self.manager.episode_active)

    def test_custom_parameters_and_single_prediction_confirmation(self):
        manager = EpisodeManager(EpisodeConfiguration(
            defect_predictions=1, good_predictions=2, minimum_confidence=0.95
        ))
        self.assertIsNone(manager.update(Prediction("defectuoso", 0.94)))
        self.assertIsNotNone(manager.update(Prediction("defectuoso", 0.95)))
        manager.update(Prediction("bueno", 0.95))
        self.assertTrue(manager.episode_active)
        manager.update(Prediction("bueno", 0.95))
        self.assertFalse(manager.episode_active)

    def test_rejects_invalid_parameters(self):
        for name in ("defect_predictions", "good_predictions"):
            for value in (0, -1, True, 1.5, "3", None):
                with self.subTest(name=name, value=value), self.assertRaises(DetectorError):
                    EpisodeConfiguration(**{name: value})
        for value in (-0.1, 1.1, float("nan"), float("inf"), True, "0.8", None):
            with self.subTest(value=value), self.assertRaises(DetectorError):
                EpisodeConfiguration(minimum_confidence=value)
        EpisodeConfiguration(minimum_confidence=0)
        EpisodeConfiguration(minimum_confidence=1)

    def test_new_manager_starts_with_no_episode_or_streak(self):
        self.confirm()
        self.manager = EpisodeManager()
        self.assertFalse(self.manager.episode_active)
        self.confirm()

    def test_invalid_input_interrupts_streak_and_raises(self):
        self.manager.update(self.defect)
        with self.assertRaises(DetectorError):
            self.manager.update(None)
        self.confirm()

    def test_pause_interrupts_streaks_without_rearming_or_error(self):
        self.manager.update(self.defect)
        self.manager.update(self.defect)
        with self.assertNoLogs("raspberry.src.eventos_defecto", level="ERROR"):
            self.manager.interrupt_streaks()
        self.assertIsNone(self.manager.update(self.defect))
        self.assertIsNone(self.manager.update(self.defect))
        self.assertIsNotNone(self.manager.update(self.defect))
        self.manager.update(self.good)
        self.manager.update(self.good)
        self.manager.interrupt_streaks()
        self.assertTrue(self.manager.episode_active)
        self.manager.update(self.good)
        self.assertTrue(self.manager.episode_active)


if __name__ == "__main__":
    unittest.main()
