import unittest

import numpy as np

from conversation_behavior import (
    AdaptiveVolume,
    apply_pcm16_gain,
    idle_timeout_for_context,
    pcm16_dbfs,
)


class ConversationBehaviorTests(unittest.TestCase):
    def test_silence_has_low_dbfs(self):
        silence = np.zeros(320, dtype=np.int16).tobytes()
        self.assertEqual(pcm16_dbfs(silence), -80.0)

    def test_pcm_gain_is_bounded(self):
        samples = np.array([1000, -1000, 30000, -30000], dtype=np.int16)
        amplified = np.frombuffer(apply_pcm16_gain(samples.tobytes(), 1.5), dtype=np.int16)
        self.assertTrue(np.all(amplified <= 32767))
        self.assertTrue(np.all(amplified >= -32768))

    def test_terminal_language_shortens_listen_window(self):
        timeout = idle_timeout_for_context("thanks, that's all", "You're welcome.")
        self.assertEqual(timeout, 1.5)

    def test_followup_question_keeps_session_open(self):
        timeout = idle_timeout_for_context("okay", "Which calendar do you mean?")
        self.assertEqual(timeout, 24.0)

    def test_explicit_hold_keeps_session_open_longer(self):
        timeout = idle_timeout_for_context("hold on, one more thing", "Okay.")
        self.assertEqual(timeout, 30.0)

    def test_louder_turn_raises_gain(self):
        volume = AdaptiveVolume(default_gain=0.5)
        volume.begin_user_turn()
        for _ in range(20):
            volume.observe(-45.0, user_speaking=True, assistant_speaking=False)
        quiet_gain, _ = volume.finish_user_turn()

        volume.begin_user_turn()
        for _ in range(20):
            volume.observe(-20.0, user_speaking=True, assistant_speaking=False)
        loud_gain, _ = volume.finish_user_turn()

        self.assertGreater(loud_gain, quiet_gain)


if __name__ == "__main__":
    unittest.main()
