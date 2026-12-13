import json
import tempfile
import unittest
from pathlib import Path

import volume_control
from volume_control import LOUDEST_GAIN, VolumeSetting, level_scale


class VolumeSettingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "atlas" / "room_settings.json"

    def test_default_level_leaves_adaptive_gain_alone(self):
        setting = VolumeSetting(self.path)
        self.assertEqual(setting.level, volume_control.DEFAULT_LEVEL)
        self.assertEqual(setting.scale(), 1.0)

    def test_louder_and_quieter_step_the_level(self):
        setting = VolumeSetting(self.path)
        self.assertEqual(setting.adjust(change="up")["level"], 6)
        self.assertGreater(setting.scale(), 1.0)
        self.assertEqual(setting.adjust(change="down", steps=3)["level"], 3)
        self.assertLess(setting.scale(), 1.0)

    def test_exact_level_wins_and_is_clamped(self):
        setting = VolumeSetting(self.path)
        result = setting.adjust(level=14)
        self.assertEqual(result["level"], 10)
        self.assertIn("loudest", result["note"])
        result = setting.adjust(level=0)
        self.assertEqual(result["level"], 1)
        self.assertIn("quietest", result["note"])
        self.assertNotIn("note", setting.adjust(change="up", steps=2))

    def test_no_arguments_reports_the_current_level(self):
        setting = VolumeSetting(self.path)
        setting.adjust(level=7)
        result = setting.adjust()
        self.assertEqual((result["level"], result["previous_level"]), (7, 7))

    def test_bad_input_is_an_error_not_a_crash(self):
        result = VolumeSetting(self.path).adjust(level="loud")
        self.assertFalse(result["ok"])

    def test_level_survives_a_restart_and_keeps_other_settings(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps({"other": True}))
        VolumeSetting(self.path).adjust(level=8)

        self.assertEqual(VolumeSetting(self.path).level, 8)
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved, {"other": True, "volume_level": 8})
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_corrupt_settings_fall_back_to_default(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps({"volume_level": "max"}))
        self.assertEqual(VolumeSetting(self.path).level, volume_control.DEFAULT_LEVEL)

    def test_every_level_is_louder_than_the_one_below_it(self):
        # At Atlas's default gain and at a whisper-matching gain, each level up
        # must actually change the sound, up to the clean-playback ceiling.
        for adaptive_gain in (0.78, 0.4):
            played = [min(adaptive_gain * level_scale(level, 0.78), LOUDEST_GAIN) for level in range(1, 11)]
            for quieter, louder in zip(played, played[1:]):
                self.assertGreater(louder, quieter * 1.05, (adaptive_gain, played))

    def test_level_ten_reaches_the_ceiling_without_passing_it(self):
        self.assertAlmostEqual(0.78 * level_scale(10, 0.78), LOUDEST_GAIN)
        self.assertEqual(level_scale(5, 0.78), 1.0)
        self.assertAlmostEqual(level_scale(1, 0.78), 10 ** (-12 / 20))


if __name__ == "__main__":
    unittest.main()
