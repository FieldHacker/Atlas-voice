import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class AudioDeviceTest(unittest.TestCase):
    def test_record_and_play_use_the_same_device(self):
        path = Path(__file__).resolve().parents[1] / "audio" / "device.py"
        for setting, expected in [(None, None), (" 2 ", 2), ("0", 0), (" USB Mic ", "USB Mic")]:
            with self.subTest(setting=setting), patch.dict(os.environ):
                os.environ.pop("ATLAS_AUDIO_DEVICE", None)
                if setting is not None:
                    os.environ["ATLAS_AUDIO_DEVICE"] = setting
                sd = Mock()
                spec = importlib.util.spec_from_file_location("device", path)
                device = importlib.util.module_from_spec(spec)
                with patch.dict(sys.modules, {"sounddevice": sd}):
                    spec.loader.exec_module(device)
                device.play(device.record(1))
                self.assertEqual(sd.rec.call_args.kwargs.get("device"), expected)
                self.assertEqual(sd.play.call_args.kwargs.get("device"), expected)
                self.assertIs(sd.play.call_args.args[0], sd.rec.return_value)
                self.assertEqual(sd.wait.call_count, 2)
