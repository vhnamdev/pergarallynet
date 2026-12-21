"""Test the single-terminal R5 configuration and default preview behavior."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .run_field_r5 import commands


class R5LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "r5.json"
        self.output = self.root / "run"
        (self.root / "roster.json").write_text(json.dumps(
            {f"ugv-{n}": ["127.0.0.1", 51_000 + n] for n in range(1, 6)},
        ))
        self.values = {"roster": "roster.json", "pose": "r5-pose.json", "frame_id": "field"}

    def test_default_preview_creates_no_actuation_handoff(self):
        self.config.write_text(json.dumps(self.values))
        terminal, adapter = commands(self.config, self.output, 51, "kf_cv", 7, 75.0, False)
        self.assertIsNone(adapter)
        self.assertNotIn("--command-out", terminal)
        self.assertIn(str(self.root / "roster.json"), terminal)
        self.assertIn(str(self.root / "r5-pose.json"), terminal)
        self.assertIn("kf_cv", terminal)

    def test_drive_shares_trial_id_and_command_path_with_adapter(self):
        self.config.write_text(json.dumps(self.values))
        with self.assertRaises(ValueError):
            commands(self.config, self.output, 51, "pergarallynet", 7, 75.0, True)
        self.values["px4"] = {"namespace": "r5", "system_id": 5, "wheelbase_m": .32,
                              "wheel_limit_mps": .4, "yaw_limit_rad_s": 1.0, "standoff_m": 1.0,
                              "location_margin_m": .5, "source_speed_mps": .3}
        self.config.write_text(json.dumps(self.values))
        with self.assertRaisesRegex(ValueError, "sitl_only"):
            commands(self.config, self.output, 51, "pergarallynet", 7, 75.0, True)
        self.values["px4"]["sitl_only"] = True
        self.config.write_text(json.dumps(self.values))
        with self.assertRaisesRegex(ValueError, "registered_executable"):
            commands(self.config, self.output, 51, "pergarallynet", 7, 75.0, True)
        executable = self.root / "registered_rover"
        executable.touch(mode=0o700)
        self.values["px4"]["registered_executable"] = executable.name
        self.config.write_text(json.dumps(self.values))
        terminal, adapter = commands(self.config, self.output, 51, "pergarallynet", 7, 75.0, True)
        self.assertEqual(terminal[terminal.index("--run-id") + 1], adapter[adapter.index("--run-id") + 1])
        self.assertEqual(terminal[terminal.index("--command-out") + 1],
                         adapter[adapter.index("--command-file") + 1])
        self.assertNotIn("--request-offboard", adapter)
        self.assertIn(str(executable), adapter)
        self.assertIn("--sitl-only", adapter)

        self.values["px4"]["ackermann_wheelbase_m"] = 0.50
        self.config.write_text(json.dumps(self.values))
        with self.assertRaisesRegex(ValueError, "all three geometry options"):
            commands(self.config, self.output, 51, "pergarallynet", 7, 75.0, True)
        self.values["px4"].update(ackermann_max_steer_deg=30, ackermann_crawl_mps=0.16)
        self.config.write_text(json.dumps(self.values))
        _, adapter = commands(self.config, self.output, 51, "pergarallynet", 7, 75.0, True)
        self.assertEqual(adapter[adapter.index("--ackermann-wheelbase-m") + 1], "0.5")
        self.assertIn("--ackermann-max-steer-deg", adapter)
        self.assertIn("--ackermann-crawl-mps", adapter)
