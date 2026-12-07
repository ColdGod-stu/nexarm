import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SectorSearchDryTests(unittest.TestCase):
    def test_registered_target_dry_plan(self):
        result = subprocess.run(
            [sys.executable, "-m", "mission.sector_search_fsm", "190"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertFalse(data["hardware_touched"])
        self.assertEqual(data["target"]["tag_mm"], 48.0)
        self.assertEqual(data["search_mode"], "demo_9_pose")
        self.assertEqual(len(data["poses"]), 9)

    def test_wide_scan_keeps_boundary_fallback(self):
        result = subprocess.run(
            [sys.executable, "-m", "mission.sector_search_fsm", "190",
             "--wide-scan"], cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["search_mode"], "wide_15_pose")
        self.assertEqual(len(data["poses"]), 15)

    def test_unregistered_target_is_rejected(self):
        result = subprocess.run(
            [sys.executable, "-m", "mission.sector_search_fsm", "2"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
