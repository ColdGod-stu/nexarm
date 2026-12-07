import json
import tempfile
import unittest
from pathlib import Path

from mission.target_registry_fsm import (
    DEFAULT_REGISTRY, TargetRequest, load_registry, resolve_requests, run_fsm,
)


class TargetRegistryFsmTests(unittest.TestCase):
    def setUp(self):
        self.registry = load_registry(DEFAULT_REGISTRY)

    def test_default_locked_set_is_exact(self):
        self.assertEqual(self.registry["locked_target_ids"], [1, 32, 190])

    def test_unsorted_request_is_sorted_numerically(self):
        result = resolve_requests(self.registry, [
            TargetRequest(190, "bottle"),
            TargetRequest(32, "bag"),
            TargetRequest(1, "bottle"),
        ])
        self.assertEqual([item["tag_id"] for item in result], [1, 32, 190])
        self.assertEqual([item["tag_mm"] for item in result], [16.0, 23.0, 48.0])
        self.assertEqual([item["place_corner"] for item in result],
                         ["左后", "右后", "左前"])

    def test_type_mismatch_is_rejected(self):
        result = run_fsm(DEFAULT_REGISTRY, [TargetRequest(32, "bottle")])
        self.assertFalse(result["ok"])
        self.assertIn("type mismatch", result["error"])

    def test_unlocked_id_is_rejected(self):
        result = run_fsm(DEFAULT_REGISTRY, [TargetRequest(2, "bottle")])
        self.assertFalse(result["ok"])
        self.assertIn("not locked", result["error"])

    def test_duplicate_id_is_rejected(self):
        result = run_fsm(DEFAULT_REGISTRY, [
            TargetRequest(1, "bottle"), TargetRequest(1, "bottle")])
        self.assertFalse(result["ok"])
        self.assertIn("duplicate", result["error"])

    def test_missing_size_breaks_registry_validation(self):
        broken = json.loads(DEFAULT_REGISTRY.read_text(encoding="utf-8"))
        del broken["targets"]["190"]["tag_mm"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            path.write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tag_mm"):
                load_registry(path)

    def test_invalid_place_corner_breaks_registry_validation(self):
        broken = json.loads(DEFAULT_REGISTRY.read_text(encoding="utf-8"))
        broken["targets"]["32"]["place_corner"] = "筐外"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "registry.json"
            path.write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "place_corner"):
                load_registry(path)


if __name__ == "__main__":
    unittest.main()
