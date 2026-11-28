import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("run_test", Path(__file__).resolve().parents[1] / "scripts" / "run_test.py")
run_test = importlib.util.module_from_spec(SPEC)
sys.modules["run_test"] = run_test  # dataclasses need the module registered
SPEC.loader.exec_module(run_test)


def sh(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


class TestGuards(unittest.TestCase):
    def test_clean_tree_ignores_only_the_attempt_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            sh(repo, "init", "-q")
            sh(repo, "config", "user.email", "t@example.com")
            sh(repo, "config", "user.name", "t")
            (repo / "a.txt").write_text("x")
            sh(repo, "add", "a.txt")
            sh(repo, "commit", "-qm", "init")
            attempt = repo / "runs" / "p5_test" / "attempt_1"
            attempt.mkdir(parents=True)
            (attempt / "log.txt").write_text("log")
            self.assertTrue(run_test.tree_is_clean(repo))  # a kept attempt folder does not block the next attempt
            (repo / "stray.txt").write_text("y")
            self.assertFalse(run_test.tree_is_clean(repo))
            (repo / "stray.txt").unlink()
            (repo / "a.txt").write_text("changed")
            self.assertFalse(run_test.tree_is_clean(repo))

    def test_unfilled_hashes_are_refused_before_anything_runs(self):
        run_test.validate_expected({"x": "manifest", "y": "a" * 64})
        with self.assertRaises(SystemExit):
            run_test.validate_expected({"x": "FILL_AT_APPROVAL"})


class TestCrashRule(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.prev, self.cur = root / "attempt_1", root / "attempt_2"
        (self.prev / "lock").mkdir(parents=True)
        self.cur.mkdir()
        self.arr = {"ensemble/clean": np.full((3, 7), 1 / 7)}
        np.savez_compressed(self.prev / "lock" / "arm.npz", **self.arr)

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self, arrays):
        return {"arrays": {"arm.npz": {k: run_test.array_hash(v) for k, v in arrays.items()}}}

    def test_reproduced_partial_lock_passes_and_is_reported(self):
        report = run_test.check_previous_locks(self.cur, self.manifest(self.arr))
        self.assertIn("reproduced exactly", report[0])

    def test_different_predictions_violate_the_crash_rule(self):
        changed = {"ensemble/clean": self.arr["ensemble/clean"] * 0.5}
        with self.assertRaises(RuntimeError):
            run_test.check_previous_locks(self.cur, self.manifest(changed))

    def test_truncated_file_is_reported_not_trusted(self):
        (self.prev / "lock" / "cut.npz").write_bytes(b"PK\x03\x04broken")
        report = run_test.check_previous_locks(self.cur, self.manifest(self.arr))
        self.assertTrue(any("unreadable" in line for line in report))

    def test_previous_results_must_match(self):
        (self.prev / "results.json").write_text(json.dumps({"a": 1}))
        self.assertTrue(run_test.check_previous_results(self.cur, {"a": 1}))
        with self.assertRaises(RuntimeError):
            run_test.check_previous_results(self.cur, {"a": 2})


if __name__ == "__main__":
    unittest.main()
