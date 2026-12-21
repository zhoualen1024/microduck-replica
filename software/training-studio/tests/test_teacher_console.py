"""Run with ../training/.venv-teacher/bin/python -m unittest discover -s tests -p test_teacher_console.py."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import teacher


class TeacherConsoleTests(unittest.TestCase):
    def test_checkpoint_must_be_local(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(teacher, "RUNS", Path(temp)):
            run = Path(temp) / "20261220_113437"
            run.mkdir()
            pt = run / "model_239.pt"
            pt.write_bytes(b"test")
            self.assertEqual(teacher.checkpoint(run.name + ":239"), pt)
            for invalid in ("../outside:1", run.name + ":-1", run.name + ":0"):
                with self.assertRaises(ValueError):
                    teacher.checkpoint(invalid)

    def test_log_after_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "console.log"
            log.write_text("EPISODES 8 5 1\nLearning iteration 240/320\n Mean reward: -1.23\n"
                           " Steps per second: 500\nEPISODES 8 7 0\nLearning iteration 241/320\n")
            points, _ = teacher.curve(log)
            self.assertEqual(points[0]["i"], 241)
            self.assertEqual(points[0]["reward"], -1.23)
            self.assertEqual(points[-1]["touch"], .75)
            self.assertEqual(points[-1]["fall"], 1 / 16)

    def test_settings_bounds(self):
        cfg = {key: low for key, (low, _) in teacher.LIMITS.items()}
        cfg["drill"] = "combined"
        cleaned = teacher.validate(cfg | {"retouch": 90, "ball_follow": 5})
        self.assertEqual(cleaned["drill"], "combined")
        self.assertNotIn("retouch", cleaned)
        self.assertNotIn("ball_follow", cleaned)
        for invalid in (dict(iterations=-1), dict(count=4.5), dict(lr=float("nan")),
                        dict(ball_control=21), dict(drill="unknown")):
            with self.assertRaises(ValueError):
                teacher.validate(cfg | invalid)
