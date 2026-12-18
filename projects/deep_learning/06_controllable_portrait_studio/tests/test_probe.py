from pathlib import Path
import tempfile
import unittest

import numpy as np

from portrait_studio.drawing import Stroke, render, scale_width, write_region
from probe import run


class ProbeTest(unittest.TestCase):
    def test_width_and_geometry(self) -> None:
        s = Stroke("s1", ((1.5, 4.5), (4.5, 4.5), (7.5, 4.5)), 4, 1)
        edited, = scale_width((s,), 0.5)
        self.assertEqual(edited, Stroke(s.id, s.points, 2, s.opacity))
        base = np.full((9, 9), 200, dtype=np.uint8)
        self.assertEqual(render(base, (s,))[2, 4], 100)
        self.assertEqual(render(base, (edited,))[3, 4], 100)
        self.assertEqual(s.width, 4)
        for factor in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                scale_width((s,), factor)

    def test_protection_overrides_permission(self) -> None:
        old = np.zeros((2, 2), dtype=np.uint8)
        candidate = old + 255
        allow = np.array([[True, True], [False, False]])
        lock = np.array([[False, True], [False, True]])
        np.testing.assert_array_equal(write_region(old, candidate, allow, lock), [[255, 0], [0, 0]])
        for invalid in (allow[:1], allow.astype(np.uint8)):
            with self.assertRaises(ValueError):
                write_region(old, candidate, invalid, lock)

    def test_edit_and_negative_control(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            stats = run(out)
            self.assertGreater(stats["changed_allowed"], 0)
            self.assertEqual(stats["lighter_replace"], stats["changed_allowed"])
            self.assertEqual(stats["lighter_overlay"], 0)
            self.assertEqual(stats["changed_protected"], 0)
            self.assertEqual(stats["changed_outside"], 0)
            with self.assertRaises(FileExistsError):
                run(out)
