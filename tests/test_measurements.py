"""Synthetic checks for regional orientation and color exclusions."""

import unittest
import numpy as np
from src.measurements import measure


class MeasurementTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((60, 30, 3), np.uint8)
        self.frame[40:, :, 2] = 255
        self.mask = np.ones(self.frame.shape[:2], np.uint8)

    def test_orientation(self):
        a, field, geometry = measure(self.frame, self.mask, (15, 0), (15, 59), 0.1)
        self.assertAlmostEqual(a["raw_raf"], 1 / 3)
        self.assertAlmostEqual(a["raw_projected_area_cm2"], 18)
        self.assertEqual((a["C_calyx"], a["C_middle"], a["C_apex"]), (0, 0, 1))
        self.assertEqual(field.shape, (160, 160))
        self.assertEqual(geometry.shape, field.shape)
        self.assertEqual(field[-1, 80], 1)
        self.assertEqual(field[0, 80], 0)

    def test_color_exclusion(self):
        a, field, geometry = measure(
            self.frame, self.mask, (15, 0), (15, 59), 0.1, self.frame[:, :, 2]
        )
        self.assertEqual(a["raw_raf"], 0)
        self.assertTrue(np.isnan(a["C_apex"]))
        self.assertTrue(geometry[-1, 80] and np.isnan(field[-1, 80]))
        self.assertAlmostEqual(a["raw_projected_area_cm2"], 18)
