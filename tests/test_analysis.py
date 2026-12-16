"""Small synthetic records covering the decisions most sensitive to sampling."""

import unittest
import numpy as np
import pandas as pd
from src import alignment, models, splines, transitions
from src.pixels.analysis_definitions import intervals


def series(hours, apex, middle=None, calyx=None):
    d = pd.DataFrame(
        {
            "fruit": "synthetic",
            "timestamp": pd.Timestamp("2000-01-01") + pd.to_timedelta(hours, unit="h"),
        }
    )
    for key, v in zip(["apex", "middle", "calyx"], [apex, middle, calyx]):
        d["C_" + key] = v if v is not None else apex
        d["n_" + key] = 100
    return d


class TransitionTests(unittest.TestCase):
    def test_run_and_confirming_pair(self):
        d = series([0, 5, 24, 144, 149, 168], [0, 0.3, 0.8, 0.9, 0.92, 0.1])
        hit = transitions.region(d, "apex")
        self.assertEqual((hit["lower_h"], hit["upper_h"]), (5, 24))
        self.assertEqual(transitions.region(d, "apex", "A")["upper_h"], 144)
        self.assertEqual(hit["status"], "C")

    def test_long_gap_before_confirmation(self):
        d = series([0, 5, 24, 29, 154, 173], [0, 0.2, 0.3, 0.4, 0.6, 0.8])
        hit = transitions.region(d, "apex")
        self.assertEqual(hit["upper_h"] - hit["lower_h"], 125)
        self.assertAlmostEqual(hit["estimated_h"], 91.5)

    def test_regional_status(self):
        for values, code in [
            ([0] * 6, "NR"),
            ([0] * 5 + [0.8], "U"),
            ([0.8] * 6, "L"),
            ([0] * 4 + [0.5, 0.5], "C"),
        ]:
            d = series([0, 5, 24, 29, 48, 53], values)
            self.assertEqual(transitions.region(d, "apex")["status"], code)
            d.loc[0, "n_apex"] = 29
            self.assertEqual(transitions.region(d, "apex")["status"], "I")

    def test_touching_intervals(self):
        d = series(
            [0, 5, 24, 29, 48, 53, 72],
            [0, 0.6, 0.7, 0.8, 0.9, 0.9, 1],
            [0, 0.2, 0.7, 0.8, 0.9, 0.9, 1],
            [0, 0.1, 0.2, 0.2, 0.8, 0.9, 1],
        )
        _, p, o, _ = transitions.summarize(d, "reference")
        self.assertEqual(p.status.iloc[0], "touching")
        self.assertFalse(p.resolved.iloc[0])
        self.assertEqual(o.category.item(), "partial_order")

    def test_reverse_is_recognized(self):
        d = series(
            [0, 5, 24, 29, 48, 53, 72],
            [0, 0.1, 0.2, 0.2, 0.8, 0.9, 1],
            [0, 0.6, 0.7, 0.8, 0.9, 0.9, 1],
            [0, 0.1, 0.2, 0.2, 0.2, 0.9, 1],
        )
        _, p, o, _ = transitions.summarize(d, "reference")
        self.assertEqual(p.status.iloc[0], "second earlier")
        self.assertEqual(o.category.item(), "opposite_or_mixed")


class ModelTests(unittest.TestCase):
    def test_split_by_day(self):
        dates = np.repeat(np.arange(6), 2)
        np.testing.assert_array_equal(
            models.split_dates(np.repeat(np.arange(7), 2)), [False] * 10 + [True] * 4
        )
        with self.assertRaises(ValueError):
            models.split_dates(dates)

    def test_no_red_in_training(self):
        for name in models.names:
            np.testing.assert_array_equal(
                models.predict_raf(
                    np.arange(20), np.zeros(20), np.arange(20, 23), name
                ),
                np.zeros(3),
            )

    def test_missing_aicc(self):
        fit = models.compare(
            "RAF",
            "synthetic",
            "spline",
            np.arange(6),
            np.zeros(6),
            4,
            np.ones(2),
            np.zeros(2),
        )
        self.assertTrue(np.isfinite(fit["AIC"]))
        self.assertTrue(np.isnan(fit["AICc"]))

    def test_monotonicity(self):
        t = np.arange(30, dtype=float)
        y = t + 3 * np.sin(t)
        f, _ = splines.monotone_volume(t, y)
        self.assertGreaterEqual(f(0), -1e-8)
        self.assertTrue(np.all(np.diff(f(t)) >= -1e-9))
        g, _ = splines.fit_raf(t, y / 20)
        self.assertLessEqual(g(t[-1]), 1 + 1e-8)
        self.assertTrue(np.all(np.diff(g(t)) >= -1e-9))

    def test_gap_excludes_only_time_alignment(self):
        t = np.array([0.0, 1.0, 6.0, 7.0, 8.0])
        g = pd.DataFrame(
            dict(
                fruit="synthetic",
                elapsed_day=t,
                observed_RAF_pct=t,
                segment=[0, 0, 1, 1, 1],
            )
        )

        def color(x):
            return np.exp(-np.exp(4 - x))

        rows = []
        anchors = []
        day = alignment.align_fruit(
            g, lambda x: 10 * x, color, dict(t0=4.0, rate=1.0, K=1.0), rows, anchors
        )
        self.assertTrue(np.isnan(day).all())
        self.assertFalse(anchors[0]["anchor_included"])
        self.assertTrue(any(k == "3c" and np.isfinite(v) for _, k, _, v in rows))
        self.assertFalse(
            any(k == "3c" and x == 40 and np.isfinite(v) for _, k, x, v in rows)
        )

    def test_same_hour(self):
        d = pd.DataFrame(
            dict(
                id=range(4),
                timestamp=pd.to_datetime(
                    [
                        "2000-01-01 09:00",
                        "2000-01-01 14:00",
                        "2000-01-02 09:00",
                        "2000-01-03 14:00",
                    ]
                ),
                hour=[9, 14, 9, 14],
                fruit_id="synthetic",
                area_percent_max=25,
                volume_percent_max=15,
                raw_raf=[0.1, 0.2, 0.7, 0.9],
                occlusion_reviewed=False,
            )
        )
        a = intervals(d)
        self.assertEqual(a.eligible_24h.sum(), 1)
        self.assertEqual(a.loc[a.eligible_24h, "stage"].item(), 1)
