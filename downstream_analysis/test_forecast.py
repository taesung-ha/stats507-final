"""Temporal regressions for issue, delayed verification and evaluation."""
from unittest import TestCase

import numpy as np
import pandas as pd

from downstream_analysis import forecast
from downstream_analysis.replay import DEMO, HERE, issue_payload, read_predictions, timestamp
from downstream_analysis.stream import forecast_events, observations


class ReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        frame = pd.read_parquet(HERE / "results" / "prepared.parquet")
        cls.forest = forecast.fit_forest(frame.loc[frame["split"] == "train"])
        cls.reports = observations(HERE / "demo" / "synthetic-ais.ndjson")

    def events(self, reports):
        return list(forecast_events(reports, self.forest, "constant_velocity"))

    def test_shortened_capture_preserves_issued_predictions(self):
        cutoff = self.reports[7][0]
        short = self.events(self.reports[:8])
        long = self.events(self.reports)
        self.assertTrue(short)
        self.assertEqual(short, [e for e in long if round(e.at.timestamp() * 1000) <= cutoff])
        for event in short:
            self.assertEqual(event.kind, "issue")
            self.assertEqual(issue_payload(event.payload), event.payload)

    def test_held_back_truth_and_fixture_match(self):
        expected = {(r["vessel_id"], r["observed_at"]): r for r in read_predictions(DEMO)}
        issued = set()
        verified = set()
        for event in self.events(self.reports):
            row = event.payload
            key = row["vessel_id"], row["observed_at"]
            if event.kind == "issue":
                issued.add(key)
                continue
            self.assertIn(key, issued)
            self.assertNotIn(key, verified)
            verified.add(key)
            reference = expected[key]
            self.assertGreaterEqual(event.at, timestamp(reference["target_at"]))
            self.assertAlmostEqual(row["target_latitude"], reference["target_latitude"])
            for name, error in row["errors_m"].items():
                self.assertAlmostEqual(error, reference["predictions"][name]["error_m"], places=5)
        self.assertEqual(verified, set(expected))
        self.assertGreater(len(issued), len(verified))  # capture ends mid-horizon

    def test_label_waits_for_right_bracket_or_expires(self):
        origin = {"latitude": 0.0, "longitude": 0.0}
        left = {"latitude": 0.0, "longitude": 0.001}
        right = {"latitude": 0.0, "longitude": 0.002}
        self.assertIsNone(forecast.label({280000: left}, [280000], origin, 300000))
        xy, available, method = forecast.label({280000: left, 320000: right},
                                               [280000, 320000], origin, 300000)
        self.assertEqual((available, method), (320000, "interpolated"))
        np.testing.assert_allclose(xy, (forecast.offset(origin, left) + forecast.offset(origin, right)) / 2)
        self.assertIsNone(forecast.label({280000: left, 400000: right},
                                         [280000, 400000], origin, 300000))
