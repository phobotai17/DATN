import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.prepare_origin_forecast import minute_bins, read_session, write_dataset


class ForecastPreparationTests(unittest.TestCase):
    def test_irregular_intervals_split_at_minute_boundary(self):
        times = np.array([58., 59., 61., 65.])
        _, coverage, means = minute_bins(times, np.array([[0], [6], [9], [20]]), 2.)
        np.testing.assert_equal(coverage, [2., 1.])
        np.testing.assert_equal(means[:, 0], [3., 6.])

    def prepare(self, directory, missing=False):
        source = directory / "telemetry.jsonl"
        with source.open("w", encoding="utf8") as f:
            for t in range(1081):
                if missing and t == 901:
                    continue
                n = 2 if t < 900 else 5 if t == 900 else 8
                row = dict(time_s=t, zones=[dict(zone="A", total=n)],
                           intersection=dict(total=n+1, unknown_origin=1))
                f.write(json.dumps(row) + "\n")
        return write_dataset(source, directory, 1.5)

    def test_history_target_and_both_predictions(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            report = self.prepare(directory)
            self.assertEqual(report["valid_origins"], 1)
            with (directory/"windows.csv").open() as f:
                zone, total = csv.DictReader(f)
            self.assertEqual((zone["origin_s"], zone["target_end_s"]), ("900", "1080"))
            self.assertTrue(all(float(zone[f"lag_{i}_min"]) == 2 for i in range(1,16)))
            self.assertEqual((float(zone["persistence"]), float(zone["recent_60s_mean"])), (5, 2))
            self.assertAlmostEqual(float(zone["target_mean_count"]), (5+179*8)/180)
            self.assertAlmostEqual(float(total["target_mean_count"]), float(zone["target_mean_count"])+1)
            self.assertAlmostEqual(report["metrics"][0]["mae"], float(zone["target_mean_count"])-5)

    def test_gap_in_target_rejects_whole_window(self):
        with TemporaryDirectory() as temp:
            report = self.prepare(Path(temp), missing=True)
            self.assertEqual((report["valid_origins"], report["excluded_origins"]), (0, 1))
            self.assertEqual(report["metrics"], [])

    def test_legacy_total_is_never_inferred(self):
        with self.assertRaisesRegex(ValueError, "missing intersection"):
            read_session(['{"time_s":0,"zones":[]}'])
