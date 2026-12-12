import json
import unittest
from pathlib import Path

from src.origin_zones import OriginZoneCounter


class OriginZoneTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "docs/intersection_profile.example.json"
        self.counter = OriginZoneCounter(json.loads(path.read_text(encoding="utf-8")))

    def test_overlap_and_unknown(self):
        self.counter.update(0, {1: (300, 390), 2: (130, 240)})
        result = self.counter.update(1, dict.fromkeys([1, 2, 3], (300, 240)))
        self.assertEqual(result["zones"], {"zone_south": 1, "zone_west": 1})
        self.assertEqual((result["total"], result["unknown_origin"]), (3, 1))
        result = self.counter.update(2, {1: (450, 240), 2: (300, 240)})
        self.assertEqual(result["origins"][1], "zone_south")
        self.assertEqual((sum(result["zones"].values()), result["total"]), (1, 2))

    def test_touch_jitter_wrong_direction_and_extension(self):
        for t, y in enumerate([390, 380, 379, 380, 381, 390]):
            result = self.counter.update(t, {1: (300, y), 2: (400, y), 3: (320, 760-y)})
            self.assertTrue(all(v is None for v in result["origins"].values()))

    def test_missing_frame_and_time_gap(self):
        self.counter.update(0, {1: (300, 390)})
        self.counter.update(1, {})
        self.assertIsNone(self.counter.update(2, {1: (300, 240)})["origins"][1])
        self.counter.update(3, {1: (300, 390)})
        self.assertIsNone(self.counter.update(8, {1: (300, 240)})["origins"][1])

    def test_finite_segment(self):
        self.counter.update(0, {1: (400, 390)})
        self.assertIsNone(self.counter.update(1, {1: (400, 350)})["origins"][1])

    def test_confirmed_origin_survives_only_short_absence(self):
        self.counter.update(0, {1: (300, 390)})
        self.counter.update(.3, {1: (300, 240)})
        self.assertEqual(self.counter.update(.6, {})["total"], 0)
        self.assertEqual(self.counter.update(.9, {1: (300, 240)})["origins"][1], "zone_south")
        self.assertIsNone(self.counter.update(3, {1: (300, 240)})["origins"][1])

    def test_tracker_measurement_and_new_session(self):
        from src.traffic_analytics import TrafficAnalytics
        path = Path(__file__).resolve().parents[1] / "docs/intersection_profile.example.json"
        profile = json.loads(path.read_text(encoding="utf-8"))
        engine = TrafficAnalytics(profile)

        def track(i, x, y):
            return dict(track_id=i, loai="xe_may", x1=x-5, x2=x+5, y2=y)

        engine.update(0, [track(1, 300, 390), track(2, 130, 240)])
        overlap = [track(i, 300, 240) for i in [1, 2, 3, 3]]
        row = engine.update(1, overlap)
        self.assertEqual(row["intersection"], {"total": 3, "unknown_origin": 1})
        self.assertEqual([(z["total"], z["xe_may"]) for z in row["zones"]], [(1, 1), (1, 1)])
        self.assertEqual(TrafficAnalytics(profile).update(0, overlap)["intersection"]["unknown_origin"], 3)
