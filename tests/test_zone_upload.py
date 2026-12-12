import unittest
from src.traffic_analytics import camera_profile, TrafficAnalytics


class ZoneUploadTest(unittest.TestCase):
    def test_normalized(self):
        profile = {"zones": {"CORE": {"polygon": [[0,0],[1,0],[1,1],[0,1]]}},
                   "count_line": [[.18,.35],[.61,.35]]}
        p = camera_profile(profile, 640, 360)
        self.assertEqual(p["zones"]["CORE"][2], [639,359])
        self.assertAlmostEqual(p["count_line"][0][1], 126)
        self.assertAlmostEqual(p["count_line"][1][0], 390.4)
        self.assertEqual(TrafficAnalytics(p).region((320,180)), "CORE")
        self.assertNotIn("frame_size", profile)

    def test_pixel_profile(self):
        p = {"frame_size":[640,360],"zones":{"road":[[0,0],[639,0],[639,359]]}}
        self.assertEqual(camera_profile(p,640,360),p)
        with self.assertRaises(ValueError):
            camera_profile(p,1280,720)

    def test_invalid(self):
        for poly in ([],[[0,0],[1,1],[1,2]],[[0,0],[1,1],[1,1]]):
            with self.assertRaises(ValueError):
                camera_profile({"zones":{"bad":{"polygon":poly}}},640,360)
        with self.assertRaises(ValueError):
            camera_profile({"zones":{"a":{"polygon":[[0,0],[1,0],[1,1]]}},
                            "count_line":[[0,0],[1,1]]},640,360)

    def test_editor_preserves_replay_geometry(self):
        import json
        from pathlib import Path
        from src.zone_editor import parse_profile_json
        raw = (Path(__file__).resolve().parents[1] / "configs/zones/video2h_voting.json").read_text()
        offline = camera_profile(json.loads(raw), 640, 360)
        live = camera_profile(parse_profile_json(raw), 640, 360)
        for field in ("zones", "directions", "zone_roles", "count_line"):
            self.assertEqual(live[field], offline[field])
        self.assertEqual(set(TrafficAnalytics(live).dividers), set(offline["directions"]))

    def test_direction_toggle_preserves_occupancy(self):
        profile = {"frame_size": [640, 360], "directions": {"road": [0, -1]},
                   "zones": {"road": [[0, 0], [639, 0], [639, 359], [0, 359]]}}
        enabled = TrafficAnalytics(profile)
        disabled = TrafficAnalytics(profile, direction_enabled=False)
        for i in range(32):
            rows = [dict(track_id=1, loai="xe_may", x1=100, x2=130, y2=100+4*i)]
            self.assertEqual(enabled.update(i/30, rows)["zones"], disabled.update(i/30, rows)["zones"])
        self.assertEqual([a["event"] for a in enabled.alerts], ["zone_wrong_way"])
        self.assertEqual(disabled.alerts, [])
