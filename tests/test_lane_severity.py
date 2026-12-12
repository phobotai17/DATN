import unittest
from src.traffic_analytics import camera_profile, TrafficAnalytics


def classify(x, width=30, step=3, scale=1, updates=None):
    cfg = {"zones":{
        "in":{"polygon":[[0,0],[.5,0],[.5,1],[0,1]],"role":"entry","vector":[0,-1]},
        "out":{"polygon":[[.5,0],[1,0],[1,1],[.5,1]],"role":"exit","vector":[0,1]}}}
    engine = TrafficAnalytics(camera_profile(cfg,640*scale,360*scale))
    for i in range(55 if callable(x) else 36):
        center = x(i) if callable(x) else x
        row = dict(track_id=3,loai="xe_may",x1=(center-width/2)*scale,x2=(center+width/2)*scale,
                   y2=(140+i*step)*scale)
        result = engine.update(i/30,[row])
        if updates is not None:
            updates.extend(a["event"] for a in result["alerts"])
    return engine.alerts


class TestSeverity(unittest.TestCase):
    def test_green(self):
        self.assertEqual(classify(260,step=-3),[])
        self.assertEqual(classify(260,step=0),[])
    def test_yellow(self):
        for x,w in [(314,30),(279,200)]:
            event, = classify(x,w)
            self.assertEqual(event['event'],'lane_encroachment')
            self.assertEqual(event['level'],'yellow')
    def test_short(self):
        event, = classify(230,step=1.5)
        self.assertEqual(event['reason'],'short_reverse')
    def test_red(self):
        for scale in [1,2]:
            event, = classify(230,step=4,scale=scale)
            self.assertEqual(event['event'],'zone_wrong_way')
            self.assertEqual(event['level'],'red')
            self.assertEqual(event['box_share'],1.)
            self.assertEqual(event['deep_fraction'],1.)

    def test_upgrade_once(self):
        updates = []
        event, = classify(lambda i: 314 - 2 * max(0, i-13), step=4, updates=updates)
        self.assertEqual(updates, ["lane_encroachment", "zone_wrong_way"])
        self.assertEqual(event["level"], "red")

    def test_reverse_before_return_to_lane(self):
        path = lambda i: 276 + 1.05*i
        event, = classify(path, width=40, step=4)
        self.assertEqual(event["level"], "red")
        self.assertLess(event["deep_fraction"], .60)
        event, = classify(path, width=80, step=4)
        self.assertEqual(event["level"], "yellow")

    def test_curb_clearance(self):
        event, = classify(22, width=60, step=4)
        self.assertEqual(event["reason"], "outer_edge")

    def test_sustained_outer_reverse(self):
        updates = []
        event, = classify(22, width=60, step=6, updates=updates)
        self.assertEqual(updates, ["lane_encroachment", "zone_wrong_way"])
        self.assertEqual(event["reason"], "outer_reverse")
        self.assertGreaterEqual(event["duration_s"], .8)
        self.assertEqual(classify(8, width=60, step=6)[0]["level"], "yellow")
        self.assertEqual(classify(22, width=60, step=-3), [])

    def test_late_upgrade_csv(self):
        import csv
        import tempfile
        from pathlib import Path
        from src.alert_evidence import AlertEvidence
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            evidence = AlertEvidence(Path(directory))
            evidence._encode = lambda *args: None
            frame = np.zeros((10, 10, 3), dtype=np.uint8)
            try:
                evidence._record(dict(track_id=3, event="lane_encroachment"), "saved")
                evidence._record(dict(track_id=3, event="abrupt_turn"), "saved")
                evidence.update(6, frame, [], [dict(time_s=6, track_id=3, event="zone_wrong_way")], frame.shape)
            finally:
                evidence.close()
            with (Path(directory) / "violations.csv").open(encoding="utf-8-sig") as stream:
                self.assertEqual([r["event"] for r in csv.DictReader(stream)], ["abrupt_turn", "zone_wrong_way"])
