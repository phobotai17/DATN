import unittest
from src.traffic_analytics import TrafficAnalytics, camera_profile


def evaluate(xs, step=4, confidence=.85, expand=False, width=40):
    cfg = {'zones': {
        'in': {'role':'entry','polygon':[[0,0],[.5,0],[.5,1],[0,1]],'vector':[0,-1]},
        'out': {'role':'exit','polygon':[[.5,0],[1,0],[1,1],[.5,1]],'vector':[0,1]}}}
    engine = TrafficAnalytics(camera_profile(cfg,640,360))
    for i in range(31):
        rows = [dict(track_id=j,loai='xe_may',conf=confidence,x1=x-width/2,x2=x+width/2,
                     y1=50 if expand else 50+step*i,y2=120+step*i) for j,x in enumerate(xs)]
        engine.update(i/30,rows)
    return engine.alerts


class TestReviewedCases(unittest.TestCase):
    def test_box_expansion(self):
        self.assertFalse(evaluate([180],expand=True))

    def test_weak_observations(self):
        self.assertFalse(evaluate([180],confidence=.22))

    def test_short_straddle(self):
        self.assertFalse(evaluate([315],step=1.35,width=60))

    def test_outer_edge(self):
        alert, = evaluate([8],width=50)
        self.assertEqual((alert['event'],alert['reason']),('lane_encroachment','outer_edge'))

    def test_parallel_vehicles(self):
        self.assertEqual(len(evaluate([150,187])),2)

    def test_duplicate_boxes(self):
        self.assertEqual(len(evaluate([150,151])),1)
