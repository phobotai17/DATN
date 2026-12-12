import unittest
from src.traffic_analytics import camera_profile, TrafficAnalytics


def run(points, role='entry', fps=30):
    region = {'polygon': [[0,0],[1,0],[1,1],[0,1]], 'role': role, 'vector':[0,-1]}
    engine = TrafficAnalytics(camera_profile({'zones':{'lane':region}},640,360))
    for i,xy in enumerate(points):
        rows=[] if xy is None else [dict(track_id=7,loai='xe_may',x1=xy[0]-5,x2=xy[0]+5,y2=xy[1])]
        engine.update(i/fps,rows)
    return engine.alerts


class DirectionTest(unittest.TestCase):
    def test_valid_wrong_direction_once(self):
        for fps in [10,15,30]:
            events=run([(250,70+70*i/fps) for i in range(2*fps)],fps=fps)
            self.assertEqual([x['event'] for x in events],['zone_wrong_way'])
            self.assertGreater(events[0]['reverse_px'],15)
    def test_no_false_warning(self):
        self.assertFalse(run([(250,280-i*2) for i in range(90)]))
        self.assertFalse(run([(250,120+(i%3)) for i in range(90)]))
        self.assertFalse(run([(250,120 if i<18 else 148) for i in range(60)]))
        self.assertFalse(run([(1,50+i*2) for i in range(60)]))
        self.assertFalse(run([(250,50+i*2) if i%15 else None for i in range(60)]))
    def test_shared_area_turn(self):
        path=[(150+4*min(i,15),250-4*max(i-15,0)) for i in range(32)]
        self.assertFalse(run(path,'core'))
        self.assertFalse(run(path,'side'))
        self.assertEqual([a['event'] for a in run(path)],['abrupt_turn'])
    def test_direction_scale(self):
        p=camera_profile({'zones':{'a':{'polygon':[[0,0],[1,0],[1,1]],'role':'exit','vector':[.5,1]}}},640,360)
        self.assertEqual(p['directions']['a'],[320,360])
