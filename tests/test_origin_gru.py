import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from src.origin_gru import OriginGRU, load_windows, train


class OriginGRUTest(unittest.TestCase):
    def test_session_grouping_and_training_roundtrip(self):
        with TemporaryDirectory() as tmp:
            sessions = []
            for i in range(2):
                path = Path(tmp)/f"session{i}.csv"
                sessions.append(path)
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["origin_s","target_end_s","scope","zone",
                                     *[f"lag_{k}_min" for k in range(15,0,-1)],"target_mean_count"])
                    for name, count in [("west",2),("",8),("east",1)]:
                        writer.writerow([900,1080,"zone" if name else "intersection",name,
                                         *[count+i+t for t in range(15)],count+i+20])
            x,y,zones = load_windows(sessions)
            self.assertEqual(zones, ["east","west"])
            self.assertEqual(x.shape, (2,15,3))
            self.assertEqual(x[1,-1].tolist(), [16,17,23])
            self.assertEqual(y[0].tolist(), [21,22,28])
            model = train(sessions[:1], epochs=1)
            torch.testing.assert_close(model.center, x[0].mean(0))
            pred = model.predict(x,zones)
            self.assertEqual(pred.shape,y.shape)
            self.assertTrue(torch.isfinite(pred).all())
            checkpoint = Path(tmp)/"model.pt"
            model.save(checkpoint)
            restored = OriginGRU.load(checkpoint)
            torch.testing.assert_close(pred, restored.predict(x,zones), rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restored.predict(x,zones[::-1])
            with self.assertRaises(ValueError):
                load_windows(sessions, ["east"])
            with self.assertRaises(ValueError):
                load_windows([path,path])
