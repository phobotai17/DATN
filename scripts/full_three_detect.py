"""Cache every detection for video2h. Resume at the first missing chunk."""
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import os
ROOT=Path("results/full_three_voting")
VIDEOS = {"video2h": Path("video2h.mp4")}
STEP=1200

def info(path):
    cap=cv2.VideoCapture(str(path))
    n,w,h,fps=[int(cap.get(i)) for i in (7,3,4,5)]
    cap.release()
    assert n>210000 and (w,h,fps)==(640,360,30),(path,n,w,h,fps)
    return n

def main():
    from ultralytics import YOLO
    model=YOLO("data/goi_ban_giao_B/models/best_v2.pt")
    batch=int(os.getenv("RAIN_BATCH","6"))
    for name,path in VIDEOS.items():
        count=info(path)
        print(name,count,flush=True)
        out=ROOT/name
        out.mkdir(parents=True,exist_ok=True)
        cap=None
        for start in range(0,count,STEP):
            file=out/f"d{start}.npz"
            if file.exists():
                assert cap is None
                continue
            if cap is None:
                cap=cv2.VideoCapture(str(path))
                if start:
                    assert cap.set(1,start) and int(cap.get(1))==start
            t=perf_counter()
            rows=[]
            end=min(count,start+STEP)
            for i in range(start,end,batch):
                frames=[cap.read()[1] for _ in range(min(batch,end-i))]
                if any(x is None for x in frames):raise IOError(i)
                results=model.predict(frames,conf=.1,imgsz=960,classes=[0,1,2,3],device=0,quantize=16,verbose=False)
                assert len(results)==len(frames)
                for j,r in enumerate(results):
                    b=r.boxes.data.cpu().numpy()
                    rows.append(np.column_stack((np.full(len(b),i+j),b)))
            tmp=file.with_suffix(".partial.npz")
            elapsed=perf_counter()-t
            np.savez(tmp,rows=np.vstack(rows).astype('float32'),frames=end-start,seconds=elapsed)
            tmp.replace(file)
            print(name,end,round((end-start)/elapsed,1),flush=True)
        if cap:
            assert not cap.read()[0]
            cap.release()
if __name__=="__main__": main()
