"""Full continuous replay of video2h with the current Gradio alert rules."""
from pathlib import Path
from itertools import groupby
from time import perf_counter
import json
import cv2
import pandas as pd
from src.traffic_analytics import TrafficAnalytics,camera_profile
from src.alert_evidence import AlertEvidence

OUT=Path('results/rule_review/full_video2h_footprint')
DATA=Path('results/full_three_voting/video2h')
PROFILE=Path('configs/zones/video2h_voting.json')
VIDEO=Path('video2h.mp4')
CLASSES=['xe_hoi','xe_may','xe_tai','bus']

def observations():
    for chunk in pd.read_csv(DATA/'botsort.csv.gz',chunksize=50000):
        yield from chunk.itertuples(index=False,name=None)

def replay():
    OUT.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(DATA/'botsort_metrics.csv').iloc[0]
    cap=cv2.VideoCapture(str(VIDEO))
    n=int(cap.get(7))
    assert n==metrics.frames and [cap.get(k) for k in (3,4,5)]==[640,360,30]
    cap.release()
    cfg=PROFILE.read_bytes()
    (OUT/'profile.json').write_bytes(cfg)
    engine=TrafficAnalytics(camera_profile(json.loads(cfg),640,360))
    groups=groupby(observations(),key=lambda r:r[0])
    batch=next(groups,None)
    ids=set()
    count=0
    start=perf_counter()
    with (OUT/'updates.jsonl').open('w',encoding='utf8') as log:
        for frame in range(n):
            tracks=[]
            if batch and batch[0]==frame:
                for f,i,_,v,c,x,y,u,w in batch[1]:
                    tracks.append(dict(track_id=i,loai=CLASSES[v],conf=c,x1=x,y1=y,x2=u,y2=w))
                    ids.add(i)
                batch=next(groups,None)
            count+=len(tracks)
            result=engine.update(frame/30,tracks)
            for event in result['alerts']:
                vehicle=next(t for t in tracks if t['track_id']==event['track_id'])
                event.update(frame=frame, vehicle_class=vehicle['loai'])
                print(json.dumps(event),file=log,flush=True)
            if (frame+1)%18000==0:
                print(frame+1,len(engine.alerts),round(perf_counter()-start,1),flush=True)
    assert batch is None and count==metrics.observations and len(ids)==metrics.ids
    with (OUT/'events.jsonl').open('w',encoding='utf8') as log:
        for event in engine.alerts:
            print(json.dumps(event),file=log)
    summary=dict(frames=n, observations=count, ids=len(ids), events=len(engine.alerts),seconds=perf_counter()-start)
    (OUT/'coverage.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=='__main__':
    replay()
