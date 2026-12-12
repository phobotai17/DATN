"""Stream cached detections into each video2h tracker without resetting at chunk boundaries."""
from collections import Counter, defaultdict
from time import perf_counter, sleep
from types import SimpleNamespace
import csv
import gzip
import numpy as np
import pandas as pd
from scripts.full_three_detect import ROOT, VIDEOS, STEP, info

def evaluate(folder, count, method):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    bot, base = method=="botsort", method=="original"
    args=SimpleNamespace(track_low_thresh=.1,track_high_thresh=.25,new_track_thresh=.25 if base else .35,
        track_buffer=30,match_thresh=.8,fuse_score=True,tracker_type="botsort" if bot else "bytetrack",
        gmc_method="none",proximity_thresh=.5,appearance_thresh=.8,with_reid=False,model="auto")
    tracker=(BOTSORT if bot else BYTETracker)(args)
    votes=defaultdict(Counter)
    last={}
    sizes=Counter()
    stats=dict.fromkeys("gaps missing raw_flips voted_flips jumps adjacent_jumps observations high".split(),0)
    detect_time=track_time=0.
    temp=folder/(method+".partial.gz")
    with gzip.open(temp,"wt",newline="",compresslevel=1) as out:
        writer=csv.writer(out)
        writer.writerow("frame id raw voted confidence x1 y1 x2 y2".split())
        for start in range(0,count,STEP):
            file=folder/f"d{start}.npz"
            while not file.exists(): sleep(5)
            with np.load(file) as chunk:
                a=chunk["rows"]
                n=int(chunk["frames"])
                assert n==min(STEP,count-start)
                detect_time+=float(chunk["seconds"])
            for f,b in enumerate(np.split(a,np.searchsorted(a[:,0],np.arange(start+1,start+n))),start):
                t=perf_counter()
                rows=tracker.update(Boxes(b[b[:,5]>(.25 if base else .1),1:].copy(),(360,640)))
                results=[]
                for r in rows:
                    tid,score,c=int(r[4]),float(r[5]),int(r[6])
                    votes[tid][c]+=score
                    v=votes[tid].most_common(1)[0][0]
                    results.append((f,tid,c,v,score,*r[:4]))
                track_time+=perf_counter()-t
                writer.writerows(results)
                for _,tid,c,v,score,x1,y1,x2,y2 in results:
                    x,y=(x1+x2)/2,(y1+y2)/2
                    if tid in last:
                        prev,raw,voted,px,py,size=last[tid]
                        dt=f-prev
                        assert dt>0
                        jump=int(np.hypot(x-px,y-py)>max(10,.7*size))
                        stats["gaps"]+=dt>1
                        stats["missing"]+=dt-1
                        stats["jumps"]+=jump
                        stats["adjacent_jumps"]+=jump*(dt==1)
                        stats["raw_flips"]+=raw!=c
                        stats["voted_flips"]+=voted!=v
                    last[tid]=(f,c,v,x,y,np.hypot(x2-x1,y2-y1))
                    sizes[tid]+=1
                    stats["observations"]+=1
                    stats["high"]+=score>.25
    assert f+1==count
    temp.replace(folder/(method+".csv.gz"))
    return dict(video=folder.name,method=method,frames=count,ids=len(last),short=sum(x<=5 for x in sizes.values()),
                **stats,detector_seconds=detect_time,tracker_seconds=track_time,tracker_fps=count/track_time)

def main():
    summary=[]
    for name,path in VIDEOS.items():
        folder=ROOT/name
        count=info(path)
        for method in ["original","recovery","botsort"]:
            result=folder/(method+"_metrics.csv")
            if not result.exists():
                metrics=evaluate(folder,count,method)
                print(metrics,flush=True)
                pd.DataFrame([metrics]).to_csv(result,index=False)
            summary.append(pd.read_csv(result))
            pd.concat(summary).to_csv(ROOT/"summary.csv",index=False)
    assert len(summary)==3*len(VIDEOS)
    print("complete",flush=True)
if __name__=="__main__":main()
