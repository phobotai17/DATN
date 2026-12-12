"""Build a local, searchable review page and verify each clip by decoding it."""
import json,html
from datetime import timedelta
import pandas as pd
import cv2
from scripts.full_video2h_rules import OUT, DATA, VIDEO, AlertEvidence

def main():
    coverage=json.loads((OUT/'coverage.json').read_text())
    events=[json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    assert len(events)==coverage['events']
    ids={r['track_id'] for r in events}
    boxes={}
    for df in pd.read_csv(DATA/'botsort.csv.gz',chunksize=80000):
        for f,i,_,v,c,x,y,u,w in df[df.id.isin(ids)].itertuples(index=False,name=None):
            boxes[i,f]=tuple(map(round,(x,y,u,w)))
    cap=cv2.VideoCapture(str(VIDEO))
    encoder=AlertEvidence(OUT)
    try:
        for k,e in enumerate(events,1):
            i=e['track_id']
            f=e['frame']
            first=max(0,f-90)
            last=min(coverage['frames']-1,f+90)
            cap.set(1,first)
            assert round(cap.get(1))==first
            samples=[]
            for j in range(first,last+1):
                assert cap.grab()
                if (j-first)%2 and j not in (f,last):continue
                ok,img=cap.retrieve()
                assert ok
                samples.append((j/30,img,{i:boxes.get((i,j))}))
            e['clip']=f'clips/track_{i}_{k:04d}.mp4'
            e['at']=str(timedelta(seconds=int(f/30)))
            e['clip_status']='saved'
            file=OUT/e['clip']
            encoder._encode(e,samples)
            check=cv2.VideoCapture(str(file))
            decoded=0
            while check.read()[0]: decoded+=1
            check.release()
            assert decoded==round((last-first)/30*encoder.fps)+1
            encoder._record(e,'saved')
            if k%20==0:print(k,len(events),flush=True)
    finally:
        cap.release()
        encoder.close()
    df=pd.DataFrame(events)
    df.to_csv(OUT/'details.csv',index=False,encoding='utf-8-sig')
    print(df.groupby(['event','zone','vehicle_class']).size(),df.track_id.nunique(),flush=True)
    print(pd.crosstab((df.frame//18000).clip(upper=11),df.event))
    build_page(events)

def build_page(events):
    reasons = {"outer_reverse":"Đi ngược liên tục sát mép ngoài", "outer_edge":"Sát mép ngoài làn", "near_divider":"Sát vạch phân làn",
               "short_reverse":"Đoạn ngược ngắn", "limited_geometry":"Thiếu dữ liệu hình học",
               "sustained_reverse":"Đi ngược liên tục"}
    for event in events:
        event.setdefault("review_note", reasons.get(event.get("reason"), ""))
    records=json.dumps(events,ensure_ascii=False).replace('<',r'\u003c')
    page="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rà soát cảnh báo video2h</title><style>
body{background:#101d28;color:#edf5fa;font:16px system-ui;margin:3vw}main{display:grid;grid-template-columns:1fr 1.4fr;gap:22px}video{width:100%;border-radius:10px}button,input{font:inherit;color:inherit;background:#20384a;padding:12px;border:none;border-radius:6px;margin-bottom:5px;box-sizing:border-box;width:100%;text-align:left}button:hover,button.active{background:#08695f}button{cursor:pointer}#list{max-height:65vh;overflow:auto}p{color:#b2cad9}@media(max-width:720px){main{display:flex;flex-direction:column-reverse}#list{max-height:38vh}}</style>
<h1>Rà soát cảnh báo · video2h</h1><p>Vàng: nghi lấn làn. Đỏ: nghi ngược chiều hoặc đổi hướng gấp. Cảnh báo cần được đối chiếu với hình ảnh thực tế.</p>
<main><section><input id="filter" placeholder="Tìm ID, thời gian, vùng hoặc lấn làn"><p id="count"></p><div id="list"></div></section>
<section><video id="player" controls muted playsinline></video><h2 id="title"></h2><p id="info"></p></section></main>
<script>
const rows=RECORDS, el=id=>document.getElementById(id), labels={lane_encroachment:'Nghi lấn làn',zone_wrong_way:'Nghi ngược chiều',abrupt_turn:'Đổi hướng gấp',relative_speed:'Nhanh hơn nhóm',relative_slow:'Chậm hơn nhóm'};
function show(r,b){document.querySelectorAll('button').forEach(t=>t.classList.remove('active')); b.classList.add('active');el('player').src=r.clip;el('title').textContent=labels[r.event]+' · ID '+r.track_id;el('info').textContent=[r.at,r.vehicle_class,r.zone,r.review_note,r.box_share!=null?Math.round(r.box_share*100)+"% đáy khung trong làn":"",r.lane_depth!=null?"Sâu "+Math.round(r.lane_depth*100)+"% bề rộng làn":"",r.reverse_widths!=null?"Đi ngược "+r.reverse_widths+" lần bề rộng làn":"",r.median_distance_px&&r.median_distance_px+" px tới vạch",r.angle_deg&&r.angle_deg+'°',r.reverse_px&&r.reverse_px+' px',r.duration_s&&r.duration_s+' giây'].filter(Boolean).join(' · ')}
function render(){let a=rows.filter(r=>(JSON.stringify(r)+labels[r.event]).toLowerCase().includes(el('filter').value.toLowerCase()));el('count').textContent=a.length+' / '+rows.length+' cảnh báo';el('list').replaceChildren();for(const r of a){let b=document.createElement('button');b.textContent=(r.level==='yellow'?'🟡 ':r.level==='red'?'🔴 ':'↪ ')+r.at+' · #'+r.track_id+' · '+r.zone+' · '+labels[r.event]+(r.review_note?' · '+r.review_note:'');b.onclick=()=>{show(r,b);el('player').play()};el('list').append(b)}if(a.length)show(a[0],el('list').firstChild);else el('player').removeAttribute('src')}
el('filter').oninput=render;render()</script></html>"""
    (OUT/'review.html').write_text(page.replace('RECORDS',records),encoding='utf8')
if __name__=='__main__':main()
