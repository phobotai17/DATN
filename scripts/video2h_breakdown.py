from pathlib import Path
import pandas as pd, numpy as np
p=Path('results/full_three_voting/video2h')
results=[]
for name in ['original','recovery','botsort']:
    d=pd.read_csv(p/(name+'.csv.gz'),usecols=['frame','id','raw','voted','confidence'])
    assert not d.duplicated(['frame','id']).any()
    g=d.groupby('id')
    dt=g.frame.diff()
    d['gap']=dt>1
    d['long']=dt>16
    d['missing']=(dt-1).fillna(0)
    d['short']=g.frame.transform('size')<=5
    d['label']=g.voted.transform('last')
    d['low']=d.confidence<=.25
    d['first']=dt.isna()
    d['block']=(d.frame//18000).clip(upper=11)
    print(name,len(d),d.frame.min(),d.frame.max(),d.long.sum(),(dt-1)[dt>1].median(),d.missing.sum()/d.gap.sum(),d.low.sum(),d[d.gap].missing.quantile(.9))
    for col in ['label','block']:
        a=d.groupby(col).agg(obs=('id','size'),starts=('first','sum'),gaps=('gap','sum'),long=('long','sum'),missing=('missing','sum'),low=('low','sum'))
        a['rate']=1000*a.gaps/a.obs
        results.append(a.rename_axis('group').reset_index().assign(method=name,kind=col))
    print(results[-2].round(2).to_string(index=False))
    del g,d
s=pd.concat(results)
s.to_csv(p/'breakdown.csv',index=False)
print(s.query("kind=='block'").pivot(index='group',columns='method',values='rate').round(2))
