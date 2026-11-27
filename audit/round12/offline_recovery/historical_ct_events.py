import hashlib,json,re
from pathlib import Path
from collections import Counter,defaultdict
a=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
find=re.compile(r'/labels/CT_(5|6|8|30)_\d+\.png$',re.I)
ledgers=['round7/stageB_ledger.json','round8/stageB_ledger.json','round9/amended/stageB_scoring_ledger.json']
rows=[]
def events(x):
    if isinstance(x,list):
        for item in x:yield from events(item)
    if isinstance(x,dict):
        if isinstance(x.get('path'),str):yield x['path']
        else:
            for v in x.values():yield from events(v)
for name in ledgers:
    p=a/name
    b=p.read_bytes();freq=Counter();paths=defaultdict(set)
    for item in events(json.loads(b)):
        m=find.search(item)
        if m:
            key=m.group(1);freq[key]+=1;paths[key].add(item)
    rows.append(dict(source=name,sha256=hashlib.sha256(b).hexdigest(),events=freq,unique={k:len(v) for k,v in paths.items()}))
p=a/'round10/LABEL_USE_LEDGER.json';b=p.read_bytes();v=json.loads(b);rows.append(dict(source=str(p.relative_to(a)),sha256=hashlib.sha256(b).hexdigest(),zero_label_file_opens=v['label_file_opens']==0))
(out/'historical_ct_events.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
