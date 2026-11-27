from support import *
paths=[Path(x) for x in (PARENT/'ONLINE_ONLY_REQUIRED_PARITY.txt').read_text().splitlines() if x.strip()];rows=[]
for p in paths:
 try:
  st=p.stat();rows.append({'path':str(p),'flags':st.st_flags,'bytes':st.st_size,'online_only':bool(st.st_flags&0x40000000)})
 except OSError as e:rows.append({'path':str(p),'error':str(e)})
bad=[x for x in rows if x.get('error') or x.get('online_only')]
assert sha(PARENT/'DECLARED_ADDENDUM_4.md')=='b8b8b0ab8953d1bb05322369bb4b086af550fff1c868074c78ff77e75bd98307'
dump('AVAILABILITY.json',{'method':'stat flags only; no listed content opened','count':len(rows),'unavailable':bad,'rows':rows,'free_GiB':gate('availability'),'labels_opened':0})
print(json.dumps({'count':len(rows),'unavailable':bad}),flush=True)
if bad:raise RuntimeError('STOP unavailable')
