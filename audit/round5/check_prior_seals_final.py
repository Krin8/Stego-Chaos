from common import *
R=guard();out=[]
for rel in ['audit/naming/stageA_manifest.json','audit/mri/stageA_manifest.json','audit/mri/round2/stageA_manifest.json','audit/mri/round3/stageA_manifest.json','audit/mri/round4/stageA_manifest.json']:
 p=ROOT/rel
 if not p.exists():out.append(dict(manifest=rel,status='UNVERIFIED: missing'));continue
 m=read(p);items={}
 for key in ['outputs','output_sha256','scripts']:
  for name,h in m.get(key,{}).items():
   if isinstance(h,str) and len(h)==64:items[name]=h
 bad=[];checked=0
 for name,h in items.items():
  f=p.parent/name
  if not f.exists():bad.append(dict(path=str(f),reason='missing'));continue
  actual=sha(f);checked+=1
  if actual!=h:bad.append(dict(path=str(f),expected=h,actual=actual))
 out.append(dict(manifest=rel,manifest_sha256=sha(p),recorded_timestamp=m.get('timestamp',m.get('final_sealed_utc',m.get('sealed_utc'))),checked=checked,mismatches=bad));print(rel,checked,len(bad),flush=True)
dump(OUT/'prior_seal_verification_final.json',out)
