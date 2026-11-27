from pathlib import Path
import hashlib,json,time,datetime
O=Path(__file__).resolve().parent;D=O.parents[1]/'external_data/amos22'
result={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':[],'external_labels_decoded':0,'exception':'User authorized whole-archive checksum; opaque compressed label bytes are read as part of archive, no label member decoded.'}
for name,expected in [('labeled_data_meta_0000_0599.csv','524fdc33d32ca06b37ae4b5ff4ddf5f4'),('amos22.zip','67717b2a483ac0744c89c3016b7aaef7')]:
 p=D/name
 if p.stat().st_flags&0x40000000:raise SystemExit('STOP online-only '+str(p))
 h=hashlib.md5();s=hashlib.sha256();n=0;t=time.monotonic();last=t
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024):
   h.update(b);s.update(b);n+=len(b)
   if time.monotonic()-last>20: print(name,round(n/p.stat().st_size*100,1),'%',flush=True);last=time.monotonic()
 r={'path':str(p),'bytes':n,'md5':h.hexdigest(),'expected_md5':expected,'sha256':s.hexdigest(),'matches':h.hexdigest()==expected,'seconds':time.monotonic()-t};result['files'].append(r)
 (O/'AMOS_CHECKSUMS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(r),flush=True)
 if not r['matches']:raise SystemExit('STOP: checksum mismatch')
result['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(O/'AMOS_CHECKSUMS.json').write_text(json.dumps(result,indent=2)+'\n')
