"""Round14 scoped reads/writes and existing-seal checks; no inference."""
from pathlib import Path
import datetime as dt,hashlib,json,os,sys,zipfile
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent.parent;R13=ROOT/'audit/round13';B=R13/'stage_b_ct';PRED=R13/'external_single_run';ARCHIVE=ROOT/'external_data/amos22/amos22.zip'
FAILURES=['amos_0349','amos_0063','amos_0035','amos_0225','amos_0155','amos_0071'];ARMS=['A1','A2','A3','A4','A5']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(name,data):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def event(data):
 with (OUT/'access.jsonl').open('a') as f:f.write(json.dumps({'time':dt.datetime.now(dt.timezone.utc).isoformat(),**data})+'\n');f.flush();os.fsync(f.fileno())
def start(phase):
 assert sha(OUT/'PROTOCOL.md')==(OUT/'PROTOCOL.sha256').read_text().strip()
 auth=json.loads((B/'AUTHORIZATION.json').read_text());records=json.loads((PRED/'records.json').read_text());records={r['case_id']:r for r in records if r['route']=='CT'}
 allowed={r['image_receipt']['member']:('image',c) for c,r in records.items()}
 allowed.update({m.replace('/images','/labels'):('label',c) for m,(_,c) in list(allowed.items())})
 old=zipfile.ZipFile.open
 def guarded(self,name,mode='r',*a,**kw):
  if isinstance(self.filename,(str,os.PathLike)) and Path(self.filename).resolve()==ARCHIVE.resolve():
   member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
   if member not in allowed or mode!='r':raise RuntimeError('Unapproved ZIP member '+member)
   kind,case=allowed[member]
   if kind=='label' and phase!='labels':raise RuntimeError('Label access outside descriptive-label phase')
   event(dict(phase=phase,action='member_open',kind=kind,case=case,member=member,purpose='mean liver HU and requested failure overlays' if kind=='label' else 'image-only visual review' if phase=='images' else 'mean liver HU',MRI_label_opens=0))
  return old(self,name,mode,*a,**kw)
 zipfile.ZipFile.open=guarded
 def guard(name,args):
  if name in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('Network disabled')
  if name=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).absolute();mode=args[1] or '';flags=args[2] or 0
   if any(x in p.parts for x in ['labelsTr','labelsVa','labelsTs']):raise RuntimeError('Direct label path prohibited; guarded CT archive members only')
   write=any(x in mode for x in 'wax+') or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
   if write and not p.is_relative_to(OUT) and str(p)!='/dev/null':raise RuntimeError('Write outside Round14 '+str(p))
 sys.addaudithook(guard)
 return auth['ct_cases'],records

def verify():
 m=json.loads((B/'MANIFEST.json').read_text());assert sha(B/'MANIFEST.json')==(B/'MANIFEST.sha256').read_text().strip()
 for n,h in m['files'].items():assert sha(B/n)==h,n
 seal=json.loads((PRED/'STAGE_A_SEAL.json').read_text());assert sha(PRED/'STAGE_A_SEAL.json')==m['stage_a_seal_sha256'];assert sha(PRED/'records.json')==seal['files']['records.json']
 save('INPUT_VERIFICATION.json',dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),stage_b_manifest_sha256=sha(B/'MANIFEST.json'),stage_b_files_verified=len(m['files']),stage_a_seal_sha256=sha(PRED/'STAGE_A_SEAL.json'),records_sha256=sha(PRED/'records.json'),protocol_sha256=sha(OUT/'PROTOCOL.md'),label_reads=0))
