"""Hash only Round11 files; no dataset/external/label reads. Run last."""
from pathlib import Path
import hashlib,json,datetime,sys
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
excludes={'FINAL_MANIFEST.json','FINAL_MANIFEST.sha256'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
for p in root.glob('*_access.json'):
 d=json.loads(p.read_text());assert d['label_files_opened']==0 and d['external_image_files_opened']==0 and d['network_connections']==0 and not d['blocked_reads'],p
for name in excludes:
 if (root/name).exists():raise FileExistsError('Do not overwrite existing final seal: '+name)
(root/'seal_access.json').write_text(json.dumps(dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),label_files_opened=0,external_image_files_opened=0,network_connections=0,blocked_reads=[],scope='Only audit/round11 files hashed; no dataset reads'),indent=2)+'\n')
files={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and str(p.relative_to(root)) not in excludes}
manifest=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,excluded_self_reference=sorted(excludes),label_files_opened=0,external_data_accessed=False)
(root/'FINAL_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
h=sha(root/'FINAL_MANIFEST.json');(root/'FINAL_MANIFEST.sha256').write_text(h+'  FINAL_MANIFEST.json\n')
for rel,digest in files.items():assert sha(root/rel)==digest,rel
assert sha(root/'FINAL_MANIFEST.json')==h
print('Verified',len(files),'file hashes. Manifest SHA256:',h)
