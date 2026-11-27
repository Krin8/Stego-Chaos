from pathlib import Path
import hashlib,json,datetime,shutil
P=Path('/private/tmp/stego_eicue_ec2_20261107');R=Path(json.loads((P/'DECLARATION.json').read_text())['root']);D=R/'audit/eicue_ec2'
# Update after-hydration stat record and source/timing command ledger.
after=json.loads((P/'resume/availability_after.json').read_text());assert after['missing']==0
report=(P/'REPORT.md').read_text().replace('1,869 fit/heldout train-split images staged in local scratch','1,869 fit/heldout train-split images staged in local scratch; 1,887 required image, feature, naming and backbone paths stat-verified local after hydration')
(P/'REPORT.md').write_text(report)
with (P/'commands.txt').open('a') as f:f.write('Stat-only post-hydration availability check: 1,887 required inputs local; 0 online-only or missing; no label file checked.\n')
include=[]
for rel in ['PROTOCOL.md','PROTOCOL.sha256','DECLARATION.json','REPORT.md','label_use_ledger.json','commands.txt','source_hashes.json','preflight.py','preflight.sha256','preflight.log','init_checks.json','init_checks_partial.json','input_access.json','availability.py','availability.json','availability_after.json','ONLINE_ONLY.txt','manifest.json','manifest.sha256','copy_verification.json','finalize.py','copy_final.py']:
 q=P/rel
 if q.is_file():include.append(q)
for base in ['copied','resume']:
 for q in (P/base).rglob('*'):
  if not q.is_file():continue
  if base=='resume' and ('/images/' in str(q) or '/downloads/' in str(q)):continue
  include.append(q)
# Deterministic manifest excludes itself and copy receipt; those are verified by the receipt.
include=sorted(set(include));filehash={str(q.relative_to(P)):hashlib.sha256(q.read_bytes()).hexdigest() for q in include if q.name not in ['manifest.json','manifest.sha256','copy_verification.json']}
man=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='STOPPED_AT_8_HOUR_TIME_GATE',protocol_sha256=hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),file_count=len(filehash),files=filehash,labels_opened=0,optimizer_steps=0)
(P/'manifest.json').write_text(json.dumps(man,indent=2)+'\n');(P/'manifest.sha256').write_text(hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest()+'  manifest.json\n')
include += [P/'manifest.json',P/'manifest.sha256']
for q in include:
 rel=q.relative_to(P);dst=D/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(q,dst)
 assert hashlib.sha256(q.read_bytes()).digest()==hashlib.sha256(dst.read_bytes()).digest(),str(rel)
receipt=dict(copied_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scratch=str(P),destination=str(D),files_copied=len(include),manifest_sha256=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest(),all_copied_hashes_match=True,staged_dataset_images_excluded=True)
text=json.dumps(receipt,indent=2)+'\n';(P/'copy_verification.json').write_text(text);(D/'copy_verification.json').write_text(text)
assert hashlib.sha256((P/'copy_verification.json').read_bytes()).digest()==hashlib.sha256((D/'copy_verification.json').read_bytes()).digest()
print(json.dumps(receipt))
