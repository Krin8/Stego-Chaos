"""Seal all Round8 prediction artifacts before scoring; no label inputs."""
from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def read(f):return json.loads(Path(f).read_text())
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as s:
  for b in iter(lambda:s.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
m=read(P/'MANIFEST.json')
assert sha(P/'DECLARED.md')==m['declaration_sha256'];assert sha(P/'FROZEN_V3.md')==m['frozen_v3_sha256'];assert sha(P/'PARAMETERS.json')==m['parameters_sha256']
reused={};ledgers={}
for rel,expected in [('audit/round5/round5_manifest.json','db42ffb2c59d4a9b12d38e99be8cfacdb8971b13561394252b6364d940cdee3d'),('audit/round6_mri/FINAL_MANIFEST.json','be5f106ceb285d48cec06f7596fd1a2c734c4fe7037923e9edf4f87fa37b6753'),('audit/round7/FINAL_MANIFEST.json','8802a8e14933994c33cc1dfbb1e1ae1cc1b7a510167223d50ba614e3e5f9fa15')]:
 assert sha(ROOT/rel)==expected,rel;reused[str(ROOT/rel)]=expected
for name in ['T1DUAL','T2SPIR','CT','numerics']:
 d=read(P/name/'ledger.json');assert d['labels_read'] is False;assert not any(r['label'] for r in d['reads']);ledgers[name]=dict(started=d['started'],finished=d['finished'],tracked_reads=len(d['reads']))
for file in [P/'T1DUAL/checks.json',P/'T2SPIR/checks.json',P/'CT/224/checks.json',P/'CT/448/checks.json',P/'numerics/comparison.json']:
 d=read(file);reused.update(d['verified'])
 for n,h in d['verified'].items():assert sha(n)==h,n
 if 'logit_scale' in d:assert d['logit_scale']==85.2322769165039
rec=read(P/'ct224_recovery_ledger.json');assert not any(r['label'] for r in rec['reads']);ledgers['ct224_recovery']=dict(started=rec['started'],finished=rec['finished'],tracked_reads=len(rec['reads']),prior_process_ledger_unavailable=True)
d=read(P/'organ3_ledger.json');assert not any(r['label'] for r in d['reads']);ledgers['organ3']=dict(started=d['started'],finished=d['finished'],tracked_reads=len(d['reads']))
am=read(P/'AMENDMENT_MANIFEST.json');assert sha(P/'AMENDMENT_ORGAN_ONLY.md')==am['amendment_sha256'];assert sha(P/'ACTIVE_PARAMETERS.json')==am['active_parameters_sha256']
weights=ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin';h=sha(weights);assert h=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be';reused[str(weights)]=h
# Reused pure-function/source definitions and full backbone module are pinned too.
for n in ['src/modules.py','src/chaos_preprocessing.py','audit/final_pipeline_n3/segment_ct.py','audit/mri/common.py','audit/mri/round3/mask_rule.py']:reused[str(ROOT/n)]=sha(ROOT/n)
files={}
for p in P.rglob('*'):
 if not p.is_file() or any(s in ['mpl','.cache','__pycache__'] or s.startswith('torchinductor') or s.startswith('tmp') for s in p.relative_to(P).parts):continue
 if p.name=='STAGE_A_SEAL.json':continue
 files[str(p.relative_to(P))]=sha(p)
seal=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),declaration_sha256=m['declaration_sha256'],frozen_v3_sha256=m['frozen_v3_sha256'],prediction_processes_read_labels=False,global_preseal_label_blind=False,deviation='ORCHESTRATOR_LABEL_ACCESS.json:label-derivedmetadataread;no rawmasks orparameterchanges',ledgers=ledgers,files=files,reused=reused)
with (P/'STAGE_A_SEAL.json').open('x') as f:json.dump(seal,f,indent=2)
print('SEALED',sha(P/'STAGE_A_SEAL.json'))
