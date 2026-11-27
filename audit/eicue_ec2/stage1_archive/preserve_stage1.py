from pathlib import Path
import json,hashlib,datetime,shutil
P=Path(__file__).resolve().parent;O=P/'resume'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
root=Path(json.loads((P/'DECLARATION.json').read_text())['root']);stage=O/'stageA';g=stage/'GLOBAL_STAGE_A_SEAL.json';m=json.loads(g.read_text())
assert sha(g)==(stage/'GLOBAL_STAGE_A_SEAL.sha256').read_text().split()[0]
assert m['total_units']==40 and m['label_opens']==0
assert sha(P/'PROTOCOL.md')==m['protocol_sha'];assert sha(P/'DECLARED_ADDENDUM.md')==m['addendum_sha']
for u in m['units']:
 a=O/u['path'];assert sha(a/'seal.json')==u['unit_sha256'];s=json.loads((a/'seal.json').read_text())
 for n,h in s['files'].items():assert sha(a/n)==h,(a,n)
q=root/'audit/improve/scoring_masks_224.npy';st=q.stat();assert st.st_flags&0x40000000
status=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='STAGE_A_COMPLETE_STAGE_B_BLOCKED_ONLINE_ONLY_MASKS',global_stage_a_sha256=sha(g),verified_units=40,protocol_sha256=sha(P/'PROTOCOL.md'),addendum_sha256=sha(P/'DECLARED_ADDENDUM.md'),stage_a_label_opens=0,stage_b_label_opens=0,original_validation_label_opens=0,blocked_path=str(q),stat_flags=hex(st.st_flags),training_seed0_complete=['C0','C1','C2'],training_seed1_started=False)
(O/'STAGE1_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
(O/'STATUS.md').write_text('# EC2 Stage 1 stopped before scoring\n\nSeed 0 C0/C1/C2 each completed 500 batches. All 40 Stage A readouts are sealed and their files reverified. Protocol and addendum hashes unchanged.\n\nStage B is blocked because `'+str(q)+'` has dataless/online-only filesystem flags '+hex(st.st_flags)+'. No mask content was opened or hashed. Make this file available offline through Drive, then resume scoring from the sealed predictions. No prediction regeneration is required.\n\nStage A label opens: 0. Stage B label opens: 0. Original validation label opens: 0. Stage 2 has not started and requires explicit approval. No IoU or advancement result is available yet.\n\nGlobal prediction seal SHA256: '+sha(g)+'\n')
with (O/'commands.txt').open('a') as f:f.write('2026-11-08 continuation: verified all 40 Stage A seals/files and unchanged declarations; stat-only mask availability check found scoring_masks_224.npy dataless; no label access. Ran preserve_stage1.py to archive completed outputs with hash verification.\n')
D=root/'audit/eicue_ec2/stage1_archive';D.mkdir(exist_ok=True)
files=[P/n for n in ['PROTOCOL.md','DECLARED_ADDENDUM.md','DECLARATION.json','init_checks.json','preserve_stage1.py']]
files += [x for x in O.rglob('*') if x.is_file() and not any(n in x.relative_to(O).parts for n in ['images','downloads','torch_cache','__pycache__','cache','mpl'])]
hashes={}
for src in files:
 rel=src.relative_to(P);dst=D/rel;dst.parent.mkdir(parents=True,exist_ok=True);h=sha(src)
 if dst.exists():assert sha(dst)==h,str(dst)
 else:shutil.copyfile(src,dst)
 assert sha(dst)==h;hashes[str(rel)]=h
out=dict(**status,files=hashes,destination=str(D),all_copied_hashes_match=True)
(D/'ARCHIVE_MANIFEST.json').write_text(json.dumps(out,indent=2)+'\n');(D/'ARCHIVE_MANIFEST.sha256').write_text(sha(D/'ARCHIVE_MANIFEST.json')+'  ARCHIVE_MANIFEST.json\n')
(O/'archive_receipt.json').write_text(json.dumps(dict(destination=str(D),file_count=len(hashes),sha256=sha(D/'ARCHIVE_MANIFEST.json')),indent=2)+'\n')
print(json.dumps(status,indent=2));print('ARCHIVED',len(hashes),'files',str(D))
