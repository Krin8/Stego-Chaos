from common import *
import subprocess,datetime,shlex
record_command();verify_protocol()
assert sha256(HERE/'RESUME_ADDENDUM.md')==(HERE/'RESUME_ADDENDUM.sha256').read_text().split()[0]
for arm,seed in [('C',0),('A',0),('C',1),('A',1)]:
 d=HERE/f'{arm}{seed}';c=json.loads((d/'complete.json').read_text())
 assert c['batches']==500 and not c['stopped'] and c['labels_opened']==0
 for r in (d/'train.jsonl').read_text().splitlines():
  j=json.loads(r)
  if j['batch']%50==0:assert j['deployed']['healthy']
assert not (HERE/'STAGE_A_SEAL.json').exists() and not (HERE/'scores.json').exists()
# Existing complete readouts and their output hashes are immutable and verified.
names=['frozen','C0_raw','C0_nl_L2','C0_full_L2']
for n in names:
 d=HERE/('predict_'+n);seal=json.loads((d/'seal.json').read_text());assert seal['labels_opened']==0
 for r in seal['rows']:assert sha256(d/'predictions'/f"{r['i']}.npz")==r['sha']
# Preserve interrupted C1_raw and complete its retry in a new namespace.
partial=HERE/'predict_C1_raw';assert not (partial/'seal.json').exists() and len(list((partial/'predictions').glob('*.npz')))==1647
units=[('C1_raw','retry_C1_raw'),('C1_nl_L2','predict_C1_nl_L2'),('C1_full_L2','predict_C1_full_L2'),('A0_nl_L2','predict_A0_nl_L2'),('A1_nl_L2','predict_A1_nl_L2')]
for name,out in units:
 cmd=[sys.executable,str(HERE/'predict_retry.py'),'--readout',name,'--output',out]
 with (HERE/'commands.txt').open('a') as f:f.write(datetime.datetime.now().isoformat()+' '+shlex.join(cmd)+'\n')
 subprocess.run(cmd,check=True,cwd=ROOT)
 d=HERE/out;seal=json.loads((d/'seal.json').read_text());assert seal['labels_opened']==0 and len(seal['rows'])==1869
 for r in seal['rows']:assert sha256(d/'predictions'/f"{r['i']}.npz")==r['sha']
# Rebuild the global seal over five reused and four regenerated units (C1 raw retry; naming labels are canonical).
readouts=['frozen','C0_raw','C0_nl_L2','C0_full_L2','C1_raw','C1_nl_L2','C1_full_L2','A0_nl_L2','A1_nl_L2']
dirs={n:HERE/(('retry_C1_raw' if n=='C1_raw' else 'predict_'+n)) for n in readouts}
files={str(HERE/'PROTOCOL.md'):sha256(HERE/'PROTOCOL.md'),str(HERE/'PROTOCOL.sha256'):sha256(HERE/'PROTOCOL.sha256'),str(HERE/'RESUME_ADDENDUM.md'):sha256(HERE/'RESUME_ADDENDUM.md'),str(HERE/'INPUTS.json'):sha256(HERE/'INPUTS.json'),str(HERE/'CODE_BEFORE_TRAINING.json'):sha256(HERE/'CODE_BEFORE_TRAINING.json')}
for arm in ['C0','A0','C1','A1']:
 for fn in ['final.pt','complete.json','config.json','train.jsonl']:files[str(HERE/arm/fn)]=sha256(HERE/arm/fn)
for n,d in dirs.items():
 seal=json.loads((d/'seal.json').read_text());assert seal['labels_opened']==0 and len(seal['rows'])==1869
 for r in seal['rows']:
  p=d/'predictions'/f"{r['i']}.npz";assert sha256(p)==r['sha'];files[str(p)]=r['sha']
 for fn in ['seal.json','centers.npy','diagnostics.json']:files[str(d/fn)]=sha256(d/fn)
write_json(HERE/'STAGE_A_SEAL.json',dict(timestamp=datetime.datetime.now().isoformat(),readouts=readouts,files=files,labels_opened=0,protocol_sha256=sha256(HERE/'PROTOCOL.md'),addendum_sha256=sha256(HERE/'RESUME_ADDENDUM.md'),partial_c1_raw_preserved=str(partial),partial_c1_raw_excluded=True,retry_directory=str(HERE/'retry_C1_raw')))
(HERE/'STAGE_A_SEAL.sha256').write_text(sha256(HERE/'STAGE_A_SEAL.json')+'\n')
print('ALL_STAGE_A_SEALED',len(readouts),flush=True)
# check labels with filesystem flags only; never open contents here
reg=ROOT/'audit/round12/prototype_rerun/mask_integrity_opens.jsonl';events=[json.loads(x) for x in reg.read_text().splitlines()]
maskpaths=sorted({e['path'] for e in events if e['sequence']=='CT' and e['patient'] not in EXCLUDED})
pending=[x for x in maskpaths if Path(x).stat().st_flags&0x40000000]
write_json(HERE/'MASK_AVAILABILITY_STAT_ONLY.json',dict(mask_count=len(maskpaths),online_only_count=len(pending),online_only_paths=pending,contents_opened=0))
if pending:
 (HERE/'MASKS_PENDING_FINAL.txt').write_text('\n'.join(pending)+'\n')
 print('STOP_BEFORE_SCORING_MASKS_ONLINE',len(pending),flush=True);raise SystemExit(0)
cmd=[sys.executable,str(HERE/'score.py')]
with (HERE/'commands.txt').open('a') as f:f.write(datetime.datetime.now().isoformat()+' '+shlex.join(cmd)+'\n')
subprocess.run(cmd,check=True,cwd=ROOT)
cmd=[sys.executable,str(HERE/'summarize.py')]
with (HERE/'commands.txt').open('a') as f:f.write(datetime.datetime.now().isoformat()+' '+shlex.join(cmd)+'\n')
subprocess.run(cmd,check=True,cwd=ROOT)
if __name__=='__main__':main()
