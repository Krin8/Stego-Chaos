from common import *
import subprocess,datetime
record_command();verify_protocol();assert (HERE/'INPUTS.json').exists()
# Freeze executable scripts before first optimizer step.
code={str(p):sha256(p) for p in HERE.glob('*.py')}
write_json(HERE/'CODE_BEFORE_TRAINING.json',dict(timestamp=datetime.datetime.now().isoformat(),hashes=code))
def run(script,*args):
 cmd=[sys.executable,str(HERE/script),*args]
 with (HERE/'commands.txt').open('a') as f:f.write(datetime.datetime.now().isoformat()+' '+__import__('shlex').join(cmd)+'\n')
 subprocess.run(cmd,check=True,cwd=ROOT)
for seed in (0,1):
 for arm in ('C','A'):run('train.py','--arm',arm,'--seed',str(seed))
names=['frozen']+[f'C{s}_{mode}' for s in (0,1) for mode in ('raw','nl_L2','full_L2')]+[f'A{s}_nl_L2' for s in (0,1)]
for name in names:run('predict.py','--readout',name)
for p,h in code.items():assert sha256(Path(p))==h
files={str(p):sha256(p) for p in (HERE/'PROTOCOL.md',HERE/'INPUTS.json',HERE/'CODE_BEFORE_TRAINING.json')}
for name in names:
 d=HERE/('predict_'+name);s=json.loads((d/'seal.json').read_text());assert s['labels_opened']==0
 for r in s['rows']:
  p=d/'predictions'/f"{r['i']}.npz";assert sha256(p)==r['sha'];files[str(p)]=r['sha']
 for p in (d/'seal.json',d/'centers.npy',d/'diagnostics.json'):files[str(p)]=sha256(p)
write_json(HERE/'STAGE_A_SEAL.json',dict(timestamp=datetime.datetime.now().isoformat(),readouts=names,files=files,labels_opened=0))
(HERE/'STAGE_A_SEAL.sha256').write_text(sha256(HERE/'STAGE_A_SEAL.json')+'\n');print('ALL_STAGE_A_SEALED',flush=True)
run('score.py')
