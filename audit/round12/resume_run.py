"""Run amended phases in order once the two previously started transfers finish."""
import json, os, subprocess, sys, time
from pathlib import Path
d=Path(__file__).resolve().parent
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
         WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='2',
         OMP_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',MPLCONFIGDIR=str(d/'mpl'))
rec=d/'offline_recovery'
expected=len({str(Path(l.split('\t')[-1]).resolve()) for p in (d/'availability_20261102T184108Z').glob('*.txt') for l in p.read_text().splitlines() if l and not l.startswith('#')})
def count(p):return len(p.read_text().splitlines()) if p.exists() else 0
while count(sorted(rec.glob('20*.jsonl'))[-1])<expected or count(rec/'additional_image_inputs.jsonl')<999:time.sleep(15)
for name in ['verify_recovery','close_history','stage_a_resume','stage_b_resume']:
    with (d/(name+'.log')).open('a') as f:
        subprocess.run([sys.executable,'-u','-B',str(d/(name+'.py'))],env=env,cwd=d.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
