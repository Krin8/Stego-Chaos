"""Check the completed control replay against the original run, without labels."""
from common import *

assert read(OUT/'color1/complete.json')['batches']==300
a=[json.loads(s) for s in track('src_eagle/runs/ct_seed0_training/train.jsonl').read_text().splitlines()][:300]
b=[json.loads(s) for s in track(OUT/'color1/train.jsonl').read_text().splitlines()]
assert len(a)==len(b)==300
keys=('loss','correspondence','positive','negative','eigen','object_nce','cluster_probe','mix')
errors={k:max(abs(x[k]-y[k]) for x,y in zip(a,b)) for k in keys}
dump('control_replay_verification.json',dict(producer='check_replay.py',batches=300,labels_used=False,max_absolute_errors=errors,exact=all(v==0 for v in errors.values())))
print(errors,flush=True)
