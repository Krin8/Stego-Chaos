from common import *
import shutil
D=OUT/'control';D.mkdir();(D/'source').mkdir()
files=['audit/colocated/verify2/run_untrained.py','experiments/stego_colocated/runtime.py','experiments/stego_colocated/model.py','experiments/stego_colocated/reference_loss.py','audit/final_pipeline/segment_ct.py']
for f in files:shutil.copyfile(ROOT/f,D/'source'/Path(f).name)
dump(D/'authorization.json',dict(timestamp=now(),authorization='User: Run current-source replays',historical_source_identity='UNVERIFIED: no historical source manifest recovered',sources={f:sha(ROOT/f) for f in files},changes='Only seed0; runtime I/O confined to round5; scoring removed from prediction stage; masks saved/sealed then scored separately. AST-reused original functions and unchanged seed0 fitting/naming/head code. No choice or hyperparameter changes.'))
source=(D/'source/run_untrained.py').read_text()
start=source.index('    seed_all(seed)');end=source.index('    print("  Predicting & Scoring...')
body=source[start:end]
# Strip one outer loop indentation; numerical/fitting/naming statements remain identical.
body='\n'.join(line[4:] if line.startswith('    ') else line for line in body.splitlines())
header='''from common import *
from pathlib import Path
import sys,time,ast
from types import SimpleNamespace
from sklearn.cluster import KMeans
run=sys.argv[1];D=OUT/'control'/run;D.mkdir()
R=guard(labels=False);started=now()
# Import the real installed dependency while tempdir is under round5.
import wandb
sys.path.insert(0,str(OUT/'control/source'))
from model import StegoHead
rt=SimpleNamespace(BASE=ROOT/'audit/naming',OLD=ROOT/'audit/improve')
# Reuse pure source functions, without its original directory-bound audit hooks.
reuse(OUT/'control/source/runtime.py',['records','load_image','seed_all','frozen_backbone'])
# Functions execute in common's namespace, as does its AST reuse helper.
import common
common.BASE=rt.BASE
# The saved runtime generalized the unchanged distance expression to head dimension70.
node=next(n for n in ast.parse((OUT/'control/source/segment_ct.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='distances')
expr=ast.unparse(node);assert expr.count('reshape(-1, 768)')==1
exec(compile(expr.replace('reshape(-1, 768)','reshape(-1, centers.shape[1])'),str(OUT/'control/source/segment_ct.py'),'exec'),common.__dict__)
reuse(OUT/'control/source/run_untrained.py',['largest','guided','score_fields_local'])
records=common.records;load_image=common.load_image;seed_all=common.seed_all;frozen_backbone=common.frozen_backbone;distances=common.distances;score_fields_local=common.score_fields_local
common.SimpleNamespace=SimpleNamespace
rr=records();train_ids=[i for i,r in enumerate(rr) if r['split']=='train'];val_ids=[i for i,r in enumerate(rr) if r['split']=='val']
features=np.load(rt.OLD/'B2_448_features.npy',mmap_mode='r');texts=np.load(rt.BASE/'text_embeddings.npy')
net=frozen_backbone();full=net.full_model;seed=0
'''
footer='''
print('SAVING PREDICTIONS',selected,flush=True)
np.save(D/'centers.npy',centers)
packed=np.lib.format.open_memmap(D/'predictions_packed.npy',mode='w+',dtype=np.uint8,shape=(len(val_ids),3,2,32768))
for j,i in enumerate(val_ids):
 z=embedding(i);im=load_image(rr[i]);assignment,native_pred,res_masks=score_fields_local(z,im,rr[i],centers,selected,temp)
 for ri,rule in enumerate(['N1','N2','N3']):
  for ki in range(2):packed[j,ri,ki]=np.packbits(res_masks[rule][ki].ravel())
packed.flush();del packed
dump(D/'fit.json',dict(seed=seed,selected=selected,temperature=temp,stats=stats,indices=val_ids,patients=[str(rr[i]['patient']) for i in val_ids],fallback_count=fallback_count))
dump(D/'stageA_ledger.json',R)
dump(D/'stageA_manifest.json',dict(started=started,sealed=now(),labels_read=False,source_identity='current-source replay; historical identity UNVERIFIED',source_sha256=sha(OUT/'control/source/run_untrained.py'),wrapper_sha256=sha(__file__),outputs={n:sha(D/n) for n in ['centers.npy','predictions_packed.npy','fit.json','stageA_ledger.json']},declaration_sha256=sha(OUT/'DECLARED.md')))
print('SEALED',run,sha(D/'stageA_manifest.json'),flush=True)
'''
with (OUT/'control_replay_stage_a.py').open('x') as f:f.write(header+body+'\n'+footer)
print('Prepared',D)
