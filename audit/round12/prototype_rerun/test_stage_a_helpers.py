"""Synthetic-only checks, no project images or annotations."""
import ast,json,hashlib,datetime
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
import prototype_helpers as ph
import refinement_helpers as rh
D=Path(__file__).resolve().parent;R=D.parents[2]
# Exact function-body identity with inherited sources.
checks={}
for rel,names,module in [('audit/eagle_e1/preflight/panel.py',['patch','medoids','soft'],'prototype_helpers.py'),('audit/eagle_r2b/inherited.py',['inverse','guided','disk','finish'],'refinement_helpers.py')]:
 a=ast.parse((R/rel).read_text());b=ast.parse((D/module).read_text())
 for n in names:
  fa=next(x for x in a.body if isinstance(x,ast.FunctionDef) and x.name==n);fb=next(x for x in b.body if isinstance(x,ast.FunctionDef) and x.name==n)
  assert ast.dump(fa)==ast.dump(fb),n
checks['inherited_function_ast_identity']=True
m=np.zeros((512,512),bool);m[:256,:]=1
p=ph.patch(m,[0,0,512]);assert p.shape==(28,28) and p[:14].all() and not p[14:].any()
checks['patch_vote_geometry']=True
x=np.zeros((784,768),np.float32);x[:,0]=1;c=np.full((28,28),9,np.uint8);c.flat[:4]=8
med,ix=ph.medoids(x,c);assert ix[8]==0 and np.all(ix[:8]==-1);assert np.array_equal(med[8],x[0]);checks['medoid_tie_air_exclusion']=True
ph.temp=.1;cc=np.eye(2,768,dtype=np.float32);prob=ph.soft(cc,cc);assert prob[0,0]>.999 and prob[1,1]>.999 and np.allclose(prob.sum(1),1);checks['prototype_softmax']=True
im=np.zeros((512,512),np.float32);z=np.zeros((28,28),np.float32);assert not rh.finish(rh.guided(im,rh.inverse(z,[0,0,512]))>=.3).any();checks['empty_mask_chain']=True
folds=json.loads((R/'audit/round9/AMENDED_FOLDS.json').read_text())['CT'];test=[]
for f in folds:assert len(f['train'])==16 and len(f['test'])==4 and not set(f['train'])&set(f['test']);test+=f['test']
assert len(set(test))==20;checks['fold_disjoint_cover']=True
with (D/'HELPER_TESTS.json').open('x') as f:json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,labels_opened=0,patient_images_opened=0),f,indent=2)
print(checks)
