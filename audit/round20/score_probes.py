from probes import *
def run():
 p=A/'PROBE_MANIFEST.json';assert sha(p)==(A/'PROBE_MANIFEST.sha256').read_text().strip();m=json.loads(p.read_text());selections={}
 for path,h in m['selections'].items():
  assert sha(path)==h;d=json.loads(Path(path).read_text());selections[d['kind'],d['fold'],d['organ']]=d
  for path2,h2 in d['predictions'].items():assert sha(path2)==h2
 dump(A/'PROBE_SEAL_VERIFIED.json',dict(manifest_sha256=sha(p),selections=20,verified_before_scoring=True))
 for c in sorted(DEV):
  gate('score probes '+c);out=A/'probe_counts'/(c+'.json')
  if out.exists():continue
  receipt=json.loads((A/'counts'/(c+'.json')).read_text());gtpath=S/'scoring_targets'/(c+'.npz');assert sha(gtpath)==receipt['sampled_gt_sha256']
  ledger(action='derived_label_open',case=c,path=str(gtpath),slice_rows=meta(c,'base')['z_indices'],purpose='held-out pseudo-label probe scoring only; no fitting or threshold selection',TEST=0,MRI=0)
  with np.load(gtpath) as z:truth=np.unpackbits(z['bits'],axis=-1)[...,:512].astype(bool)
  fold=next(int(f) for f,cs in FOLDS.items() if c in cs);records=[]
  for kind in ['base','roi']:
   mm=meta(c,kind);boxes=mm['boxes'] if kind=='base' else mm['rectangles']
   for oi,org in enumerate(ORGS):
    sel=selections[kind,fold,org];assert c in sel['heldout_cases'] and c not in sel['training_cases'];grids=np.load(S/'probe_predictions'/kind/org/(c+'.npy'))
    pred=np.stack([inv(grid.reshape(28,28),box,kind)>=sel['threshold'] for grid,box in zip(grids,boxes)]);teacher=masks(c)[oi,mm['z_indices']]
    records.append(dict(case=c,fold=fold,kind=kind,organ=org,threshold=sel['threshold'],**stats(pred,truth[oi]),teacher_agreement=met(counts(pred,teacher))))
  dump(out,records);print('PROBE_SCORED',c,flush=True)
 dump(A/'PROBE_SCORE_MANIFEST.json',dict(files={str(p):sha(p) for p in (A/'probe_counts').glob('*.json')}))
if __name__=='__main__':run()
