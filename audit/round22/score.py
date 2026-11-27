"""Score sealed candidates, then outer-training-only calibration."""
import argparse
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('part',choices=['B','C']);args=parser.parse_args();part=args.part
prefix=Path(__file__).with_name('part_a.py').read_text().split('allowed={')[0]
exec(compile(prefix,str(Path(__file__).with_name('part_a.py')),'exec'))
mp=A/(part+'_MANIFEST.json');assert sha(mp)==mp.with_suffix('.sha256').read_text().strip();manifest=json.loads(mp.read_text())
source=S/('b_candidates' if part=='B' else 'c_candidates');out=A/(part+'_case_metrics');out.mkdir(exist_ok=True)
allowed={recs[c]['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/') for c in dev};orig=zipfile.ZipFile.open
def zopen(self,name,*aa,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else name
 if str(self.filename).endswith('amos22.zip'):assert member in allowed
 return orig(self,name,*aa,**kw)
zipfile.ZipFile.open=zopen
with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as zf:
 for c in sorted(dev):
  gate('score '+part+' '+c);rp=source/c/'UNIT_SEAL.json';assert sha(rp)==manifest['units'][c];receipt=json.loads(rp.read_text());dest=out/(c+'.json')
  if dest.exists():continue
  for name,h in receipt['files'].items():assert sha(rp.parent/name)==h
  member=recs[c]['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/')
  with (A/'LABEL_ACCESS.jsonl').open('a') as f:f.write(json.dumps(dict(case=c,member=member,purpose=part+' sealed-candidate scoring; outer-training calibration, heldout OOF reporting',scope='all slices' if part=='B' else 'every third slice',TEST=0,MRI=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
  blob=zf.read(member);gt=to_canonical(np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(blob)).dataobj),recs[c]['rule']);result={}
  if part=='C':gt=gt[::3]
  for org,oid in [('liver',6),('spleen',1)]:
   g=gt==oid;area=g.sum((1,2));empty=area==0;bearing=np.flatnonzero(area);outside=np.ones(len(g),bool)
   if len(bearing):outside[bearing[0]:bearing[-1]+1]=False
   for name in receipt['files']:
    if not name.endswith('_'+org+'.npz'):continue
    with np.load(rp.parent/name) as ar:p=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
    assert p.shape==g.shape,(name,p.shape,g.shape)
    tp=int(np.count_nonzero(p&g));fp=int(np.count_nonzero(p&~g));fn=int(g.sum())-tp;emptyfp=int(p[empty].sum());outsidefp=int(p[outside].sum())
    result[name[:-4]]=dict(iou=tp/(tp+fp+fn) if tp+fp+fn else 0.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,tp=tp,fp=fp,fn=fn,empty_GT_slices=int(empty.sum()),empty_FP_pixels=emptyfp,empty_slices_with_FP=int(np.count_nonzero(p[empty].sum((1,2)))),outside_z_FP=outsidefp)
  dest.write_text(json.dumps(dict(case=c,scope='all native slices' if part=='B' else 'every third native slice',label_member_sha256=hashlib.sha256(blob).hexdigest(),metrics=result),indent=2)+'\n');print('SCORED',part,c,flush=True)
foldpath=Path.home()/'stego_scratch/round16_v2/fold_membership.json';folds=json.loads(foldpath.read_text())['folds'];cache={c:json.loads((out/(c+'.json')).read_text())['metrics'] for c in sorted(dev)}
TH=[.5,.4,.3,.25,.2,.15,.1];sels=[];oof=[]
def key(arm,t,org):return f'{arm}_{t:.2f}_{org}'
for fid,held in folds.items():
 train=sorted(dev-set(held))
 if part=='B':
  for arm in ['S0','S1','S1_1','S1_2','S2','S3']:
   for org in ['liver','spleen']:
    if arm=='S0':chosen='S0_'+org;setting={}
    else:
     candidates=[(v,t) for v in (['S1_1','S1_2'] if arm=='S1' else [arm]) for t in TH]
     val={(v,t):float(np.mean([cache[c][key(v,t,org)]['iou'] for c in train])) for v,t in candidates}
     v,t=max(candidates,key=lambda p:(val[p],-abs(p[1]-.3),p[1],-int(p[0][-1]) if p[0].startswith('S1_') else 0));chosen=key(v,t,org);setting=dict(variant=v,threshold=t,threshold_edge=t in [min(TH),max(TH)],training_mean=val[v,t],all_training_objectives={key(v0,t0,org):m for (v0,t0),m in val.items()})
    sels.append(dict(fold=fid,arm=arm,organ=org,training_cases=train,heldout_cases=held,**setting))
    for c in held:oof.append(dict(case=c,fold=fid,arm=arm,organ=org,chosen=chosen,**cache[c][chosen]))
 else:
  options={}
  for scale in [.25,.35,.5]:
   chosen={};score=[]
   for org in ['liver','spleen']:
    vals={t:float(np.mean([cache[c][key(f'C_{scale:.2f}',t,org)]['iou'] for c in train])) for t in TH};t=max(TH,key=lambda t:(vals[t],-abs(t-.3),t));chosen[org]=t;score.append(vals[t])
   options[scale]=dict(thresholds=chosen,objective=float(np.mean(score)))
  sc=max(options,key=lambda s:(options[s]['objective'],-abs(s-1),s));sel=options[sc];sels.append(dict(fold=fid,arm='C',scale=sc,scale_edge=sc in [.25,.5],threshold_edges={o:t in [.1,.5] for o,t in sel['thresholds'].items()},training_cases=train,heldout_cases=held,options=options,**sel))
  for org in ['liver','spleen']:
   for c in held:
    for arm,chosen in [('S0','S0_'+org),('C',key(f'C_{sc:.2f}',sel['thresholds'][org],org))]:oof.append(dict(case=c,fold=fid,arm=arm,organ=org,chosen=chosen,**cache[c][chosen]))
(A/(part+'_SELECTIONS.json')).write_text(json.dumps(sels,indent=2)+'\n');(A/(part+'_PER_CASE.json')).write_text(json.dumps(oof,indent=2)+'\n');print('SELECTION_COMPLETE',part,flush=True)
