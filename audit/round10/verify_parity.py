from runtime import *
install('parity')
import numpy as np
r9=ROOT/'audit/round9';dest=OUT/'dry_run_001';seal=json.loads((dest/'STAGE_A_SEAL.json').read_text())
for name,h in seal['files'].items():assert sha(dest/name)==h
refseal=json.loads((r9/'STAGE_A_SEAL_AMENDED.json').read_text());verified={}
def check(path):
 h=sha(path);assert h==refseal['files'][str(path.relative_to(r9))],str(path);verified[str(path)]=h
records=json.loads((dest/'records.json').read_text());rows=[]
for i,r in enumerate(records):
 seq=r['sequence'];group=r9/'amended'/f'{seq}_448';rp=group/'records.json';check(rp);rr=json.loads(rp.read_text())
 matches=[j for j,x in enumerate(rr) if x.get('dicom')==r['dicom'] or x['sample_id']==r['sample_id']]
 assert len(matches)==1,(r['sample_id'],matches)
 j=matches[0];h,w=r['geometry']['shape'];size=512 if seq=='CT' else 320
 s=r['setting'];base={'sequence':seq,'sample_id':r['sample_id'],'reference_index':j}
 for arm in ['base','shift']:
  p=group/f'{arm}_s{s["scale_multiplier"]:g}_t{s["threshold"]:g}.npy';check(p)
  ref=np.unpackbits(np.load(p,mmap_mode='r',allow_pickle=False)[j],axis=-1).reshape(2,4,size,size)[:,:,:h,:w]
  pred=np.load(dest/r['outputs'][arm],allow_pickle=False);assert pred.shape==ref.shape
  diff=np.count_nonzero(ref!=pred,axis=(-1,-2));frac=diff/(h*w)
  rows.append(dict(**base,arm=arm,reference=str(p),exact=bool(np.array_equal(ref,pred)),differing_pixels_hard_F1=diff.tolist(),fraction_hard_F1=frac.tolist(),tolerance=.001,passes=bool(np.all(frac<=.001))))
 p=group/'ensemble_probabilities.npy';check(p);ref=np.load(p,mmap_mode='r',allow_pickle=False)[j].astype(np.float32)
 pred=np.load(dest/r['probability_unit']);err=float(np.max(np.abs(ref-pred)))
 rows.append(dict(**base,arm='unit_scale_probability',max_absolute_error=err,tolerance=.005,passes=err<=.005))
result=dict(timestamp=stamp(),label_files_opened=0,external_files_opened=0,stageA_seal_sha256=sha(dest/'STAGE_A_SEAL.json'),checks=rows,all_pass=all(r['passes'] for r in rows),reference_identities=verified)
(OUT/'PARITY.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'all_pass':result['all_pass'],'checks':rows},indent=2))
