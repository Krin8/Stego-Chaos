from common import *
import zipfile,gzip,nibabel as nib
RECS={r['case_id']:r for r in json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV}
reuse(R/'audit/round13/geometry.py',['to_canonical'],globals())
ARCH=R/'external_data/amos22/amos22.zip';ACTIVE=None
oldopen=zipfile.ZipFile.open
def zipopen(self,name,mode='r',*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
 if Path(self.filename)==ARCH and member!=ACTIVE:raise PermissionError('unauthorized archive member '+member)
 return oldopen(self,name,mode,*args,**kw)
zipfile.ZipFile.open=zipopen
prior=json.loads((R/'audit/round19/ALL_SLICE_RESULTS.json').read_text());worst=sorted([x for x in prior if x['organ']=='spleen'],key=lambda x:(x['iou'],x['case']))
failure={('spleen',x['case']) for x in worst if x['iou']<.4}|{('liver',x['case']) for x in sorted([x for x in prior if x['organ']=='liver'],key=lambda x:(x['iou'],x['case']))[:5]}
figcases={x['case'] for x in worst[:8]}
def load(z,c,label=True):
 global ACTIVE
 assert c in DEV and c not in TEST;rec=RECS[c];member=rec['source_zip_member']
 if label:member=member.replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/')
 ACTIVE=member
 if label:ledger(action='label_member_open',case=c,member=member,purpose='all-slice cleanup/oracle/failure scoring; sampled probe scoring cache',scope='all native slices',TEST=0,MRI=0)
 blob=z.read(member);ACTIVE=None;h=hashlib.sha256(blob).hexdigest();nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob));assert np.allclose(nii.affine,rec['rule']['affine_ras'],rtol=0,atol=1e-4)
 if label:ledger(action='label_decoded',case=c,member=member,sha256=h,purpose='DEV only scoring',TEST=0,MRI=0)
 return to_canonical(np.asarray(nii.dataobj),rec['rule']),h
def figure(c,image,gt,pred):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 zs=np.flatnonzero(gt.reshape(len(gt),-1).any(1));lo,hi=(zs[0],zs[-1]) if len(zs) else (0,len(gt)-1);ss=[int(np.rint(lo+f*(hi-lo))) for f in [.25,.5,.75]]
 fig,axs=plt.subplots(1,3,figsize=(12,4))
 for ax,zi in zip(axs,ss):
  ax.imshow(image[zi],cmap='gray',vmin=-150,vmax=250)
  if gt[zi].any():ax.contour(gt[zi],levels=[.5],colors=['lime'],linewidths=.7)
  if pred[zi].any():ax.contour(pred[zi],levels=[.5],colors=['red'],linewidths=.7)
  ax.set_title(f'{c} z={zi}');ax.axis('off')
 fig.suptitle('Spleen: green ground truth; red Round 19 teacher (diagnostic)');fig.tight_layout();p=A/'figures'/(c+'.png');p.parent.mkdir(exist_ok=True);fig.savefig(p,dpi=140);plt.close(fig);return dict(path=str(p),slices=ss,sha256=sha(p))
def run():
 v=json.loads((A/'CLEANUP_VERIFIED.json').read_text());assert sha(A/'CLEANUP_MANIFEST.json')==v['manifest_sha256'];start=time.monotonic()
 with zipfile.ZipFile(ARCH) as z:
  for idx,c in enumerate(sorted(DEV)):
   gate('score cleanup '+c);out=A/'counts'/(c+'.json')
   if out.exists():continue
   t=time.monotonic();lab,lh=load(z,c);pred=masks(c);data=dict(case=c,fold=next(int(f) for f,cs in FOLDS.items() if c in cs),label_sha256=lh,organs={},inputs={})
   # Cache only sampled DEV ground truth; every subsequent access is logged.
   zs=json.loads((V/'features_third'/(c+'.json')).read_text())['z_indices'];p=S/'scoring_targets'/(c+'.npz');p.parent.mkdir(exist_ok=True)
   with p.open('wb') as f:np.savez_compressed(f,bits=np.packbits(np.stack([lab[zs]==oid for oid in IDS]),axis=-1),z_indices=zs)
   data['sampled_gt_sha256']=sha(p)
   rp=Path.home()/'stego_scratch/round16/stageB_v2/all_slices'/c;ru=json.loads((rp/'UNIT_SEAL.json').read_text());rh=sha(rp/'teacher_masks.npz');assert rh==ru['output_sha256']['teacher_masks.npz'];data['inputs'][str(rp/'teacher_masks.npz')]=rh
   with np.load(rp/'teacher_masks.npz') as ar:r16=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool);rorg=list(ar['organs'])
   for oi,org in enumerate(ORGS):
    gt=lab==IDS[oi];p19=pred[oi];d={'reference':stats(p19,gt),'sampled_reference':stats(p19[zs],gt[zs]),'oracle':{},'candidates':{}}
    old=next(x for x in prior if x['case']==c and x['organ']==org);assert abs(d['reference']['iou']-old['iou'])<1e-12
    if org=='liver':d['round16']=stats(r16[rorg.index(org)],gt)
    present=np.flatnonzero(gt.reshape(len(gt),-1).any(1))
    for margin in [0,2]:
     q=p19.copy();keep=np.zeros(len(gt),bool)
     if len(present):keep[max(0,present[0]-margin):min(len(gt),present[-1]+margin+1)]=True
     q[~keep]=False;d['oracle'][str(margin)]=stats(q,gt)
    unit=S/'cleanup'/c;u=json.loads((unit/'UNIT_SEAL.json').read_text())
    for name,h in u['files'].items():
     if not name.startswith(org+'_'):continue
     with np.load(unit/name) as ar:q=np.unpackbits(ar['bits'],axis=-1)[...,:512].astype(bool)
     d['candidates'][name[len(org)+1:-4]]=stats(q,gt)
    if (org,c) in failure:
     fp=p19&~gt;fn=~p19&gt;fpc=int(fp.sum());fnc=int(fn.sum());dist={name:int(np.count_nonzero(fp&(lab==oid))) for name,oid in [('stomach',7),('left_kidney',3),('pancreas',10)]};dist['other']=fpc-sum(dist.values());dist['colon']='UNVERIFIED: AMOS dictionary has no colon class'
     d['failure']=dict(FP=fpc,FN=fnc,FP_share=fpc/(fpc+fnc) if fpc+fnc else 0,FN_share=fnc/(fpc+fnc) if fpc+fnc else 0,dominance='FP' if fpc>fnc else 'FN',FP_overlap=dist,FP_outside_z=d['reference']['outside_range_fp'],FP_in_range=fpc-d['reference']['outside_range_fp'],FN_in_range=fnc,GT_voxels=int(gt.sum()),GT_mm3=float(gt.sum()*abs(np.linalg.det(np.asarray(RECS[c]['rule']['affine_ras'])[:3,:3]))),absent=not bool(gt.any()))
    data['organs'][org]=d
   if c in figcases:
    image,ih=load(z,c,False);data['figure']=figure(c,image,lab==1,pred[1]);data['image_sha256']=ih
   data['seconds']=time.monotonic()-t;dump(out,data);print('SCORED',idx+1,c,round(data['seconds'],2),flush=True)
   if idx==0:
    projected=data['seconds']*128;dump(A/'SCORING_TIMING.json',dict(first_case=c,seconds=data['seconds'],projected_hours=projected/3600))
    if projected>21600:raise RuntimeError('STOP scoring projection exceeds6h')
   if time.monotonic()-start>21600:raise RuntimeError('STOP scoring elapsed exceeds6h')
 dump(A/'SCORING_MANIFEST.json',dict(counts={p.name:sha(p) for p in sorted((A/'counts').glob('*.json'))},TEST=0,MRI=0))
if __name__=='__main__':run()
