from pathlib import Path
import json,csv,hashlib,shutil
import numpy as np
out=Path(__file__).resolve().parent
r24=out.parent/'round24';r27=out.parent/'round27_uss/amendment1';home=Path.home()/'stego_scratch';s=home/'round27'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def verify(p,h):assert sha(p)==h,str(p)
def verified(p):verify(p,Path(str(p)+'.sha256').read_text().split()[0]);return read(p)
def gate():assert shutil.disk_usage(home/'round28').free>=15*2**30
def save(p,obj):(out/p).write_text(json.dumps(obj,indent=2)+'\n')
def table(name,rs):
 with (out/name).open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
gate();verify(out/'DECLARED.md',(out/'DECLARED.sha256').read_text().split()[0])
A=verified(r24/'stagea_rerun_v3/STAGEA_V3_SEAL.json');B=verified(r24/'stageb_v3/HELDOUT_GLOBAL_SEAL.json')
verify(r27/'MANIFEST.json',(r27/'MANIFEST.sha256').read_text().split()[0]);index=read(r27/'MANIFEST.json')['files']
for n in ['PER_CASE_ALL.csv','HELDOUT_RECEIPTS.json']:verify(r27/n,index[n])
base={}
with (r27/'PER_CASE_ALL.csv').open() as fp:
 for r in csv.DictReader(fp):
  if (r['feature'],r['K'],r['rule'],r['scope'])==('P1','32','M-A','training'):base[r['case'],r['render']]=r
sizes={};inventory=[];timings=[];allrows=[];maps={};receipts=read(r27/'HELDOUT_RECEIPTS.json')
for c,h in B['cases'].items():
 p=r24/'stageb_v3/all_slice_cases'/(c+'.json');verify(p,h);v=read(p);sizes[c]=v['slices']
 for x in v['outputs']:
  if x['batch']==0 and x['arm']=='W':inventory.append((v['fold'],c,x['K']))
assert len(set(inventory))==384
for f in range(5):
 gate()
 p=r24/'stagea_rerun_v3/candidate_cluster_maps'/f'fold_{f}_W_cluster_map_index.json'
 ix=read(p); assert ix['case_count']==128
 for r in ix['maps']:
  if r['batch']==0:
   arr=np.load(r['map_path'],mmap_mode='r');assert len(arr)==(sizes[r['case']]+2)//3
 rec=read(s/'P1'/f'fold{f}'/'receipt.json');timings.append(rec['seconds']);assert rec['updates']==500
 assert [p.name for p in (s/'P1'/f'fold{f}').glob('*.pt')]==['final.pt']
 for u in ['U1','U2']:
  mats={}
  for c in sizes:
   p=s/'confusion'/f'fold{f}'/(c+'.npz');rc=p.with_suffix('.json')
   if c in rec['heldout_cases']:verify(rc,receipts[str(rc)])
   verify(p,read(rc)['sha'])
   with np.load(p) as z:
    raw=z['P1_32_'+u];mats[c]=np.stack([raw.sum(1)-raw[:,6]-raw[:,1],raw[:,6],raw[:,1]],1)
  def score(h,m,j):
   tp=h[:,m==j,j].sum(1);den=h[:,:,j].sum(1)+h[:,m==j,:].sum((1,2))-tp
   return np.divide(tp,den,out=np.ones_like(tp,dtype=float),where=den>0)
  h=np.stack([mats[c] for c in rec['train_cases']]);m=np.zeros(33,int);best=0.
  while True:
   win=None
   for k in np.where(m[:-1]==0)[0]:
    for j in (1,2):
     trial=m.copy();trial[k]=j
     val=(score(h,trial,1).mean()+score(h,trial,2).mean())/2
     if val>best:best=val;win=trial
   if win is None:break
   m=win
  maps[f'{f}_{u}']=m.tolist()
  for c in rec['heldout_cases']:
   h=mats[c][None];r=dict(case=c,fold=f,render=u)
   for j,name in [(1,'liver'),(2,'spleen')]:
    iou=score(h,m,j)[0];r[name+'_MD']=iou;r[name+'_dice']=2*iou/(1+iou);r[name+'_MA']=float(base[c,u][name+'_iou'])
   allrows.append(r)
save('MD_TRAIN_MAPS.json',maps);table('P1_CASES.csv',allrows)
save('INVENTORY.json',dict(native_slices=sum(sizes.values()),sampled_slices=sum((n+2)//3 for n in sizes.values()),all_slice_fold_case_K=len(inventory),required=5*128*3,sampled_fold_case_K=5*128*3,p1_fold_seconds=timings,stageA=sha(r24/'stagea_rerun_v3/STAGEA_V3_SEAL.json'),stageB=sha(r24/'stageb_v3/HELDOUT_GLOBAL_SEAL.json')))
for u in ['U1','U2']:
 rr=[r for r in allrows if r['render']==u];print(u,{k:round(100*np.mean([r[k] for r in rr]),4) for k in rr[0] if k.startswith(('liver','spleen'))})
print(sum(timings)/3600)
