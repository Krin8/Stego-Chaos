from common import *
import numpy as np,torch,zipfile,csv,contextlib
from scipy.optimize import linear_sum_assignment
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
from score_heldout import sel,heldout_label
from infer_heldout import checked,base
from audit.round19 import rendering
torch.set_num_threads(1)
G=np.arange(784,dtype=np.float32).reshape(28,28)
def detailed_counts(case,f,train,ar,pool):
 folder=scratch/'confusion'/f'fold{f}';folder.mkdir(parents=True,exist_ok=True);dst=folder/(case+'.npz');rec=folder/(case+'.json')
 if rec.exists():check(dst,read(rec)['sha']);return
 gate('mapping inputs '+case)
 geo=checked(sel.AUD/'stageb_v3/all_slice_cases'/f'{case}.json');boxes=geo['boxes']['W']
 blob=ar.read(sel.IMAGE_MEMBER[case]);assert hashlib.sha256(blob).hexdigest()==geo['image_sha256']
 vol=base.to_canonical(sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob)).get_fdata(dtype=np.float32),sel.HEADER[case]['rule'])
 win=np.rint(np.clip((vol+150)/400,0,1)*65535).astype(np.uint16);del vol,blob
 if train:
  sel.HELDOUT_SEAL=None;lab,_=sel.read_training_label(ar,case,f)
 else:
  sel.HELDOUT_SEAL=sha(out/f'selection_{f}.json');lab=heldout_label(ar,case,f)
 assert lab.min()>=0 and lab.max()<16
 with np.load(scratch/'ids'/(case+'.npz')) as z:grids={(v,k):z[f'{f}_{v}_{k}'] for v in features for k in ks}
 dic={};keys=[(v,k,u) for v,k in grids for u in ('U1','U2')]
 hist={t:np.zeros((t[1]+1,16),np.int64) for t in keys}
 predcount={t:np.zeros((len(win),t[1]+1),np.int32) for t in keys};truth=np.zeros((len(win),16),np.int32)
 for i,(w,bb,g) in enumerate(zip(win,boxes,lab,strict=True)):
  im=w.astype(np.float32)/65535;geom={'box':bb,'shape':[512,512]}
  foot=rendering.inverse_grid(G,geom,mode='nearest',outside=784).astype(np.int32)
  gt=g.astype(np.int32);h=np.bincount((foot*16+gt).ravel(),minlength=785*16).reshape(785,16)
  truth[i]=h.sum(axis=0)
  mi=ndi.uniform_filter(im,size=17,mode='reflect')
  denom=ndi.uniform_filter(im*im,size=17,mode='reflect')-mi*mi+.01
  for (v,k),arr in grids.items():
   ids=arr[i]
   hc=np.zeros((k+1,16),np.int64);np.add.at(hc,ids.ravel(),h[:784]);hc[-1]=h[-1]
   hist[v,k,'U1']+=hc;predcount[v,k,'U1'][i]=hc.sum(axis=1)
   def channel(j):
    x=rendering.inverse_grid((ids==j).astype(np.float32),geom,mode='bilinear',outside=0)
    mp=ndi.uniform_filter(x,size=17,mode='reflect')
    cov=ndi.uniform_filter(im*x,size=17,mode='reflect')-mi*mp
    a=cov/denom;b=mp-a*mi
    y=np.clip(ndi.uniform_filter(a,size=17,mode='reflect')*im+ndi.uniform_filter(b,size=17,mode='reflect'),0,1)
    if i==0 and j==ids[0,0]:assert np.array_equal(y,rendering.guided(im,x))
    return j,y
   top=np.zeros(im.shape,np.float32);arg=np.zeros(im.shape,np.uint8)
   for j,y in pool.map(channel,sorted(np.unique(ids).tolist())):
    take=y>top;np.copyto(top,y,where=take);arg[take]=j
   arg[foot==784]=k
   hc=np.bincount((arg.astype(np.int32)*16+gt).ravel(),minlength=(k+1)*16).reshape(k+1,16)
   hist[v,k,'U2']+=hc;predcount[v,k,'U2'][i]=hc.sum(axis=1)
 for (v,k,u),hc in hist.items():
  key=f'{v}_{k}_{u}';assert np.array_equal(hc.sum(axis=0),truth.sum(axis=0))
  dic[key]=hc;dic[key+'_n']=predcount[v,k,u]
 np.savez_compressed(dst,truth=truth,**dic)
 save(rec,dict(case=case,fold=f,phase='mapping' if train else 'scoring',sha=sha(dst),slices=len(win)))
def small(h,rule):
 if rule!='M-B':return h
 return np.stack([h.sum(axis=1)-h[:,6]-h[:,1],h[:,6],h[:,1]],axis=1)
def mapping(h,rule):
 x=small(h,rule);m=np.full(len(x),-1,int);m[-1]=0
 if rule=='M-C':m[:-1]=x[:-1].argmax(axis=1)
 else:
  r,c=linear_sum_assignment(x[:-1],maximize=True);m[r]=c
 return m
def metrics(h,m,rule):
 x=small(h,rule);n=x.shape[1];gt=x.sum(axis=0);tp=np.array([x[m==i,i].sum() for i in range(n)])
 pred=np.array([x[m==i].sum() for i in range(n)]);den=pred+gt-tp
 iou=np.divide(tp,den,out=np.full(n,np.nan),where=den>0);dice=np.divide(2*tp,pred+gt,out=np.full(n,np.nan),where=pred+gt>0)
 return iou,dice
def fit_maps(f,subset):
 train=set(subset);answers={};scores={}
 for v in features:
  for k in ks:
   for u in ('U1','U2'):
    key=f'{v}_{k}_{u}';hs={}
    for c in sorted(train):
     with np.load(scratch/'confusion'/f'fold{f}'/(c+'.npz')) as z:hs[c]=z[key]
    h=sum(hs.values())
    for rule in ('M-A','M-B','M-C'):
     m=mapping(h,rule);answers[key+'_'+rule]=m.tolist()
     if u=='U1' and rule=='M-A':
      scores[f'{v}_{k}']=float(np.mean([np.mean(np.nan_to_num(metrics(hc,m,rule)[0][[6,1]],nan=1.)) for hc in hs.values()]))
 winner=min(scores,key=lambda a:(-scores[a],int(a.split('_')[1]),('B12','V12','B11','P1').index(a.split('_')[0])))
 return dict(fold=f,cases=sorted(train),mappings=answers,objective=scores,choice=winner)
def collect():
 validated()
 sel.OUT=out;sel.gate=gate;ss=read(out/'ALL_IDS_SEAL.json');assert set(ss)==set(cases)
 for c,h in ss.items():
  path=scratch/'ids'/(c+'.json');check(path,h);check(path.with_suffix('.npz'),read(path)['sha'])
 with zipfile.ZipFile(sel.ARCH) as ar,ThreadPoolExecutor(max_workers=read(out/'CPU_WORKERS.json')['workers']) as pool:
  for f in range(5):
   tr=sorted(set(cases)-set(folds[str(f)]));te=sorted(folds[str(f)])
   for c in tr:detailed_counts(c,f,True,ar,pool)
   selection=out/f'selection_{f}.json'
   if not selection.exists():
    save(selection,fit_maps(f,tr));selection.with_suffix('.sha256').write_text(sha(selection))
   check(selection,selection.with_suffix('.sha256').read_text())
   for c in te:detailed_counts(c,f,False,ar,pool)
   save(out/f'transductive_{f}.json',fit_maps(f,te))
if __name__=='__main__':collect()
