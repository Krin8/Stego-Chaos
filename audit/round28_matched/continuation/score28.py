from maps28 import *
from score_heldout import heldout_label
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from audit.round19 import rendering
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(1)
ks=(16,32,48);features=('B12',);G=np.arange(784,dtype=np.float32).reshape(28,28)
def detailed_counts(case,f,train,ar,pool):
 folder=scratch/'confusion'/f'fold{f}';folder.mkdir(parents=True,exist_ok=True);dst=folder/(case+'.npz');rec=folder/(case+'.json')
 if rec.exists():check(dst,read(rec)['sha']);return
 gate('mapping inputs '+case)
 geo=checked(sel.AUD/'stageb_v3/all_slice_cases'/f'{case}.json');boxes=geo['boxes']['W']
 win=windows(ar,case,geo)
 if train:
  sel.HELDOUT_SEAL=None;lab,_=sel.read_training_label(ar,case,f)
 else:
  sel.HELDOUT_SEAL=sha(out/f'selection_{f}.json');lab=heldout_label(ar,case,f)
 assert lab.min()>=0 and lab.max()<16
 if train:
  with np.load(scratch/(case+'.npz')) as z:grids={(v,k):z[f'{f}_{k}'] for v in features for k in ks}
 else:
  grids={}
  for item in geo['outputs']:
   if item['arm']=='W' and item['batch']==0 and item['K'] in ks:
    path=Path(item['path']);check(path,item['sha256'])
    with np.load(path) as z:grids['B12',item['K']]=z['cluster_ids']
  assert len(grids)==len(ks)
 dic={};keys=[(v,k,u) for v,k in grids for u in ('U1','U2')]
 hist={t:np.zeros((t[1]+1,16),np.int64) for t in keys}
 sampled={t:np.zeros_like(v) for t,v in hist.items()}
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
   if i%3==0:sampled[v,k,'U1']+=hc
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
   if i%3==0:sampled[v,k,'U2']+=hc
   hist[v,k,'U2']+=hc;predcount[v,k,'U2'][i]=hc.sum(axis=1)
 for (v,k,u),hc in hist.items():
  key=f'{v}_{k}_{u}';assert np.array_equal(hc.sum(axis=0),truth.sum(axis=0))
  dic[key+'_third']=sampled[v,k,u];dic[key]=hc;dic[key+'_n']=predcount[v,k,u]
 np.savez_compressed(dst,truth=truth,**dic)
 rec.write_text(json.dumps(dict(case=case,fold=f,phase='mapping' if train else 'scoring',sha=sha(dst),slices=len(win))))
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
def values(h,m,rule):
 i,d=metrics(h,m,rule);org=[1,2] if rule in ('M-B','M-D') else [6,1]
 return [*np.nan_to_num(i[org],nan=1.),*np.nan_to_num(d[org],nan=1.),np.nanmean(i)]
def greedy(hs):
 h=np.array([small(h,'M-B') for h in hs]);m=np.zeros(h.shape[1],int);best=0.
 def objective(v):
  scores=[]
  for i in (1,2):
   tp=h[:,v==i,i].sum(1);den=h[:,:,i].sum(1)+h[:,v==i,:].sum((1,2))-tp;scores.append(np.divide(tp,den,out=np.ones_like(tp,dtype=float),where=den>0).mean())
  return np.mean(scores)
 while True:
  winner=None
  for k in np.where(m[:-1]==0)[0]:
   for i in (1,2):
    v=m.copy();v[k]=i;t=objective(v)
    if t>best:best=t;winner=v
  if winner is None:return m
  m=winner
def selection(f,tr):
 stats={};outmaps={}
 for k in ks:
  for u in ('U1','U2'):
   for scope in ('all','third'):
    hs=[]
    for c in tr:
     with np.load(scratch/f'confusion/fold{f}/{c}.npz') as z:hs.append(z[f'B12_{k}_{u}'+('_third' if scope=='third' else '')])
    h=sum(hs)
    for rule in ('M-A','M-B','M-D'):
     m=greedy(hs) if rule=='M-D' else mapping(h,rule)
     outmaps[f'{k}_{u}_{scope}_{rule}']=m.tolist()
     if (u,scope,rule)==('U1','all','M-A'):stats[k]=np.mean([np.mean(values(x,m,rule)[:2]) for x in hs])
 return dict(K=min(stats,key=lambda k:(-stats[k],k)),scores=stats,maps=outmaps)
def main():
 import csv
 seal=read(out/'MAP_SEAL.json');assert len(seal)==128 and len(read(out/'PARITY.json'))==20 and all(r['differing_patches']==0 for r in read(out/'PARITY.json'))
 for c,h in seal.items():gate('verify '+c);check(scratch/(c+'.npz'),h)
 sel.OUT=out;sel.gate=gate
 rows=[]
 with zipfile.ZipFile(sel.ARCH) as ar,ThreadPoolExecutor(14) as pool:
  for f in range(5):
   te=sel.FOLDS[str(f)];tr=sorted(sel.DEV-set(te))
   for c in tr:detailed_counts(c,f,True,ar,pool)
   x=selection(f,tr);save(f'selection_{f}.json',x);p=out/f'selection_{f}.json';p.with_suffix('.sha256').write_text(sha(p));k=x['K']
   for c in te:
    detailed_counts(c,f,False,ar,pool)
    with np.load(scratch/f'confusion/fold{f}/{c}.npz') as z:
     for u in ('U1','U2'):
      for scope in ('all','third'):
       for rule in ('M-A','M-B','M-D'):
        m=np.array(x['maps'][f'{k}_{u}_{scope}_{rule}']);v=values(z[f'B12_{k}_{u}'],m,'M-B' if rule=='M-D' else rule);rows.append([c,f,k,u,scope,rule,*v])
 with (out/'BASELINE_CASES.csv').open('w') as fp:
  w=csv.writer(fp);w.writerow('case fold K render scope rule liver_iou spleen_iou liver_dice spleen_dice miou'.split());w.writerows(rows)
if __name__=='__main__':main()
