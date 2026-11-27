from counts30 import *
from scipy.optimize import linear_sum_assignment
import csv
def organ_hist(h):
 return np.stack((h.sum(1)-h[:,6]-h[:,1],h[:,6],h[:,1]),1)
def fit_mapping(hs,region):
 if region:hs=[h[:-1] for h in hs]
 H=sum(hs);classes=[0]+([j for j in range(1,16) if H[:,j].sum()>0] if region else list(range(1,16)))
 inside=H if region else H[:-1]
 row,col=linear_sum_assignment(inside[:,classes],maximize=True);k=len(inside);ma=np.full(k+1,-1,int);ma[-1]=0;ma[row]=np.array(classes)[col]
 x=np.stack([organ_hist(h) for h in hs]);md=np.zeros(x.shape[1],int)
 def obj(m):
  vals=[]
  for j in (1,2):
   tp=x[:,m==j,j].sum(1);un=x[:,:,j].sum(1)+x[:,m==j,:].sum((1,2))-tp;vals.append(np.divide(tp,un,out=np.ones_like(tp,dtype=float),where=un>0).mean())
  return np.mean(vals)
 best=obj(md)
 while True:
  win=None
  for i in range(k):
   if md[i]:continue
   for j in (1,2):
    v=md.copy();v[i]=j;s=obj(v)
    if s>best:win=v;best=s
  if win is None:break
  md=win
 if region:md=np.append(md,0)
 return dict(MA=ma.tolist(),MD=np.choose(md,[0,6,1]).tolist(),classes=classes)
def fitmaps(f,tr,cal=False):
 cfg={}
 for k in ks:
  for u in (('U1',) if cal else ('U1','U2')):
   hs={'W':[],'R':[]};key=f'{k}_{u}';gate(f'fit mappings {f} {key}')
   for c in tr:
    with np.load(countpath(f,c)) as z:H=z[key]
    hs['W'].append(H.sum(1));hs['R'].append(H.sum(0))
   cfg[key]={a:fit_mapping(h,a=='R') for a,h in hs.items()}
 return cfg
def classify(cfg,rule,hybrid):
 w=np.array(cfg['W'][rule]);r=np.array(cfg['R'][rule]);l=w[:,None]==6;s=(r[None,:]==1) if hybrid else (w[:,None]==1);label=np.broadcast_to(np.where(s,1,np.where(l,6,0)),(len(w),len(r)))
 return label,np.broadcast_to(l&s,label.shape)
def evaluate(z,cfg,k,u,rule,hybrid):
 key=f'{k}_{u}';H=z[key];label,over=classify(cfg[key],rule,hybrid);gt=H.sum((0,1));d=dict(overlap=int(H[over].sum()))
 for j,name in [(6,'liver'),(1,'spleen')]:
  mask=label==j;tp=H[:,:,j][mask].sum();pred=H[mask].sum();den=gt[j]+pred-tp
  d[name+'_iou']=tp/den if den else 1.;d[name+'_dice']=2*tp/(pred+gt[j]) if pred+gt[j] else 1.
 return d
def extra(z,cfg,k,u,rule,hybrid):
 key=f'{k}_{u}';label,_=classify(cfg[key],rule,hybrid);truth=z['truth'];counts=z[key+'_slice'];d={}
 for j,name in [(6,'liver'),(1,'spleen')]:
  ec=counts[truth[:,j]==0][:,label==j].sum(1)
  d[name+'_empty_fp_pixels']=int(ec.sum());d[name+'_empty_fp_slices']=int(np.count_nonzero(ec));d[name+'_empty_slices']=int((truth[:,j]==0).sum())
 H=z[key];organ=H[:,:,1].sum(0 if hybrid else 1)
 d['spleen_fragmentation']=int((organ[:-1]>.05*organ.sum()).sum());return d
def table(name,rs):
 with (out/name).open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main():
 sel.OUT=out;sel.gate=gate
 split=read(out/'SPLIT.json');cal=split['cal'];ev=split['evaluation'];seal=read(out/'MAP_SEAL.json');assert set(seal)==set(cases)
 for c,h in seal.items():gate('verify '+c);check(scratch/(c+'.npz'),h)
 with ThreadPoolExecutor(14) as pool,zipfile.ZipFile(sel.ARCH) as ar:
  calib=[]
  for f in range(5):
   for c in cal:counts(ar,pool,c,f,'calibration')
   cfg=fitmaps(f,[c for c in cal if fold[c]!=f],True);save(f'CAL_MAPS_{f}.json',cfg)
   for c in cal:
    if fold[c]!=f:continue
    with np.load(countpath(f,c)) as z:
     for k in ks:calib.append(dict(case=c,fold=f,K=k,**evaluate(z,cfg,k,'U1','MA',True)))
  table('CALIBRATION.csv',calib);scores={k:np.mean([(r['liver_iou']+r['spleen_iou'])/2 for r in calib if r['K']==k]) for k in ks};star=min(ks,key=lambda k:(-scores[k],k));save('K_STAR.json',dict(K=star,edge=star in (ks[0],ks[-1]),scores=scores,cases=cal));(out/'K_STAR.sha256').write_text(sha(out/'K_STAR.json'))
  rs=[]
  for f in range(5):
   tr=[c for c in cases if fold[c]!=f];te=[c for c in ev if fold[c]==f]
   for c in tr:counts(ar,pool,c,f,'evaluation')
   cfg=fitmaps(f,tr);save(f'EVAL_MAPS_{f}.json',cfg);(out/f'EVAL_MAPS_{f}.sha256').write_text(sha(out/f'EVAL_MAPS_{f}.json'))
   diagnostic={k:[] for k in ks}
   for c in tr:
    with np.load(countpath(f,c)) as z:
     for k in ks:
      v=evaluate(z,cfg,k,'U1','MA',True);diagnostic[k].append((v['liver_iou']+v['spleen_iou'])/2)
   ds={k:float(np.mean(vals)) for k,vals in diagnostic.items()}
   save(f'OUTER_TRAIN_DIAGNOSTIC_{f}.json',dict(scores=ds,winner=min(ks,key=lambda k:(-ds[k],k)),selected_global=star))
   for c in te:
    counts(ar,pool,c,f,'evaluation')
    with np.load(countpath(f,c)) as z:
     for k in ks:
      for u in ('U1','U2'):
       for rule in ('MA','MD'):
        for hy in (False,True):rs.append(dict(case=c,fold=f,K=k,render=u,mapping=rule,pipeline='combined' if hy else 'A0',**evaluate(z,cfg,k,u,rule,hy),**extra(z,cfg,k,u,rule,hy)))
  table('CASES.csv',rs)
if __name__=='__main__':main()
