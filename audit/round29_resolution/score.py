from shared import *
from score_heldout import heldout_label
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ThreadPoolExecutor
from audit.round19 import rendering
import csv
arms=('A0','A1','A2'); size=dict(A0=28,A1=56,A2=42)
torch.set_num_threads(1)
def render_counts(ar,pool,c,f,held):
 gate('score '+str(f)+' '+c)
 d=scratch/'counts'/str(f);d.mkdir(parents=True,exist_ok=True);p=d/(c+'.npz')
 if p.exists() and p.with_suffix('.sha256').exists():check(p,p.with_suffix('.sha256').read_text());return
 sel.OUT=out;sel.gate=gate
 if held:
  sel.HELDOUT_SEAL=sha(out/f'SELECTION_{f}.json');lab=heldout_label(ar,c,f)
 else:
  sel.HELDOUT_SEAL=None;lab,_=sel.read_training_label(ar,c,f)
 gt=lab[::3];meta=read(cache/(c+'.json'));win=np.load(base.IMAGE_CACHE/(c+'.npy'),mmap_mode='r');assert len(gt)==len(win)
 hists={};slice_counts={};arrays={}
 for a in arms:
  with np.load(scratch/a/(c+'.npz')) as z:
   for k in ks:
    arrays[a,k]=z[f'{f}_{k}'].reshape(-1,size[a],size[a])
    for u in ('U1','U2'):
     hists[a,k,u]=np.zeros((k+1,16),np.int64);slice_counts[a,k,u]=np.zeros((len(gt),k+1),np.int32)
 truth=np.zeros((len(gt),16),np.int32)
 for i,(w,box,sl) in enumerate(zip(win,meta['boxes'],gt)):
  im=w.astype(np.float32)/65535.;t=sl.astype(np.int32);truth[i]=np.bincount(t.ravel(),minlength=16)
  mi=ndi.uniform_filter(im,17);den=ndi.uniform_filter(im*im,17)-mi*mi+.01;geom=dict(box=box,shape=t.shape)
  for a in arms:
   g=size[a];G=np.arange(g*g,dtype=np.float32).reshape(g,g)
   def inv(x,mode,outside=0):
    if a=='A1':
     if outside:return rendering.inverse_shift(x+1,geom,448,mode)-1
     return rendering.inverse_shift(x,geom,448,mode)
    return rendering.inverse_grid(x,geom,mode=mode,outside=outside)
   foot=inv(G,'nearest',g*g).astype(np.int32);foot[foot<0]=g*g
   patch=np.bincount((foot*16+t).ravel(),minlength=(g*g+1)*16).reshape(-1,16)
   for k in ks:
    ids=arrays[a,k][i];hc=np.zeros((k+1,16),np.int64);np.add.at(hc,ids.ravel(),patch[:-1]);hc[k]=patch[-1];hists[a,k,'U1']+=hc;slice_counts[a,k,'U1'][i]=hc.sum(1)
    def channel(j):
     x=inv((ids==j).astype(np.float32),'bilinear');mp=ndi.uniform_filter(x,17);coef=(ndi.uniform_filter(im*x,17)-mi*mp)/den
     y=np.clip(ndi.uniform_filter(coef,17)*im+ndi.uniform_filter(mp-coef*mi,17),0,1)
     if i==0 and j==int(ids[0,0]):assert np.array_equal(y,rendering.guided(im,x))
     return j,y
    top=np.zeros_like(im);pred=np.zeros(im.shape,np.uint8)
    for j,y in pool.map(channel,np.unique(ids).tolist()):
     take=y>top;np.copyto(top,y,where=take);pred[take]=j
    pred[foot==g*g]=k
    hc=np.bincount((pred.astype(np.int32)*16+t).ravel(),minlength=(k+1)*16).reshape(-1,16);hists[a,k,'U2']+=hc;slice_counts[a,k,'U2'][i]=hc.sum(1)
 dic=dict(truth=truth)
 for (a,k,u),h in hists.items():
  assert np.array_equal(h.sum(0),truth.sum(0));key=f'{a}_{k}_{u}';dic[key]=h;dic[key+'_n']=slice_counts[a,k,u]
 part=p.with_suffix('.partial')
 with part.open('wb') as fp:np.savez_compressed(fp,**dic)
 os.replace(part,p);p.with_suffix('.sha256').write_text(sha(p))
def metrics(h,m):
 tp=np.array([h[m==j,j].sum() for j in range(16)]);pred=np.array([h[m==j].sum() for j in range(16)]);gt=h.sum(0);union=pred+gt-tp
 return np.divide(tp,union,out=np.full(16,np.nan),where=union>0),np.divide(2*tp,pred+gt,out=np.ones(16),where=pred+gt>0)
def select(f,tr):
 data={};scores={}
 for a in arms:
  for k in ks:
   for u in ('U1','U2'):
    gate(f'select {f} {a} {k} {u}');key=f'{a}_{k}_{u}';hs=[]
    for c in tr:
     with np.load(scratch/'counts'/str(f)/(c+'.npz')) as z:hs.append(z[key])
    H=sum(hs);r,col=linear_sum_assignment(H[:-1],maximize=True);m=np.full(k+1,-1,int);m[-1]=0;m[r]=col
    subsets={o:sel.choose_subset(H[:-1,j],H[:-1].sum(1)-H[:-1,j],H[:,j].sum())[0] for o,j in [('liver',6),('spleen',1)]}
    data[key]=dict(mapping=m.tolist(),L1=subsets)
    if u=='U1':scores[a,k]=float(np.mean([np.nan_to_num(metrics(h,m)[0][[6,1]],nan=1.) for h in hs]))
 def best(allowed):return min((x for x in scores if x[0] in allowed),key=lambda x:(-scores[x],x[1],arms.index(x[0])))
 return dict(fold=f,train=tr,configs=data,training_scores={str(v):t for v,t in scores.items()},choices={a:best([a]) for a in arms}|{'finer':best(arms[1:]),'joint':best(arms)})
def table(name,rows):
 with (out/name).open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 for a in arms:
  receipts=read(out/f'{a}_MAP_SEAL.json');assert set(receipts)==set(cases)
  for c,h in receipts.items():gate('verify '+c);check(scratch/a/(c+'.npz'),h)
 rs=[]
 with ThreadPoolExecutor(14) as pool,zipfile.ZipFile(sel.ARCH) as ar:
  for f in range(5):
   tr=[c for c in cases if fold[c]!=f];te=[c for c in cases if fold[c]==f]
   for c in tr:render_counts(ar,pool,c,f,False)
   s=select(f,tr);save(f'SELECTION_{f}.json',s);p=out/f'SELECTION_{f}.json';p.with_suffix('.sha256').write_text(sha(p))
   for c in te:
    render_counts(ar,pool,c,f,True)
    with np.load(scratch/'counts'/str(f)/(c+'.npz')) as z:
     truth=z['truth']
     for label,(a,k) in s['choices'].items():
      for u in ('U1','U2'):
       key=f'{a}_{k}_{u}';h=z[key];counts=z[key+'_n'];cfg=s['configs'][key];m=np.array(cfg['mapping']);iou,dice=metrics(h,m);row=dict(case=c,fold=f,selection=label,arm=a,K=k,render=u,miou=np.nanmean(iou))
       for org,j in [('liver',6),('spleen',1)]:
        keep=cfg['L1'][org];tp=h[keep,j].sum();p=h[keep].sum();g=h[:,j].sum();den=p+g-tp;empty=truth[:,j]==0;ec=counts[empty][:,m==j].sum(1)
        row.update({org+'_iou':np.nan_to_num(iou[j],nan=1.),org+'_dice':dice[j],org+'_L1':tp/den if den else 1.,org+'_frag':int((h[:-1,j]>.05*g).sum()),org+'_empty_fp_pixels':int(ec.sum()),org+'_empty_fp_slices':int((ec>0).sum())})
       rs.append(row)
 table('CASES.csv',rs)
if __name__=='__main__':main()
