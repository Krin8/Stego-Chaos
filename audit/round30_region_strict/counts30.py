from setup30 import *
from concurrent.futures import ThreadPoolExecutor
from audit.round18 import rendering
from scipy import ndimage as ndi
import zipfile
torch.set_num_threads(1)
G=np.arange(784,dtype=np.float32).reshape(28,28)
def countpath(f,c):return scratch/'counts'/f'fold{f}'/(c+'.npz')
def native_foot(a,box):
 if a=='W':return rendering.inverse_grid(G,{'box':box,'shape':(512,512)},mode='nearest',outside=784).astype(np.int32)
 y,x,b,r=box;z=np.full((512,512),784,np.int32);z[y:b,x:r]=F.interpolate(torch.from_numpy(G)[None,None],size=(b-y,r-x),mode='nearest')[0,0].numpy().astype(np.int32);return z
def fields(ids,k,a,box,foot,im,mi,den,pool):
 lut=np.append(ids.ravel(),np.uint8(k));u1=lut[foot]
 def chan(j):
  grid=(ids==j).astype(np.float32)
  x=rendering.inverse_rect(grid,box) if a=='R' else rendering.inverse_grid(grid,{'box':box,'shape':im.shape},mode='bilinear',outside=0)
  p=ndi.uniform_filter(x,17);coef=(ndi.uniform_filter(im*x,17)-mi*p)/den
  y=np.clip(ndi.uniform_filter(coef,17)*im+ndi.uniform_filter(p-coef*mi,17),0,1)
  return j,y
 top=np.zeros_like(im);u2=np.zeros(im.shape,np.uint8)
 for j,y in pool.map(chan,np.unique(ids).tolist()):
  take=y>top;np.copyto(top,y,where=take);u2[take]=j
 u2[foot==784]=k;return u1,u2
def counts(ar,pool,c,f,phase):
 gate('counts '+phase+' '+str(f)+' '+c);p=countpath(f,c);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and p.with_suffix('.sha256').exists():check(p,p.with_suffix('.sha256').read_text());return
 assert c in sel.DEV and c not in sel.TEST
 split=read(out/'SPLIT.json')
 if phase=='calibration':assert c in split['cal']
 else:assert (out/'K_STAR.sha256').read_text().split()[0]==sha(out/'K_STAR.json')
 held=f==fold[c]
 if phase=='evaluation' and held:check(out/f'EVAL_MAPS_{f}.json',(out/f'EVAL_MAPS_{f}.sha256').read_text())
 # Guarded archive reader records each actual member open. Record the matching phase separately.
 sel.ACTIVE_FOLD=f;sel.ACTIVE_LABEL=sel.LABEL_MEMBER[c];sel.HELDOUT_SEAL='sealed-maps' if held else None
 try:blob=ar.read(sel.ACTIVE_LABEL)
 finally:sel.ACTIVE_LABEL=None;sel.ACTIVE_FOLD=None
 with (out/'PHASE_OPENS.jsonl').open('a') as fp:print(json.dumps(dict(case=c,fold=f,phase=phase,member=sel.LABEL_MEMBER[c],heldout_in_fold=held)),file=fp)
 img=sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob));header=sel.HEADER[c];assert tuple(img.shape)==tuple(header['rule']['shape']) and np.allclose(img.affine,np.asarray(header['rule']['affine_ras']),rtol=0,atol=1e-4)
 gt=base.to_canonical(np.asarray(img.dataobj),header['rule'])[::3];assert gt.min()>=0 and gt.max()<16
 win=np.load(base.IMAGE_CACHE/(c+'.npy'),mmap_mode='r');wb=read(base.B/(c+'.json'));rb=read(base.R/(c+'.json'));assert len(gt)==len(win)==len(wb['boxes']) and wb['z_indices']==rb['z_indices']
 with np.load(scratch/(c+'.npz')) as z:grids={(a,k):z[f'{a}_{f}_{k}'] for a in ('W','R') for k in ks}
 dic={};truth=np.zeros((len(gt),16),np.int32)
 for k in ks:
  for u in ('U1','U2'):
   dic[f'{k}_{u}']=np.zeros((k+1,k+1,16),np.int64);dic[f'{k}_{u}_slice']=np.zeros((len(gt),k+1,k+1),np.int32)
 export=phase=='evaluation' and held
 if export:
  star=read(out/'K_STAR.json')['K'];cfg=read(out/f'EVAL_MAPS_{f}.json');outputs={};direct={}
  for u in ('U1','U2'):
   for rule in ('MA','MD'):
    outputs[u,rule]=np.empty((len(gt),512,128),np.uint8)
    direct[u,rule]=np.zeros((3,16),np.int64)
 for i,(sl,w,box,rect) in enumerate(zip(gt,win,wb['boxes'],rb['rectangles'],strict=True)):
  t=sl.astype(np.int32);truth[i]=np.bincount(t.ravel(),minlength=16);im=w.astype(np.float32)/65535.;mi=ndi.uniform_filter(im,17);den=ndi.uniform_filter(im*im,17)-mi*mi+.01
  fw=native_foot('W',box);fr=native_foot('R',rect)
  for k in ks:
   ww=fields(grids['W',k][i],k,'W',box,fw,im,mi,den,pool);rr=fields(grids['R',k][i],k,'R',rect,fr,im,mi,den,pool)
   for u,l,r in zip(('U1','U2'),ww,rr):
    pair=l.astype(np.int32)*(k+1)+r
    h=np.bincount((pair*16+t).ravel(),minlength=(k+1)**2*16).reshape(k+1,k+1,16)
    dic[f'{k}_{u}']+=h;dic[f'{k}_{u}_slice'][i]=h.sum(2)
    if export and k==star:
     for rule in ('MA','MD'):
      co=cfg[f'{k}_{u}'];lev=np.array(co['W'][rule])[l]==6;sp=np.array(co['R'][rule])[r]==1
      ids=np.where(sp,1,np.where(lev,2,0)).astype(np.uint8)
      direct[u,rule]+=np.bincount((ids.astype(np.int32)*16+t).ravel(),minlength=48).reshape(3,16)
      outputs[u,rule][i]=ids[:,0::4]|(ids[:,1::4]<<2)|(ids[:,2::4]<<4)|(ids[:,3::4]<<6)

 for k in ks:
  for u in ('U1','U2'):assert np.array_equal(dic[f'{k}_{u}'].sum((0,1)),truth.sum(0))
 if export:
  md=scratch/'combined_maps';md.mkdir(exist_ok=True)
  for (u,rule),h3 in direct.items():
   co=cfg[f'{star}_{u}'];L=np.array(co['W'][rule])[:,None]==6;S=np.array(co['R'][rule])[None,:]==1
   lut=np.where(S,1,np.where(L,2,0));joint=dic[f'{star}_{u}']
   assert np.array_equal(h3,np.stack([joint[lut==j].sum(0) for j in range(3)]))
  op=md/(c+'.npz')
  with op.open('wb') as fp:np.savez_compressed(fp,**{u+'_'+r:x for (u,r),x in outputs.items()})
  op.with_suffix('.sha256').write_text(sha(op))
 tmp=p.with_suffix('.partial')
 with tmp.open('wb') as fp:np.savez_compressed(fp,truth=truth,**dic)
 os.replace(tmp,p);p.with_suffix('.sha256').write_text(sha(p))
