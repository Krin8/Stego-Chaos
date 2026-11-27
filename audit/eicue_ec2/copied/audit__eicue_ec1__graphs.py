"""EC1 graph changes only; pilot eigenpartition and Gate0 body logic retained."""
from common import *
ns=reuse('audit/eicue_ec1/pilot_generate.py',['norm','partition']);norm=ns['norm'];partition=ns['partition']
yy,xx=np.indices((28,28));xy=np.stack([yy.ravel(),xx.ravel()],1);dspace=((xy[:,None]-xy[None,:])**2).sum(-1)
def patches(a):return a.reshape(28,16,28,16).transpose(0,2,1,3).reshape(784,256)
def prepare(im,p):
 mu=np.array(p['mean']);sd=np.array(p['std']);unit=(np.asarray(im)*sd[:,None,None]+mu[:,None,None]).mean(0).clip(0,1).astype(np.float32)
 lab,n=ndi.label(unit>.05,structure=np.ones((3,3)));fallback=False
 if n:
  counts=np.bincount(lab.ravel());counts[0]=0;body=ndi.binary_fill_holes(lab==counts.argmax());body=patches(body).mean(1)>=.5
 else:body=np.ones(784,bool);fallback=True
 if not body.any():body[:]=True;fallback=True
 if body.sum()<10:raise RuntimeError('Too few body nodes')
 small=F.interpolate(torch.from_numpy(np.array(im))[None],(28,28),mode='bilinear',align_corners=False)
 rgb=small[0].numpy().transpose(1,2,0).reshape(784,3)*sd+mu
 hu=400*patches(unit).mean(1)-150
 adjacent=(dspace==1)&body[:,None]&body[None,:];dist=np.abs(hu[:,None]-hu[None,:])[adjacent];sig=max(float(np.median(dist)) if len(dist) else 0.,5.)
 return unit,body,rgb,hu,sig,fallback

def canonical(vec,degree,body,keep,k):
 e=np.zeros((784,8),np.float64);e[keep,:k]=vec;fallback=0
 eligible=body[keep];w=degree[eligible]
 for col in range(k):
  a=vec[eligible,col];m=float(np.dot(w,a)/w.sum())
  if abs(m)<=1e-12:m=float(a[np.argmax(abs(a))]);fallback+=1
  if m<0:e[:,col]*=-1
 return e,fallback

def construct(f,im,p,sigma_rgb):
 unit,body,rgb,hu,sig,fall=prepare(im,p);seg=np.maximum(np.clip(f@f.T,-1,1),0);seg/=seg.max()
 color=np.zeros((784,784),np.float64);a,b=np.where(dspace<=1);color[a,b]=np.exp(-np.sum((rgb[a]-rgb[b])**2,axis=1)/(2*sigma_rgb**2))
 intensity=np.exp(-(hu[:,None]-hu[None,:])**2/(2*sig**2))*(dspace<=4)
 result={}
 for arm in ['E0','E1','E2','E3']:
  if arm=='E3':
   base=result['E2'];keep=base['keep'];vals=base['vals'];allvec=base['allvec'];degree=base['degree'];k=8
  else:
   keep=np.arange(784) if arm=='E0' else np.flatnonzero(body)
   w=(seg.astype(np.float64)+(intensity if arm=='E2' else color))[np.ix_(keep,keep)];degree=w.sum(1);inv=1/np.sqrt(degree);lap=np.eye(len(w))-inv[:,None]*w*inv[None,:]
   # E0 exactly preserves pilot 0..8 eigensolver request.
   vals,allvec=eigh(lap,subset_by_index=[0,8 if arm=='E0' else 9],check_finite=False,driver='evr')
   k=8 if arm=='E0' else int(np.argmax(vals[3:10]-vals[2:9])+2)
  vec=allvec[:,1:k+1];g=np.full(784,8,np.uint8);g[keep]=partition(vec);canon,cf=canonical(vec,degree,body,keep,k)
  result[arm]=dict(grid=g.reshape(28,28),eigen=canon,rawvec=vec,allvec=allvec,vals=vals,degree=degree,keep=keep,body=body,k=k,sign_fallbacks=cf,body_fallback=fall,sigma_hu=sig)
 return result

def identity1(grid,f,centers):
 out=np.full(784,8,np.uint8);g=grid.ravel()
 for c in range(8):
  mask=g==c
  if mask.any():out[mask]=np.argmax(norm(f[mask].mean(0))@centers.T)
 return out.reshape(28,28)
def identity2(grid,eigen,centers):
 out=np.full(784,8,np.uint8);g=grid.ravel()
 for c in range(8):
  mask=g==c
  if mask.any():out[mask]=np.argmin(((centers-eigen[mask].mean(0))**2).sum(1))
 return out.reshape(28,28)
