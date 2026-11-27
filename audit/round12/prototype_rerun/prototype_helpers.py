import numpy as np
from scipy import ndimage as nd
def patch(mask,box):
 y,x,n=box
 # PyTorch nearest resize maps j to floor(j * source/448)
 a=np.arange(448)*n//448
 yy=y+a;xx=x+a
 small=mask[np.ix_(np.clip(yy,0,511),np.clip(xx,0,511))] & ((yy>=0)&(yy<512))[:,None] & ((xx>=0)&(xx<512))[None,:]
 return small.reshape(28,16,28,16).sum((1,3))>=128

def medoids(x,c):
 out=np.zeros((9,768),np.float32);ix=np.full(9,-1)
 for k in range(9):
  sel=np.flatnonzero(c.ravel()==k)
  if not len(sel):continue
  a=x[sel].astype(np.float64);norm=(a*a).sum(1)
  d=np.sqrt(np.maximum(0,norm[:,None]+norm[None,:]-2*(a@a.T)));np.fill_diagonal(d,0)
  j=sel[np.argmin(d.sum(1))];out[k]=x[j];ix[k]=j
 return out,ix

def soft(x,centers):
 # Negative squared Euclidean logits in float64 before returning float32 probability grids.
 x=x.astype('d');c=centers.astype('d')
 d=(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T
 z=np.exp(-(d-d.min(1)[:,None])/temp)
 return (z/z.sum(1)[:,None]).astype('f')
