"""Pixel-identical vectorized implementation of primary side_components.
Only component bookkeeping changes; connectivity, centroid side, size/ID ties unchanged.
"""
from helpers import *
def side_components(mask,bbox,keep_largest):
 lab,n=ndi.label(mask,np.ones((3,3),int));ids=lab.ravel();sizes=np.bincount(ids,minlength=n+1);x=np.broadcast_to(np.arange(mask.shape[1]),mask.shape).ravel();sums=np.bincount(ids,weights=x,minlength=n+1);centroids=np.divide(sums,sizes,out=np.zeros(n+1),where=sizes>0);mid=(bbox[1]+bbox[3])/2;out=[]
 for side in [0,1]:
  eligible=np.flatnonzero((sizes>0)&((centroids<mid) if side==0 else (centroids>=mid)));eligible=eligible[eligible!=0]
  if keep_largest and len(eligible):eligible=eligible[np.argmax(sizes[eligible])][None]
  lookup=np.zeros(n+1,bool);lookup[eligible]=True;out.append(lookup[lab])
 return out
