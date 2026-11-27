"""One native F1/component path; frozen rendering is imported, never rewritten."""
import importlib.util
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('sealed_F1',R/'audit/round19/rendering.py')
render=importlib.util.module_from_spec(spec);spec.loader.exec_module(render)
TH=[.5,.4,.3,.25,.2,.15,.1]
def window(hu):
 # Exact CT branch of normalize_pixels and saved uint16 round-trip.
 im=np.clip((np.asarray(hu,dtype=np.float32)+150.)/400.,0,1).astype(np.float32)
 return np.rint(im*65535).astype(np.uint16).astype(np.float32)/65535.
def fields(soft,images,boxes,oi,sigma_z=0):
 p=soft[...,oi]
 if sigma_z:p=ndi.gaussian_filter1d(p,sigma_z,axis=0,mode='reflect',truncate=4)
 field=np.empty((len(images),512,512),np.float32)
 for z,hu in enumerate(images):field[z]=render.field(p[z],window(hu),boxes[z],'whole',True)
 return field
def evidence_and_prior(soft,images,boxes,oi):
 mass=np.empty((len(images),512,512),np.float32);prior=np.zeros_like(mass,dtype=bool)
 yy,xx=np.mgrid[:512,:512]
 for z,hu in enumerate(images):
  mass[z]=render.inverse_shift(soft[z,...,oi],{'box':boxes[z],'shape':[512,512]},448)
  dy,dx=np.mgrid[-5:6,-5:6]
  opened=ndi.binary_opening(np.asarray(hu)>-500,structure=dx*dx+dy*dy<=25)
  lab,n=ndi.label(opened,structure=np.ones((3,3),int))
  if n:
   counts=np.bincount(lab.ravel());counts[0]=0;body=ndi.binary_fill_holes(lab==counts.argmax());y,x=np.where(body)
   # Half coordinates of the original image-only body bounding box.
   xm=(int(x.min())+int(x.max()))/2;ym=(int(y.min())+int(y.max()))/2
   inside=(xx>=x.min())&(xx<=x.max())&(yy>=y.min())&(yy<=y.max())
   prior[z]=inside&((xx<xm) if oi==0 else ((xx>=xm)&(yy>=ym)))
 return mass,prior
def finish(field,threshold,rule='size',evidence=None,prior=None):
 masks=np.stack([render.post_guided(f,threshold) for f in field])
 if rule=='size':return render.largest(masks,np.ones((3,3,3),bool))
 lab,n=ndi.label(masks,np.ones((3,3,3),bool))
 if not n:return masks
 sizes=np.bincount(lab.ravel(),minlength=n+1)
 mass=np.bincount(lab.ravel(),weights=evidence.ravel(),minlength=n+1)
 score=mass.copy()
 if rule=='prior':
  inside=np.bincount(lab.ravel(),weights=prior.ravel(),minlength=n+1)
  score*=inside/np.maximum(sizes,1)
 elif rule!='mass':raise ValueError(rule)
 winner=min(range(1,n+1),key=lambda i:(-score[i],-mass[i],i))
 return lab==winner
