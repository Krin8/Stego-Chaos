from helpers import *
pydicom=p.pydicom;largest=p.largest
def repaired_body(a,t):
 yy,xx=np.mgrid[-5:6,-5:6];disk=xx*xx+yy*yy<=25
 closed=ndi.binary_closing(np.pad(a>(.25*t),5),structure=disk)[5:-5,5:-5]
 return ndi.binary_fill_holes(largest(closed,np.ones((3,3),int)))

def normalize_repaired(path):
 ds=pydicom.dcmread(path);a=ds.pixel_array.astype(np.float32)
 if ds.Modality!='MR' or 'OutPhase' in str(path):raise ValueError('Eligible MR only')
 if not np.isfinite(a).all():raise ValueError('Nonfinite MRI')
 # Otsu histogram on stored MRI pixels, 256 bins; fixed independent of labels.
 yy,xx=np.mgrid[-3:4,-3:4];disk=xx*xx+yy*yy<=9
 if a.max()==a.min():return np.zeros_like(a),np.zeros_like(a,bool),[0,0,max(a.shape)],dict(constant=True,empty_body=True,low=float(a.min()),high=float(a.max()),otsu=float(a.min()))
 hist,edges=np.histogram(a,bins=256);mid=(edges[:-1]+edges[1:])/2
 w1=np.cumsum(hist);w2=np.cumsum(hist[::-1])[::-1];m1=np.cumsum(hist*mid)/np.maximum(w1,1);m2=(np.cumsum((hist*mid)[::-1])/np.maximum(w2[::-1],1))[::-1]
 between=w1[:-1]*w2[1:]*(m1[:-1]-m2[1:])**2;t=float(mid[:-1][np.argmax(between)])
 body=repaired_body(a,t)
 ys,xs=np.where(body)
 if not len(ys):return np.zeros_like(a),body,[0,0,max(a.shape)],dict(constant=False,empty_body=True,low=0.,high=0.,otsu=t)
 lo,hi=np.percentile(a[body],[1,99.9]);constant=bool(hi<=lo)
 im=np.zeros_like(a) if constant else np.clip((a-lo)/(hi-lo),0,1).astype(np.float32)
 side=int(np.ceil(max(ys.max()-ys.min()+1,xs.max()-xs.min()+1)*1.1));box=[int(np.floor((ys.min()+ys.max()+1-side)/2)),int(np.floor((xs.min()+xs.max()+1-side)/2)),side]
 return im,body,box,dict(constant=constant,empty_body=False,low=float(lo),high=float(hi),otsu=t)
