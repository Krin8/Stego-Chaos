import numpy as np
from scipy import ndimage as nd
def inverse(field,box):
    y,x,s=box;t=np.maximum(0,(np.arange(s,dtype=np.float32)+.5)*np.float32(28/s)-.5)
    lo=t.astype(int);hi=np.minimum(lo+1,27);b=(t-lo).astype(np.float32)
    sample=(1-b[:,None])*((1-b)*field[lo[:,None],lo]+b*field[lo[:,None],hi])+b[:,None]*((1-b)*field[hi[:,None],lo]+b*field[hi[:,None],hi])
    v=np.zeros((512,512),np.float32);Y,X=max(0,y),max(0,x);Y1,X1=min(y+s,512),min(x+s,512)
    v[Y:Y1,X:X1]=sample[Y-y:Y1-y,X-x:X1-x]
    return v

def guided(im,soft):
    filt=lambda x:nd.uniform_filter(x,17,mode='reflect')
    mi,mp=filt(im),filt(soft)
    a=(filt(im*soft)-mi*mp)/(filt(im*im)-mi*mi+.01)
    return np.clip(filt(a)*im+filt(mp-a*mi),0,1)

def disk(r):return np.sum(np.mgrid[-r:r+1,-r:r+1]**2,axis=0)<=r*r

def finish(v):
    lab,n=nd.label(v>=.5,np.ones((3,3),int))
    if not n:return np.zeros(v.shape,bool)
    ar=np.bincount(lab.ravel());ar[0]=0
    return nd.binary_closing(np.pad(nd.binary_fill_holes(lab==ar.argmax()),3),structure=disk(3))[3:-3,3:-3]
