from fast_components import *
import time
R=guard('A');rng=np.random.default_rng(20261011);cases=0;t0=time.monotonic()
for shape in [(16,19),(256,256),(288,288),(320,320)]:
 for density in [0,.02,.1,.5,1]:
  a=rng.random(shape)<density
  for largest in [False,True]:
   for bbox in [[0,0,shape[0]-1,shape[1]-1],[2,3,shape[0]-3,shape[1]-5]]:
    old=p.side_components(a,bbox,largest);new=side_components(a,bbox,largest);assert all(np.array_equal(x,y) for x,y in zip(old,new));cases+=1
# Real, already sealed hard predictions from N1/N2; no labels.
root=OUT/'T1DUAL/original_crop_all';records=read(BASE/'T1DUAL/records.json');timing={'original':0.,'vectorized':0.}
for k in [8,16]:
 for rule in ['N1','N2']:
  packed=np.load(root/f'k{k}_s0/{rule}_hard_packed.npy',mmap_mode='r')
  for i in [0,len(records)//2,len(records)-1]:
   r=records[i];h,w=r['shape'];a=np.unpackbits(packed[i],axis=1).reshape(4,320,320)[:,:h,:w];mask=a[1]|a[2]
   for largest in [False,True]:
    q=time.monotonic();old=p.side_components(mask,r['body_bbox'],largest);timing['original']+=time.monotonic()-q;q=time.monotonic();new=side_components(mask,r['body_bbox'],largest);timing['vectorized']+=time.monotonic()-q;assert all(np.array_equal(x,y) for x,y in zip(old,new));cases+=1
dump(OUT/'fast_components_check.json',dict(timestamp=stamp(),cases=cases,exact_pixel_equality=True,labels_read=False,timing_seconds=timing,seconds=time.monotonic()-t0,reads=sorted(R),script_sha256=sha(OUT/'fast_components.py')));print(cases,timing,flush=True)
