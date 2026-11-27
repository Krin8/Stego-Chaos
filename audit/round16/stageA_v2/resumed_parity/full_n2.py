from support import *
import numpy as np,pydicom
from parity_geometry_sample import geometry
from frozen_reuse import REUSED,distances,update_sums
T=time.monotonic();rr=json.loads(frozen('image_records.json').read_text());saved=json.loads(frozen('inductive_s0_naming.json').read_text());ref=np.load(frozen('body_patch_geometry.npy'),mmap_mode='r');xy=np.load(frozen('patch_centres_xy.npy'),mmap_mode='r');cent=np.load(frozen('inductive_s0_centers.npy'));features=np.load(ROOT/'audit/improve/B2_448_features.npy',mmap_mode='r')
inputs={str(ROOT/'audit/improve/B2_448_features.npy'):sha(ROOT/'audit/improve/B2_448_features.npy')};sums=np.zeros((8,4),np.float64);rows=[]
for i,r in enumerate(rr):
 if r['split']!='train':continue
 gate('raw N2 image '+str(i));p=Path(r['dicom']);assert not(p.stat().st_flags&0x40000000)
 inputs[str(p)]=sha(p);ds=pydicom.dcmread(p);hu=ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0));g,centres=geometry(hu,r)
 item={'image_index':i,'patient':r['patient'],'geometry_bitwise_equal':bool(np.array_equal(g,ref[i])),'centres_bitwise_equal':bool(np.array_equal(centres,xy[i])),'max_abs_geometry':float(abs(g-ref[i]).max()),'max_abs_centres':float(abs(centres-xy[i]).max())};rows.append(item)
 if not(item['geometry_bitwise_equal'] and item['centres_bitwise_equal']):
  dump('N2_FULL_PARITY.json',{'pass':False,'rows':rows,'input_sha256':inputs,'labels_opened':0});raise RuntimeError('STOP N2 raw parity failure '+str(i))
 d=distances(features[i],cent);assignment=d.argmin(1)
 for c in range(8):
  use=np.flatnonzero((assignment==c)&(g[:,0]>0));update_sums(sums,c,g[None],0,use)
 if len(rows)%100==0:print('N2',len(rows),round(time.monotonic()-T,1),flush=True)
stats=[]
for c in range(8):
 count=sums[c,0];x,y,h=sums[c,1:]/count
 stats.append(dict(cluster=c,body_patches=int(count),area=float(count/sums[:,0].sum()),centroid_x=float(x),centroid_y=float(y),mean_HU=float(h),candidate=bool(x<.5 and y<.6 and 40<=h<=180)))
candidates=[r for r in stats if r['candidate']];winner=max(candidates,key=lambda r:r['area'])['cluster'] if candidates else None
passed=len(rows)==1869 and stats==saved['N2']['clusters'] and winner==saved['N2']['selected_cluster']
dump('N2_FULL_PARITY.json',{'test':'f','pass':passed,'images':len(rows),'rows':rows,'statistics_bitwise_equal':stats==saved['N2']['clusters'],'stats':stats,'winner':winner,'saved_winner':saved['N2']['selected_cluster'],'source_reuse':REUSED,'input_sha256':inputs,'labels_opened':0,'seconds':time.monotonic()-T,'producer':str(Path(__file__))});dump('N2_READS.json',sorted(READS));print('N2_FULL_PASS',passed,time.monotonic()-T,flush=True)
if not passed:raise RuntimeError('STOP N2 full statistics mismatch')
