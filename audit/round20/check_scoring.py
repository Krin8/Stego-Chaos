from probes import *
from scipy import ndimage as ndi
reuse(A/'build_cleanup.py',['largest'],globals())
checks={}
p=np.array([[[1,1],[0,0]],[[0,0],[0,0]]],bool);g=np.array([[[1,0],[1,0]],[[0,0],[0,0]]],bool)
checks['known_counts']=counts(p,g)==[1,1,1]
checks['known_iou']=abs(stats(p,g)['iou']-1/3)<1e-15
checks['empty_empty_zero']=met([0,0,0])==dict(iou=0.,dice=0.)
q=np.zeros((5,5,5),bool);q[0,0,0]=q[1,1,1]=q[4,4,4]=True
checks['26_connectivity']=int(largest(q).sum())==2
checks['empty_component']=not largest(np.zeros_like(q)).any()
for kind,box in [('base',[-2,-1,32]),('roi',[20,30,52,70])]:
 grid=np.ones((28,28),np.float32);native=inv(grid,box,kind);checks[kind+'_inverse_range']=bool(native.min()==0 and native.max()==1)
 yy=crop(native,box,kind);checks[kind+'_majority_shape']=F.adaptive_avg_pool2d(torch.from_numpy(yy)[None,None],(28,28)).shape==(1,1,28,28)
dump(A/'SYNTHETIC_CHECKS.json',dict(checks=checks,labels_opened=0,code_hashes={p.name:sha(p) for p in [A/'common.py',A/'probes.py',A/'score_cleanup.py',A/'score_probes.py']}));assert all(checks.values());print(checks)
