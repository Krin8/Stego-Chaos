"""Same native train200 oracle readout, with a train-only label access boundary."""
from common import *
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from src2.metrics import aggregate,scores
from src2.preprocessing import inverse_grid,crop_image
from src_eagle.reference import _ns,CorrespondenceLoss
from types import SimpleNamespace
import common as audit_environment


class TrainTargets:
    def __init__(self,records,meta):
        self.records=records;self.meta=meta;self.values={}
        # Never mmap or hash the complete mixed-split label container. Open only
        # its header, then explicitly seek/read verified training-row byte ranges.
        path=ROOT/'audit/improve/scoring_masks_native.npy'
        audit_environment.ALLOW_TRAIN_CONTAINER=True
        try:self.stream=path.open('rb',buffering=0)
        finally:audit_environment.ALLOW_TRAIN_CONTAINER=False
        version=np.lib.format.read_magic(self.stream)
        assert version==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(self.stream)
        assert shape==(len(records),512,512) and not fortran and dtype==np.dtype('uint8')
        self.offset=self.stream.tell();self.row_bytes=512*512
        self.stream.seek(0);header=self.stream.read(self.offset)
        self.identity=dict(bytes=path.stat().st_size,header_sha256=hashlib.sha256(header).hexdigest(),
            data_offset=self.offset,shape=shape,dtype='uint8',read_scope='Explicit training rows only; no full-file hash or validation pixels read',rows={})
        INPUTS['audit/improve/scoring_masks_native.npy']=self.identity

    def __getitem__(self,i):
        i=int(i)
        if self.records[i]['split']!='train':raise PermissionError('Validation labels closed')
        if i not in self.values:
            assert i<1869 and '/train/labels/' in self.meta[i]['mask']
            begin=self.offset+i*self.row_bytes
            assert begin+self.row_bytes<=self.offset+1869*self.row_bytes
            self.stream.seek(begin);raw=self.stream.read(self.row_bytes)
            assert len(raw)==self.row_bytes
            self.identity['rows'][str(i)]=dict(offset=begin,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),patient=self.records[i]['patient'])
            self.values[i]=np.frombuffer(raw,dtype=np.uint8).reshape(512,512)
            assert self.values[i].shape==(512,512) and np.isin(self.values[i],[0,1]).all()
        return self.values[i]


def context():
    plan=read('audit/eagle_diag/feature_plan.json')
    records=read('audit/naming/image_records.json')
    meta=read('audit/improve/metadata.json')['records']
    for a,b in zip(records,meta):assert a['sample_id']==b['sample_id']
    target=TrainTargets(records,meta)
    ns=reuse('audit/eagle_diag/train_representations.py',['score_grids'])
    ns.update(ids=plan['anchors'],records=records,target=target,inverse_grid=inverse_grid,
              refscore=reuse('audit/scratch/forensics/common.py',['scores'])['scores'],scores=scores,aggregate=aggregate)
    return plan,records,target,ns['score_grids']


def fit_readout(x,seed,score_fn,prefix):
    x=np.ascontiguousarray(x,dtype=np.float32).reshape(200*784,-1)
    km=KMeans(n_clusters=8,random_state=seed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit(x)
    grids=km.labels_.reshape(200,28,28).astype(np.uint8)
    np.save(OUT/(prefix+'_centers.npy'),km.cluster_centers_,allow_pickle=False)
    np.save(OUT/(prefix+'_grids.npy'),grids,allow_pickle=False)
    r=score_fn(grids)
    r.update(kmeans_seed=seed,iterations=km.n_iter_,centers_sha256=sha(OUT/(prefix+'_centers.npy')),
             grids_sha256=sha(OUT/(prefix+'_grids.npy')),usage=(np.bincount(grids.ravel(),minlength=8)/grids.size).tolist())
    r['active_clusters_ge_1pct']=int(sum(v>=.01 for v in r['usage']))
    return r


def code_metrics(arr,plan,records,target,cfg):
    """AUC follows the corrected prior helper/label sampler; liver anchors only."""
    ids=plan['extraction_ids'];lookup={i:j for j,i in enumerate(ids)}
    torch.manual_seed(plan['seed'])
    # Recover affinity from the actual loss using constant codes, as prior diagnostics.
    corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
    original=_ns['tensor_correlation'];capture={}
    def spy(a,b):
        v=original(a,b)
        if not capture:capture['mean']=float(v.mean())
        return v
    patch={}
    for i in set(plan['anchors']+plan['randoms']):
        crop=crop_image(target[i].astype(np.float32),records[i]['box'])
        small=F.interpolate(torch.from_numpy(crop)[None,None],(448,448),mode='nearest')
        patch[i]=(F.avg_pool2d(small,16)[0,0]>.5).numpy()
    def grid(rows):return torch.from_numpy(np.stack([arr[lookup[i]] for i in rows])).reshape(-1,28,28,512).permute(0,3,1,2)
    def labels(rows,coords):
        a=torch.from_numpy(np.stack([patch[i] for i in rows])).float()[:,None]
        return F.grid_sample(a,coords.permute(0,2,1,3),mode='nearest',padding_mode='border',align_corners=True)[:,0].numpy().reshape(len(rows),121).astype(bool)
    data={p:dict(x=[],y=[]) for p in ['intra','random']}
    with torch.no_grad():
        for st in range(0,200,16):
            aa=plan['anchors'][st:st+16];n=len(aa)
            c1=torch.rand(n,11,11,2)*2-1;c2=torch.rand(n,11,11,2)*2-1
            fa=_ns['sample'](grid(aa),c1);la=labels(aa,c1)
            for pool,bb in [('intra',aa),('random',plan['randoms'][st:st+16])]:
                fb=_ns['sample'](grid(bb),c2);lb=labels(bb,c2)
                capture.clear();_ns['tensor_correlation']=spy
                one=torch.ones(n,1,11,11)
                try:loss,_=corr.helper(fa,fb,one,one,True)
                finally:_ns['tensor_correlation']=original
                affinity=abs(capture['mean']-1)-loss/.8
                mask=np.broadcast_to(la[:,:,None],(n,121,121))
                data[pool]['x'].append(affinity.numpy().reshape(n,121,121)[mask])
                data[pool]['y'].append(np.broadcast_to(lb[:,None,:],mask.shape)[mask])
    out={p:float(roc_auc_score(np.concatenate(d['y']),np.concatenate(d['x']))) for p,d in data.items()}
    a=np.stack([arr[lookup[i]] for i in plan['anchors']])
    # Same std / mean-code cosine definitions as src_eagle.train_segmentation.monitor.
    out['code_std']=float(np.std(a,axis=1,ddof=0).mean())
    vectors=a.mean(1);vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
    out['cross_image_cosine']=float((vectors@vectors.T)[~np.eye(200,dtype=bool)].mean())
    return out
