"""Instrument the real EAGLE correspondence forward: blurred positive and permuted negatives."""
from common import *
from types import SimpleNamespace
from src_eagle.utils import load_config
from src_eagle.modules import EagleHead
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages
from src_eagle.reference import CorrespondenceLoss,_ns
from sklearn.metrics import roc_auc_score,average_precision_score
from src2.preprocessing import crop_image

seed=20261031;torch.manual_seed(seed)
plan=read(OUT/'feature_plan.json');anchors=plan['anchors'];partners=plan['partners'];lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json');data=CTImages(cfg)
keys=array(OUT/'sample_keys.npy');images=array(OUT/'sample_images.npy')
labfile=np.load(track(OUT/'train_patch_labels.npz'));labels={int(i):v for i,v in zip(labfile['ids'],labfile['labels'])}
model=EagleHead(cfg).eval().requires_grad_(False)
model.load_state_dict(torch.load(track('src_eagle/runs/ct_seed0_training/final.pt'),map_location='cpu',weights_only=True)['state_dict'])
extractor=KeyExtractor(cfg,'cpu');criterion=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
sample0=_ns['sample'];helper0=criterion.helper;corr0=_ns['tensor_correlation'];ctx={};collected={'positive':[],'negative':[]}
def feature_batch(ids):return torch.from_numpy(np.stack([keys[lookup[i]] for i in ids])).reshape(-1,28,28,2304).permute(0,3,1,2)
def label_sample(ids,coords):
    a=torch.from_numpy(np.stack([labels[i] for i in ids])).float().reshape(-1,1,28,28)
    return F.grid_sample(a,coords.permute(0,2,1,3),mode='nearest',padding_mode='border',align_corners=True)[:,0].numpy().reshape(len(ids),121).astype(np.uint8)
def spy_sample(t,coords):
    out=sample0(t,coords)
    if t.shape[1]==2304:
        ctx['coords'].append(coords.clone())
    return out
perm0=_ns['super_perm']
def spy_perm(n,device):
    p=perm0(n,device);ctx['perms'].append(p.cpu().numpy());return p
def capture(f1,f2,c1,c2,POS):
    actual,cd=helper0(f1,f2,c1,c2,POS)
    # Recover the exact helper-centered affinity with unit codes; no formula reimplementation.
    one=torch.ones(len(f1),1,11,11);ones_loss,_=helper0(f1,f2,one,one,True)
    rawmean=float(corr0(F.normalize(f1,dim=1),F.normalize(f2,dim=1)).mean())
    fd=abs(rawmean-1)-ones_loss/.8
    shift=abs(float(fd.mean()-cd.mean())) if POS else float((fd.mean()+cd.mean())*3.5)
    if POS:
        a=b=ctx['partners'];ca=ctx['coords'][2];cb=ctx['coords'][1];pool='positive'
    else:
        a=ctx['anchors'];b=[a[int(j)] for j in ctx['perms'][-1]];ca=ctx['coords'][0];cb=ctx['coords'][1];pool='negative'
    la=label_sample(a,ca);lb=label_sample(b,cb);cat=(2*la[:,:,None]+lb[:,None,:]).reshape(-1)
    collected[pool].append((fd.numpy().reshape(-1),cat,(fd>shift).numpy().reshape(-1),shift,float(actual.mean())))
    return actual,cd
_ns['sample']=spy_sample;_ns['super_perm']=spy_perm;criterion.helper=capture
with torch.no_grad():
    for st in range(0,200,16):
        aa=anchors[st:st+16];bb=partners[st:st+16]
        torch.manual_seed(seed+st)
        aug=data.batch(bb,augment=True);fa=extractor(aug)
        features=[feature_batch(aa),feature_batch(bb),fa];code=[model(f)[1] for f in features]
        ctx.clear();ctx.update(coords=[],perms=[],anchors=aa,partners=bb)
        criterion(*features,*code)
        print('actual corr',st+len(aa),flush=True)
_ns['sample']=sample0;_ns['super_perm']=perm0;criterion.helper=helper0;extractor.close()
out={}
for name,rr in collected.items():
    x=np.concatenate([v[0] for v in rr]);cat=np.concatenate([v[1] for v in rr]);at=np.concatenate([v[2] for v in rr]);liver=cat>=2
    def purity(m):
        c=np.bincount(cat[m],minlength=4);return dict(counts_BB_BL_LB_LL=c.tolist(),same_label=float((c[0]+c[3])/max(1,c.sum())),
            liver_target_share=float(c[3]/max(1,c[2]+c[3])),liver_liver=float(c[3]/max(1,c.sum())),mixed=float((c[1]+c[2])/max(1,c.sum())))
    out[name]=dict(pairs=len(x),auc=float(roc_auc_score(cat[liver]==3,x[liver])),average_precision=float(average_precision_score(cat[liver]==3,x[liver])),
        attraction=float(at.mean()),attracted=purity(at),random_baseline=purity(np.ones(len(x),bool)),
        batch_shift_min=float(min(v[3] for v in rr)),batch_shift_max=float(max(v[3] for v in rr)),mean_shift=float(np.mean([v[3] for v in rr])),
        mean_loss=float(np.mean([v[4] for v in rr])),affinity_range=[float(x.min()),float(x.max())])
dump('actual_correspondence_results.json',dict(producer='actual_correspondence.py',labels='Train16 diagnostic only; masks never passed to model or loss.',
    dropout=False,state_batch=5000,images=200,positive='same partner versus its photometric augmentation',negative='five actual super_perm batches',results=out))
