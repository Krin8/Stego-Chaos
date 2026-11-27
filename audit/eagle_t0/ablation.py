"""T0-only masks and loss ablations; original EAGLE source is immutable."""
import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F
from src_eagle.loss import EagleObjective, eigen_cues


def body_mask(images, cfg):
    mu=images.new_tensor(cfg['preprocessing']['mean'])[None,:,None,None]
    sd=images.new_tensor(cfg['preprocessing']['std'])[None,:,None,None]
    unit=(images*sd+mu).mean(1).clamp(0,1).detach().cpu().numpy()
    masks=[]
    for im in unit:
        labels,n=ndi.label(im>.05,structure=np.ones((3,3)))
        if not n: raise ValueError('T-C has no body component; no fallback')
        sizes=np.bincount(labels.ravel());sizes[0]=0
        body=ndi.binary_fill_holes(labels==sizes.argmax())
        patch=body.reshape(28,16,28,16).mean((1,3))>=.5
        if patch.sum()<4: raise ValueError('T-C has fewer than four body nodes')
        masks.append(patch)
    return torch.from_numpy(np.stack(masks)).to(images.device)


@torch.no_grad()
def restricted_eigen(image, code, body, count=4):
    if bool(body.all()): return eigen_cues(image,code,count)
    b,c,h,w=code.shape
    rgb=F.interpolate(image.float(),(h,w),mode='bilinear',align_corners=False).permute(0,2,3,1)
    pixels=(rgb/255.).reshape(b,-1,3)
    features=code.detach().float().flatten(2).transpose(1,2)
    result=code.new_zeros((b,count-1,h*w),dtype=torch.float32)
    for j in range(b):
        keep=body[j].flatten();n=int(keep.sum())
        if n<count: raise ValueError('Insufficient body graph nodes')
        x=features[j,keep];p=pixels[j,keep]
        sem=(x@x.T).clamp_min(0);sem=sem/sem.amax().clamp_min(1e-12)
        color=torch.exp(-torch.cdist(p,p).square()/(2*.1**2));color=color/color.amax().clamp_min(1e-12)
        a=sem+color;degree=a.sum(-1).clamp_min(1e-12)
        lap=torch.eye(n,device=code.device)-a*degree.rsqrt()[:,None]*degree.rsqrt()[None,:]
        _,v=torch.linalg.eigh(lap.cpu(),UPLO='U');v=v[:,:count].float()
        if bool((v>0).float().mean()>.5): v=-v
        result[j,:,keep]=v[:,1:].T.to(code.device)
    return result.reshape(b,count-1,h,w)


def masked_lookup(lookup, ev, body):
    if bool(body.all()):
        loss,logp=lookup(ev,1,log_probs=True)
        return loss,logp.argmax(1)
    # Same ClusterLookup, with only retained vectors participating in its mean.
    x=ev.permute(0,2,3,1)[body].T[None,:,:,None]
    loss,logp=lookup(x,1,log_probs=True)
    assignments=torch.full_like(body,32,dtype=torch.long)
    assignments[body]=logp.argmax(1).flatten()
    return loss,assignments


def masked_nce(obj,z1,z2,cues,keys,body):
    if bool(body.all()):
        k=keys.flatten(2);weights=F.normalize(k.transpose(1,2)@k,dim=1)
        return obj(z1,z2,cues,weights)
    values=[]
    for k,mask in zip(keys,body):
        v=k.flatten(1)[:,mask.flatten()]
        w=F.normalize(v.T@v,dim=0)
        values.append(w.mean(1))
    keep=body.flatten();weights=torch.cat(values)[None,:,None]
    return obj(z1[keep],z2[keep],cues[body][None,:],weights)


class AblationObjective(EagleObjective):
    def __init__(self,cfg,arm):
        super().__init__(cfg);self.cfg=cfg;self.arm=arm
        if arm not in ['T-B','T-A','T-C']: raise ValueError(arm)

    def __call__(self,model,images,features,codes,batch):
        if self.arm=='T-B': return super().__call__(model,images,features,codes,batch)
        f,fp,fa=features;s,sp,sa=codes
        positive,_,negative,_=self.corr(f,fp,fa,s,sp,sa)
        corr=self.p.pos_inter_weight*positive+self.p.neg_inter_weight*negative.mean()
        if self.arm=='T-C':
            mask=body_mask(images[1],self.cfg)
            ev=restricted_eigen(images[1],sp,mask,self.p.eigen_cluster)
            eva=restricted_eigen(images[2],sa,mask,self.p.eigen_cluster)
            el,cues=masked_lookup(model.eigen_cluster,ev,mask)
            ela,cuesa=masked_lookup(model.eigen_cluster_aug,eva,mask)
            zp,za=model.projected(sp),model.projected(sa)
            obj=masked_nce(self.obj,zp,za,cues,fp,mask)
            obja=masked_nce(self.obj,za,zp,cuesa,fa,mask)
            nce=self.p.local_pos_weight*obj+self.p.local_pos_aug_weight*obja
        else:
            ev=eigen_cues(images[1],sp,self.p.eigen_cluster)
            eva=eigen_cues(images[2],sa,self.p.eigen_cluster)
            el,_=model.eigen_cluster(ev,1,log_probs=True)
            ela,_=model.eigen_cluster_aug(eva,1,log_probs=True)
            nce=corr.new_zeros(())
        mix=min(float(batch>self.p.transition_batch),self.p.momentum_limit)
        eigen=(el+ela)/2
        total=eigen+(1-mix)*self.p.correspondence_weight*corr+mix*nce
        probe,_=model.cluster_probe(s.detach(),None)
        parts=dict(correspondence=corr,positive=positive,negative=negative.mean(),eigen=eigen,object_nce=nce,cluster_probe=probe,mix=mix)
        if self.arm=='T-C': parts['body_fraction']=mask.float().mean()
        return total+probe,parts
