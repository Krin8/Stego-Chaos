"""EAGLE reference objective with explicitly documented runtime corrections."""
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from .reference import CorrespondenceLoss, ObjectNCE


@torch.no_grad()
def eigen_cues(image, code, count):
    b,c,h,w = code.shape
    # Preserve the official code's actual color-affinity scaling and CHW->HWC
    # ordering (not its unused paper-only local-RBF variant).
    rgb = F.interpolate(image.float(), (h,w), mode='bilinear', align_corners=False).permute(0,2,3,1)
    pixels = (rgb/255.).reshape(b,-1,3)
    color = torch.exp(-torch.cdist(pixels,pixels).square()/(2*.1**2))
    s = code.detach().float().flatten(2).transpose(1,2)
    sem = (s@s.transpose(1,2)).clamp_min(0)
    sem = sem/sem.amax((1,2),keepdim=True).clamp_min(1e-12)
    color = color/color.amax((1,2),keepdim=True).clamp_min(1e-12)
    adjacency = sem+color
    degree = adjacency.sum(-1).clamp_min(1e-12)
    lap = torch.eye(h*w,device=code.device)[None]-adjacency*degree.rsqrt()[:,:,None]*degree.rsqrt()[:,None,:]
    # eigh is unsupported on MPS; detach/CPU is already the upstream rule.
    _, vec = torch.linalg.eigh(lap.cpu(), UPLO='U')
    vec = vec[:,:,:count].float()
    sign = ((vec>0).float().mean((1,2)) > .5)
    vec[sign] *= -1
    return vec[:,:,1:].transpose(1,2).reshape(b,count-1,h,w).to(code.device)


class EagleObjective:
    def __init__(self, cfg):
        self.p = SimpleNamespace(**cfg['eagle'])
        self.corr = CorrespondenceLoss(self.p)
        self.obj = ObjectNCE(self.p, self.p.eigen_cluster_out)

    def __call__(self, model, images, features, codes, batch):
        f,fp,fa = features; s,sp,sa = codes
        positive,_,negative,_ = self.corr(f,fp,fa,s,sp,sa)
        corr = self.p.pos_inter_weight*positive + self.p.neg_inter_weight*negative.mean()
        # Use the matching partner image and its augmented view, correcting the
        # upstream call which passed the unrelated anchor image to both cues.
        ev = eigen_cues(images[1],sp,self.p.eigen_cluster)
        eva = eigen_cues(images[2],sa,self.p.eigen_cluster)
        el, probs = model.eigen_cluster(ev,1,log_probs=True)
        ela, probsa = model.eigen_cluster_aug(eva,1,log_probs=True)
        kp = fp.flatten(2); ka = fa.flatten(2)
        weights = F.normalize(kp.transpose(1,2)@kp,dim=1)
        weightsa = F.normalize(ka.transpose(1,2)@ka,dim=1)
        zp,za = model.projected(sp),model.projected(sa)
        obj = self.obj(zp,za,probs.argmax(1),weights)
        obja = self.obj(za,zp,probsa.argmax(1),weightsa)
        mix = min(float(batch>self.p.transition_batch),self.p.momentum_limit)
        eigen = (el+ela)/2
        nce = self.p.local_pos_weight*obj+self.p.local_pos_aug_weight*obja
        total = eigen + (1-mix)*self.p.correspondence_weight*corr + mix*nce
        probe,_ = model.cluster_probe(s.detach(),None)
        parts = dict(correspondence=corr,positive=positive,negative=negative.mean(),
                     eigen=eigen,object_nce=nce,cluster_probe=probe,mix=mix)
        return total+probe, parts
