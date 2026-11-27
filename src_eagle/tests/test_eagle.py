"""Small CPU verification before the new learner sees any labels."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src_eagle.utils import load_config
from src_eagle.reference import selected,ObjectNCE,OriginalObjNCE
from src_eagle.modules import EagleHead
from src_eagle.loss import EagleObjective,eigen_cues


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(0)
        self.cfg=load_config()

    def test_medoid_matches_upstream_prototype(self):
        cfg=SimpleNamespace(**self.cfg['eagle']);cfg.centroid_mode='prototype'
        old=OriginalObjNCE(cfg,8);new=ObjectNCE(cfg,8)
        x=F.normalize(torch.randn(40,512),dim=1);labels=torch.arange(40)%8
        torch.testing.assert_close(old.compute_centroid(x,labels),new.compute_centroid(x,labels),rtol=0,atol=0)

    def test_eigen_subspace_matches_upstream(self):
        ns=dict(torch=torch,nn=nn,F=F,np=np)
        selected('eigen_modules.py',['get_diagonal','EigenLoss'],ns)
        ref=ns['EigenLoss'](SimpleNamespace(eigen_cluster=4))
        im=torch.randn(2,3,64,64);code=torch.randn(2,8,14,14)
        s=code.flatten(2).transpose(1,2)
        with torch.no_grad():
            expected=ref(im,s,s,None,None)[:,:,1:]
            actual=eigen_cues(im,code,4).flatten(2).transpose(1,2)
        # Eigenvector signs are arbitrary; compare the invariant subspaces.
        torch.testing.assert_close(actual@actual.transpose(1,2),expected@expected.transpose(1,2),atol=5e-4,rtol=5e-3)

    def test_full_objective_backward_and_no_backbone_gradient(self):
        cfg=self.cfg
        cfg['eagle'].update(input_dim=12,dim=8,feature_samples=2,neg_samples=1)
        model=EagleHead(cfg);objective=EagleObjective(cfg)
        keys=[torch.randn(2,12,4,4) for _ in range(3)]
        values=[model(k) for k in keys];features,codes=zip(*values)
        images=[torch.randn(2,3,32,32) for _ in range(3)]
        for batch in (1,201):
            model.zero_grad(set_to_none=True)
            values=[model(k) for k in keys];features,codes=zip(*values)
            loss,parts=objective(model,images,features,codes,batch)
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertIsNotNone(model.cluster1.weight.grad)
            self.assertTrue(torch.isfinite(model.cluster1.weight.grad).all())
            self.assertTrue(all(k.grad is None for k in keys))
            self.assertAlmostEqual(parts['mix'],0. if batch==1 else .9)

    def test_probe_does_not_update_head(self):
        cfg=self.cfg;cfg['eagle'].update(input_dim=12,dim=8)
        model=EagleHead(cfg);_,code=model(torch.randn(2,12,4,4))
        loss,_=model.cluster_probe(code.detach(),None);loss.backward()
        self.assertIsNone(model.cluster1.weight.grad)
        self.assertIsNotNone(model.cluster_probe.clusters.grad)

    def test_metric_fixture(self):
        from src2.metrics import counts,scores
        r=scores(counts(np.array([1,1,0,0]),np.array([1,0,1,0])))
        self.assertAlmostEqual(r['liver_iou'],1/3)
        self.assertAlmostEqual(r['liver_dice'],.5)

    def test_sampling_padding_equivalence(self):
        x=torch.randn(2,8,5,5,requires_grad=True)
        coords=torch.rand(2,3,3,2)*2-1
        coords[0,0,0]=torch.tensor([-1.,1.])
        a=F.grid_sample(x,coords,padding_mode='border',align_corners=True)
        b=F.grid_sample(x,coords,padding_mode='zeros',align_corners=True)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        ga,=torch.autograd.grad(a.sum(),x,retain_graph=True)
        gb,=torch.autograd.grad(b.sum(),x)
        torch.testing.assert_close(ga,gb,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
