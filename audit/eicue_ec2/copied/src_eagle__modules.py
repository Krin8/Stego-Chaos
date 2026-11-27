"""EAGLE nonlinear semantic head and online detached cluster probe."""
import torch
from torch import nn
from torch.nn import functional as F
from .reference import ClusterLookup


class EagleHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        p = cfg['eagle']; d = p['input_dim']; out = p['dim']
        self.dropout = nn.Dropout2d(p['dropout'])
        self.cluster1 = nn.Conv2d(d, out, 1)
        self.cluster2 = nn.Sequential(nn.Conv2d(d, d, 1), nn.ReLU(), nn.Conv2d(d, out, 1))
        self.project = nn.Linear(out, out)
        self.eigen_cluster = ClusterLookup(p['eigen_cluster']-1, p['eigen_cluster_out'])
        self.eigen_cluster_aug = ClusterLookup(p['eigen_cluster']-1, p['eigen_cluster_out'])
        self.cluster_probe = ClusterLookup(out, cfg['clustering']['k'])

    def forward(self, keys):
        s = self.cluster1(self.dropout(keys)) + self.cluster2(self.dropout(keys))
        return self.dropout(keys), s

    def projected(self, s):
        return F.normalize(self.project(s.permute(0,2,3,1).reshape(-1,s.shape[1])), dim=1)

    def embed(self, keys):
        if self.training:
            raise ValueError('Inference requires eval mode')
        return F.normalize(self(keys)[1], dim=1)
