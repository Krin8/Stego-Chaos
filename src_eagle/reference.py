"""Execute selected pinned upstream definitions, avoiding CUDA/plotting imports.

The AST selection changes no selected function body. Copies remain in vendor/.
Medoid chunking is an exact memory-bounded adapter; it changes no objective.
"""
import ast
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src2.utils import sha256, read_json


def selected(filename, names, namespace):
    path = Path(__file__).parent/'vendor'/filename
    provenance = read_json(path.parent/'PROVENANCE.json')
    if sha256(path) != provenance['sha256']['src_eagle/vendor/'+filename]:
        raise ValueError('Pinned EAGLE vendor source changed: '+filename)
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError('Missing reference definitions')
    # super_perm's TorchScript decorator is retained; it is supported on CPU/MPS.
    namespace.setdefault('__name__', __name__)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


_ns = dict(torch=torch, nn=nn, F=F, np=np)
selected('modules.py', ['norm','tensor_correlation','sample','super_perm',
    'ClusterLookup','CorrespondenceLoss','LabelSmoothingCrossEntropy','newLocalGlobalInfoNCE'], _ns)
ClusterLookup = _ns['ClusterLookup']
CorrespondenceLoss = _ns['CorrespondenceLoss']
OriginalObjNCE = _ns['newLocalGlobalInfoNCE']


_original_sample = _ns['sample']


def _device_sample(t, coords):
    if t.device.type != 'mps':
        return _original_sample(t, coords)
    # MPS lacks border padding and grid-sample backward. CPU transfers preserve
    # autograd, so run the unchanged operation on CPU and return to the device.
    return _original_sample(t.cpu(),coords.cpu()).to(t.device)


_ns['sample'] = _device_sample


class ObjectNCE(OriginalObjNCE):
    def compute_centroid(self, features, labels):
        # Upstream 'prototype' and 'medoid' produce the same present-object
        # medoids. Avoid its unused persistent graph-carrying prototype tensor.
        values = []
        for label in torch.unique(labels):
            f = features[labels == label]
            with torch.no_grad():
                totals = torch.cat([torch.cdist(f[j:j+256].float(), f.float()).sum(1)
                                    for j in range(0, len(f), 256)])
                index = totals.argmin()
            values.append(f[index])
        return torch.stack(values)
