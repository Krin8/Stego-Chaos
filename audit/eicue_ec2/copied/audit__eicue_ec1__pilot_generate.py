"""Generate the predeclared image-only cues from resident train rows, then seal."""
import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from src_eagle.reference import ClusterLookup

def path(name):
    p = ROOT / name
    if getattr(p.stat(), 'st_flags', 0) & 0x40000000:
        raise FileNotFoundError(f'Offline-only diagnostic: input not resident: {p}')
    return p

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(name):
    return json.loads(path(name).read_text())

def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def partition(x, classes=8):
    return KMeans(n_clusters=classes, n_init=3, max_iter=100, tol=1e-4,
                  algorithm='lloyd', random_state=0).fit_predict(np.ascontiguousarray(x))

def basis_test():
    weight = torch.load(path('audit/eagle_t0/part1_seed0/batch0000.pt'), weights_only=True,
                        map_location='cpu')['state_dict']['eigen_cluster.clusters']
    probe = ClusterLookup(3,32).eval()
    probe.load_state_dict({'clusters':weight})
    def online(x):
        t = torch.tensor(x.reshape(28,28,3),dtype=torch.float32).permute(2,0,1)[None]
        with torch.no_grad():
            return probe(t,1,log_probs=True)[1].argmax(1).flatten().numpy()
    rows = []
    with np.load(path('audit/eagle_gate0/eigenvectors_fixed.npz')) as file:
        for name in sorted(k for k in file if k.endswith('_V0')):
            x = file[name].reshape(784,3)
            control = online(x)
            local = partition(x,32)
            for col in range(3):
                flipped = x.copy()
                flipped[:,col] *= -1
                rows.append(dict(embedding=name,axis=col,
                                 online_ari=adjusted_rand_score(control,online(flipped)),
                                 per_image_ari=adjusted_rand_score(local,partition(flipped,32))))
    return rows

def graph_cues(x, color):
    cos = np.clip(x @ x.T,-1,1)
    dense = np.maximum(cos,0)
    dense /= dense.max()
    d2 = np.maximum(2.0 - 2.0*cos,0.0)
    np.fill_diagonal(d2,np.inf)
    # Stable ties follow patch order.
    idx = np.argsort(d2,axis=1,kind='stable')[:,:28]
    radius_sq = np.take_along_axis(d2,idx[:,-1:],axis=1).flatten()
    sem = np.zeros_like(cos)
    i = np.arange(len(x))[:,None]
    denom = np.maximum(np.sqrt(radius_sq[:,None]*radius_sq[idx]),1e-12)
    sem[i,idx] = np.exp(-d2[i,idx]/denom)
    sparse = np.maximum(sem,sem.T)
    np.fill_diagonal(sparse,1.0)
    for graph in (dense,sparse):
        w = graph.astype(np.float64) + color
        inv = 1/np.sqrt(w.sum(1))
        lap = np.eye(len(w))-inv[:,None]*w*inv[None,:]
        _, vec = eigh(lap, subset_by_index=[0,8],check_finite=False, driver='evr')
        yield partition(vec[:,1:])

def main():
    if (OUT/'stage_a_seal.json').exists():
        raise RuntimeError('Existing seal')
    torch.set_num_threads(1)
    plan=read('audit/eagle_diag/feature_plan.json')
    anchors=plan['anchors']
    records=read('audit/naming/image_records.json')
    assert len(set(anchors))==200 and all(records[i]['split']=='train' for i in anchors)
    extraction={v:i for i,v in enumerate(plan['extraction_ids'])}
    tokens=np.load(path('audit/improve/B2_448_features.npy'),mmap_mode='r')
    images=np.load(path('audit/eagle_diag/sample_images.npy'),mmap_mode='r')
    prep=read('src_eagle/configs/ct_seed0_full.json')['preprocessing']
    sigma=read('audit/eagle_gate0/calibration.json')['sigma_rgb']
    y,x=np.indices((28,28))
    adjacent=(x.ravel()[:,None]-x.ravel())**2+(y.ravel()[:,None]-y.ravel())**2 <= 1
    results={name:[] for name in ('direct','dense','sparse')}
    descriptors={name:[] for name in results}
    digests=[]
    basis=basis_test()
    (OUT/'basis.json').write_text(json.dumps(basis,indent=2))
    for j,i in enumerate(anchors):
        raw=tokens[i]
        img=images[extraction[i]]
        digests.append([i,hashlib.sha256(raw).hexdigest(),hashlib.sha256(img).hexdigest()])
        f=norm(raw)
        small=F.interpolate(torch.from_numpy(np.array(img))[None],(28,28),mode='bilinear',align_corners=False)
        rgb=small[0].numpy().transpose(1,2,0).reshape(784,3)*np.array(prep['std'])+np.array(prep['mean'])
        color=np.zeros((784,784),dtype=np.float64)
        a,b=np.where(adjacent)
        color[a,b]=np.exp(-np.sum((rgb[a]-rgb[b])**2,axis=1)/(2*sigma**2))
        for name,g in zip(results,(partition(f),*graph_cues(f,color))):
            results[name].append(g.reshape(28,28).astype(np.uint8))
            descriptors[name].extend(norm(f[g==c].mean(0)) for c in range(8))
        if (j+1)%25==0:print('Generated',j+1,flush=True)
    groups={}
    for name in results:
        g=np.asarray(results[name])
        mapping=partition(np.stack(descriptors[name])).reshape(len(g),8)
        groups[name]=mapping[np.arange(len(g))[:,None,None],g].astype(np.uint8)
    reference=np.load(path('audit/eagle_fix/baseline_seed0_grids.npy'))
    results['frozen_ref']=groups['frozen_ref']=reference
    np.savez_compressed(OUT/'cues.npz',**results)
    np.savez_compressed(OUT/'groups.npz',**groups)
    (OUT/'input_rows.json').write_text(json.dumps(digests))
    names=['cues.npz','groups.npz','basis.json','PROTOCOL.md','generate.py','input_rows.json']
    seal=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels_opened=0,
              anchors=anchors,outputs={n:sha(OUT/n) for n in names})
    (OUT/'stage_a_seal.tmp').write_text(json.dumps(seal,indent=2))
    (OUT/'stage_a_seal.tmp').rename(OUT/'stage_a_seal.json')
    print('SEALED',sha(OUT/'stage_a_seal.json'),flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        main()
