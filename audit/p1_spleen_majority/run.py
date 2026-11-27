"""Evaluate per-image P1 cluster majority voting from sealed prompt masks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import shutil
import json
import torch
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from audit.p1_spleen_prompt import run as p1

p = p1.prompt
r26 = p.O
source = p.read(r26/'MANIFEST.json')
for name in ['predictions_seal.json','cleanup_seal.json','per_case.json']:
    p.check(r26/name, source[name])
raw_seal = p.read(r26/'predictions_seal.json')
clean_seal = p.read(r26/'cleanup_seal.json')
patch_numbers = np.arange(784, dtype=np.float32).reshape(28,28)
methods = ['direct','vote','direct_3d','vote_3d']

def majority(native, clusters, mask):
    cells = native[native >= 0]
    areas = np.bincount(cells, minlength=784)
    positives = np.bincount(native[(native >= 0) & mask], minlength=784)
    visible = areas > 0
    yes = positives*2 > areas
    eligible = np.bincount(clusters[visible], minlength=8)
    yes_counts = np.bincount(clusters[yes], minlength=8)
    winners = 2*yes_counts > eligible
    result = np.zeros_like(mask, dtype=bool)
    result[native >= 0] = winners[clusters[cells]]
    return result, int(winners.sum())

@torch.inference_mode()
def predict(case):
    if shutil.disk_usage(OUT).free < 15*2**30:
        raise RuntimeError('Space floor')
    direct_file = p.out/f'{case}.npz'
    p.check(direct_file,raw_seal[case])
    with np.load(direct_file) as stored:
        direct = np.unpackbits(stored['bits'][0,1], axis=-1).astype(bool)
    base = p1.features/f'{case}.npy'
    p.check(base,p1.manifest[str(base)])
    bmeta = p.read(base.with_suffix('.json'))
    meta = p.read(direct_file.with_suffix('.json'))
    receipt = p.D/'receipts'/f'{case}.json'
    p.check(receipt,p.dm['receipts'][receipt.name])
    dense_meta = p.read(receipt)
    assert bmeta['z_indices']==meta['z']==dense_meta['z_indices']
    assert bmeta['boxes']==dense_meta['whole_boxes']
    tokens = np.load(base,mmap_mode='r')
    assert len(tokens)==len(direct)==len(meta['z'])
    voted = np.zeros((len(tokens),512,64),np.uint8)
    wins = []
    for z,box in enumerate(bmeta['boxes']):
        if not direct[z].any():
            wins.append(0)
            continue
        x = torch.from_numpy(tokens[z].astype('float32')).reshape(1,28,28,768).permute(0,3,1,2).contiguous()
        codes = p1.embed(p1.head,x)
        ids = p1.distances(codes,p1.centers).argmin(1)
        native = p1.inverse_grid(patch_numbers,dict(box=box,shape=[512,512]),mode='nearest',outside=-1).astype(np.int32)
        mask, count = majority(native,ids,direct[z])
        wins.append(count)
        voted[z] = np.packbits(mask,axis=-1)
    path = OUT/'predictions'/f'{case}.npz'
    np.savez_compressed(path,vote=voted,vote_3d=p1.largest_volume(voted))
    return case, dict(hash=p.sha(path),z=meta['z'],winning_clusters=wins,
                      direct_positive_slices=int(direct.any(axis=(1,2)).sum()))

def score():
    records = p.read(OUT/'seal.json')['cases']
    old = {(r['case'],r['arm']):r for r in p.read(r26/'per_case.json') if r['organ']=='spleen'}
    rows = []
    for case,info in sorted(records.items()):
        path = OUT/'predictions'/f'{case}.npz'
        p.check(path,info['hash'])
        baseline = p.out/f'{case}.npz'
        clean = p.out/f'{case}_3d.npz'
        p.check(baseline,raw_seal[case])
        p.check(clean,clean_seal[case])
        target = p.S/'round18/stageB/targets'/f'{case}.npz'
        gtmeta = p.read(target.with_suffix('.json'))
        assert gtmeta['z_indices']==info['z'] and case==gtmeta['case'] and case in p.cases
        with (OUT/'label_reads.jsonl').open('a') as log:
            print(json.dumps(dict(case=case,path=str(target),purpose='DEV scoring and cache integrity')),file=log)
        p.check(target,gtmeta['cache_sha256'])
        with np.load(target) as gt, np.load(path) as predictions, np.load(baseline) as base, np.load(clean) as cleaned:
            y = gt['bits'][1]
            full = dict(direct=base['bits'][0,1],direct_3d=cleaned['bits'][0,1],**predictions)
            for key in methods:
                mask = full[key]
                assert mask.shape==y.shape
                tp = int(np.bitwise_count(y & mask).sum())
                fp = int(np.bitwise_count(~y & mask).sum())
                fn = int(np.bitwise_count(y & ~mask).sum())
                if key.startswith('direct'):
                    assert [tp,fp,fn]==[old[case,key][i] for i in ('tp','fp','fn')]
                rows.append(dict(case=case,method=key,tp=tp,fp=fp,fn=fn,iou=100*tp/(tp+fp+fn) if tp+fp+fn else 100.))
    p.write(OUT/'per_case.json',rows)
    boot = np.random.default_rng(20261124).integers(0,len(records),(10000,len(records)))
    vals = {k:np.array([r['iou'] for r in rows if r['method']==k]) for k in methods}
    summary = {k:float(v.mean()) for k,v in vals.items()}
    for v,b in [('vote','direct'),('vote_3d','direct_3d')]:
        delta = vals[v]-vals[b]
        summary[v+'_paired'] = dict(delta=delta.mean(),ci=np.quantile(delta[boot].mean(1),[.005,.995]).tolist(),
                                     improved=int((delta>0).sum()),unchanged=int((delta==0).sum()))
    summary['input_positive_slices'] = sum(x['direct_positive_slices'] for x in records.values())
    summary['voted_positive_slices'] = sum(sum(w>0 for w in x['winning_clusters']) for x in records.values())
    summary['slices'] = sum(len(x['z']) for x in records.values())
    p.write(OUT/'results.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    # Cell 0 has an exact tie. Cluster 0 also ties in number of yes/no patches.
    test_ids = np.zeros(784,dtype=int)
    sample = np.array([0,0,1,1,-1])
    assert not majority(sample,test_ids,np.array([1,0,1,1,1],bool))[0].any()
    assert majority(sample,test_ids,np.ones(5,bool))[0].tolist()==[True,True,True,True,False]
    assert set(raw_seal)==set(clean_seal)==set(p.cases) and len(p.cases)==128
    with ThreadPoolExecutor(3) as pool:
        recs = dict(pool.map(predict,sorted(p.cases)))
    p.write(OUT/'seal.json',dict(cases=recs,checkpoint=p1.head_hash,centers=p1.fit['centers_sha256'],
                                  declaration=p.sha(OUT/'DECLARED.md'),runner=p.sha(Path(__file__))))
    score()
