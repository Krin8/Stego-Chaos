"""Apply the fixed patch-prompt naming rule to the optimized P1 model."""
import json
import sys
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from audit.round26_prompt_clusters import evaluate as prompt
from src2.clustering import distances, embed, load_fit
from src2.modules import load_head
from src2.postprocessing import refine
from src2.preprocessing import inverse_grid
from src2.utils import load_config

read, write, check = prompt.read, prompt.write, prompt.check
scratch = prompt.S
features = scratch / 'round16_v2/features_third'
manifest = read(features.parent/'stageA/stageA_manifest.json')['feature_outputs_sha256']
cfg = load_config(ROOT/'src2/configs/pipeline.yaml')
head, head_hash = load_head(cfg)
centers, fit = load_fit(ROOT/'audit/p1_hungarian/p1_fit', cfg, head_hash)
methods = ['hard', 'p1_refined', 'blend', 'blend_3d']
pred_dir = OUT/'predictions'
pred_dir.mkdir(exist_ok=True)

def name_clusters(assignments, probabilities, k):
    """Return a word and its mean probability in each occupied cluster."""
    totals = np.zeros((k, probabilities.shape[1]), np.float64)
    np.add.at(totals, assignments, probabilities)
    counts = np.bincount(assignments, minlength=k)
    means = totals / np.maximum(counts, 1)[:, None]
    return means.argmax(axis=1), means, counts

def largest_volume(packed):
    mask = np.unpackbits(packed, axis=-1)
    boxes = ndimage.find_objects(mask, max_label=1)
    if not boxes or boxes[0] is None:
        return packed
    box = boxes[0]
    groups, _ = ndimage.label(mask[box], np.ones((3,3,3), bool))
    counts = np.bincount(groups.ravel())
    counts[0] = 0
    mask[box] = groups == counts.argmax()
    return np.packbits(mask, axis=-1)

@torch.inference_mode()
def predict(case):
    if shutil.disk_usage(OUT).free < 15 * 2**30:
        raise RuntimeError('Scratch space below 15 GiB')
    receipt = prompt.D/'receipts'/f'{case}.json'
    check(receipt, prompt.dm['receipts'][receipt.name])
    meta = read(receipt)
    key = f'whole/{case}.npy'
    check(prompt.V/key, prompt.vm['files'][key])
    check(prompt.D/key, meta['files'][key])
    base = features/f'{case}.npy'
    check(base, manifest[str(base)])
    bmeta = read(base.with_suffix('.json'))
    assert bmeta['boxes'] == meta['whole_boxes'] and bmeta['z_indices'] == meta['z_indices']
    tokens = np.load(base, mmap_mode='r')
    v12 = np.load(prompt.V/key, mmap_mode='r')
    shifted = np.load(prompt.D/key, mmap_mode='r')[0]
    window = np.load(scratch/'round24/windowed_everythird'/f'{case}.npy', mmap_mode='r')
    assert len(tokens) == len(v12) == len(shifted) == len(window) == len(meta['z_indices'])
    setting = prompt.selected[prompt.cases[case]]['selected']['D1-shift']['organs']['spleen']
    assert setting['scale'] == 0.5 and meta['channels'] == ['liver','spleen']
    masks = np.zeros((4,len(tokens),512,64), np.uint8)
    names = []
    for z, box in enumerate(bmeta['boxes']):
        x = tokens[z].astype(np.float32)
        assert np.allclose(np.linalg.norm(x,axis=-1),1,atol=.001)
        codes = embed(head,torch.from_numpy(x.reshape(1,28,28,768)).permute(0,3,1,2).contiguous())
        dist = distances(codes, centers)
        ids = dist.argmin(1)
        word_features = F.normalize(F.linear(torch.from_numpy(v12[z].astype(np.float32)),prompt.proj), dim=-1)
        prob = ((word_features @ prompt.text.T) * (prompt.dm['clip_logit_scale']*.5)).softmax(-1).numpy()
        direct = shifted[z,:,:,1]
        assert np.max(abs(prob[:,1]-direct[::2,::2].ravel())) < 1e-4
        words, means, counts = name_clusters(ids, prob, len(centers))
        spleen = (words==1) & (counts>0)
        names.append(np.flatnonzero(spleen).tolist())
        image = window[z].astype(np.float32)/65535
        rec = dict(box=box, shape=[512,512])
        if spleen.any():
            hard = inverse_grid(spleen[ids].reshape(28,28), rec, mode='nearest')
            weights = np.exp(-(dist-dist.min(1,keepdims=True))/fit['temperature'])
            soft = weights[:,spleen].sum(1)/weights.sum(1)
            masks[0,z] = np.packbits(hard!=0, axis=-1)
            masks[1,z] = np.packbits(refine(soft.reshape(28,28),image,rec,cfg),axis=-1)
        cluster_score = (means[:,1]*spleen)[ids].astype(np.float32).reshape(28,28)
        blend = .8*direct + .2*cluster_score.repeat(2,0).repeat(2,1)
        guided = prompt.rendering.field(blend,image,box,'whole',True)
        if guided.max() >= setting['threshold']:
            masks[2,z] = np.packbits(prompt.rendering.post_guided(guided,setting['threshold']),axis=-1)
    masks[3] = largest_volume(masks[2])
    path = pred_dir/f'{case}.npz'
    np.savez_compressed(path, masks=masks)
    return case, dict(sha256=prompt.sha(path), z=meta['z_indices'], spleen_cluster_ids=names)

def score():
    seal = read(OUT/'seal.json')
    rows = []
    for case, rec in seal['cases'].items():
        path = pred_dir/f'{case}.npz'
        check(path,rec['sha256'])
        target = scratch/'round18/stageB/targets'/f'{case}.npz'
        gtmeta = read(target.with_suffix('.json'))
        assert gtmeta['case']==case and gtmeta['z_indices']==rec['z'] and case in prompt.cases
        with (OUT/'label_reads.jsonl').open('a') as f:
            print(json.dumps(dict(case=case,path=str(target),purpose='DEV scoring and cache integrity')),file=f)
        check(target,gtmeta['cache_sha256'])
        with np.load(target) as gt, np.load(path) as pred:
            y = gt['bits'][1]
            for method, m in zip(methods,pred['masks']):
                tp = int(np.bitwise_count(m & y).sum())
                union = int(np.bitwise_count(m | y).sum())
                rows.append(dict(case=case,method=method,tp=tp,union=union,iou=100*tp/union if union else 100.))
    write(OUT/'per_case.json',rows)
    results = {name: float(np.mean([r['iou'] for r in rows if r['method']==name])) for name in methods}
    write(OUT/'results.json',results)
    return results

if __name__=='__main__':
    prompt.initialize()
    with ThreadPoolExecutor(3) as pool:
        records = dict(pool.map(predict,sorted(prompt.cases)))
    write(OUT/'seal.json',dict(cases=records,checkpoint_sha256=head_hash,centers_sha256=fit['centers_sha256'],
                              code_sha256=prompt.sha(Path(__file__)),declaration_sha256=prompt.sha(OUT/'DECLARED.md')))
    print(score(),flush=True)
