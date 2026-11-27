"""Train a fresh EAGLE head; no annotation access or validation selection."""
import fcntl
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from src2.correspondence import feature_neighbors
from src2.data import FeatureStore
from src2.train_segmentation import overlap_check
from .utils import (parser,load_config,setup,resolve_path,new_output,write_json,
                    sha256,labels_closed,source_hashes,stamp)
from .backbone import KeyExtractor
from .data import CTImages
from .modules import EagleHead
from .loss import EagleObjective


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


@torch.no_grad()
def monitor(model, keys):
    model.eval()
    z = model.embed(keys)
    std = z.flatten(2).std(2,unbiased=False).mean()
    vectors = torch.nn.functional.normalize(z.mean((2,3)),dim=1)
    cosine = vectors@vectors.T
    mask = ~torch.eye(len(z),dtype=torch.bool,device=z.device)
    _,prob = model.cluster_probe(z,None)
    usage = torch.bincount(prob.argmax(1).flatten().cpu(),minlength=8).float()
    usage /= usage.sum()
    return dict(code_std=float(std.cpu()),cross_image_cosine=float(cosine[mask].mean().cpu()),
                cluster_usage=usage.cpu().tolist(),cluster_entropy=float((-(usage*usage.clamp_min(1e-12).log()).sum()).cpu()))


def optimizer(model,cfg):
    p = cfg['eagle']
    main = list(model.cluster1.parameters())+list(model.cluster2.parameters())+list(model.project.parameters())
    return torch.optim.Adam([
        {'params':main,'lr':p['lr']},
        {'params':model.cluster_probe.parameters(),'lr':p['lr_cluster']},
        {'params':list(model.eigen_cluster.parameters())+list(model.eigen_cluster_aug.parameters()),'lr':p['lr_cluster_eigen']}])


def one_batch(model, extractor, objective, opt, images, batch):
    model.train()
    # no_grad, rather than inference_mode: frozen keys must be saved by conv
    # backward to update the head weights, but never the backbone.
    keys = [extractor(x) for x in images]
    values = [model(x) for x in keys]
    f,s = zip(*values)
    loss,parts = objective(model,[x.to(extractor.device) for x in images],f,s,batch)
    if not torch.isfinite(loss):
        raise RuntimeError('Non-finite EAGLE loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise RuntimeError('Non-finite EAGLE gradient')
    opt.step()
    return float(loss.detach().cpu()),{k:float(v.detach().cpu()) if torch.is_tensor(v) else v for k,v in parts.items()}


def run(cfg,output,benchmark=False):
    setup(cfg)
    device = cfg['eagle']['device']
    if device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Configured MPS device unavailable; no silent device change')
    snapshot = overlap_check()
    before = source_hashes()
    lock = (Path(__file__).parent/'.training.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out = new_output(output)
    write_json(out/'resolved_config.json',cfg)
    (out/'process_snapshot.txt').write_text(snapshot)
    with labels_closed():
        images = CTImages(cfg); ids = images.indices('train')
        cache = FeatureStore(cfg)
        neighbors,meta = feature_neighbors(cache,cfg['eagle']['neighbor_k'])
        np.save(out/'train_neighbors.npy',neighbors,allow_pickle=False)
        write_json(out/'neighbors.json',meta)
        extractor = KeyExtractor(cfg,device)
        model = EagleHead(cfg).to(device)
        criterion = EagleObjective(cfg)
        opt = optimizer(model,cfg)
        rng = np.random.default_rng(cfg['seed'])
        monitor_ids = [next(i for i in ids if images.records[i]['patient']==p)
                       for p in sorted({images.records[i]['patient'] for i in ids},key=int)]
        fixed = extractor(images.batch(monitor_ids))
        write_json(out/'initial.json',monitor(model,fixed))
        total = 10 if benchmark else cfg['eagle']['batches']
        start = time.monotonic(); bad=0
        with (out/'train.jsonl').open('x') as log:
            for batch in range(1,total+1):
                selected = rng.choice(len(ids),cfg['eagle']['batch_size'],replace=False)
                partner = [neighbors[j,rng.integers(cfg['eagle']['neighbor_sample_topk'])] for j in selected]
                anchor_ids = [ids[j] for j in selected]; partner_ids = [ids[j] for j in partner]
                inputs = [images.batch(anchor_ids),images.batch(partner_ids),images.batch(partner_ids,augment=True)]
                loss,parts = one_batch(model,extractor,criterion,opt,inputs,batch)
                row = dict(batch=batch,loss=loss,**parts)
                if batch%cfg['eagle']['monitor_every']==0:
                    values = monitor(model,fixed)
                    healthy=values['code_std']>.01 and values['cross_image_cosine']<.99
                    bad = 0 if healthy else bad+1
                    row.update(**values,healthy=healthy,consecutive_bad_checks=bad)
                log.write(json.dumps(row)+'\n');log.flush()
                print(json.dumps(row),flush=True)
                if batch==10:
                    sync(device)
                    timing = dict(seconds=time.monotonic()-start,batches=10,
                        projected_5000_hours=(time.monotonic()-start)/10*cfg['eagle']['batches']/3600,
                        device=device,includes_online_three_view_backbone=True,labels_read=False)
                    write_json(out/'timing.json',timing)
                    if timing['projected_5000_hours']>cfg['eagle']['benchmark_max_hours']:
                        write_json(out/'STOPPED.json',dict(reason='Projection exceeds declared time limit',**timing))
                        raise RuntimeError('Runtime projection exceeds declared limit; review timing.json')
        if before!=source_hashes():
            raise RuntimeError('Existing STEGO source/config changed during run')
        write_json(out/'stego_unchanged.json',before)
        if not benchmark:
            state=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),config=cfg,
                       batch=total,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                       mps_rng=torch.mps.get_rng_state() if device=='mps' else None,
                       labels_read=False,source_hashes={str(p.relative_to(Path(__file__).parent)):sha256(p)
                       for p in Path(__file__).parent.rglob('*.py') if 'runs' not in p.parts})
            torch.save(state,out/'final.pt')
            write_json(out/'complete.json',dict(batch=total,checkpoint_sha256=sha256(out/'final.pt'),labels_read=False))
        extractor.close()
    lock.close()


def main():
    p=parser(__doc__);p.add_argument('--output');p.add_argument('--benchmark',action='store_true')
    a=p.parse_args();cfg=load_config(a.config)
    output=a.output or resolve_path(cfg,cfg['output']+('_benchmark' if a.benchmark else '_training'))
    run(cfg,output,a.benchmark)


if __name__=='__main__':main()
