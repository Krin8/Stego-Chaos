"""Train-patient-only K=8 fit and N2 naming of final EAGLE semantic codes."""
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from src2.clustering import distances
from src2.naming import accumulate,select
from src2.preprocessing import read_hu
from .utils import parser,load_config,setup,resolve_path,new_output,write_json,sha256,labels_closed
from .backbone import KeyExtractor
from .modules import EagleHead
from .data import CTImages


def load_head(cfg,checkpoint):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['config']!=cfg or state['batch']!=cfg['eagle']['batches'] or state.get('labels_read') is not False:
        raise ValueError('Checkpoint contract/budget/label ledger mismatch')
    model=EagleHead(cfg).eval().requires_grad_(False)
    model.load_state_dict(state['state_dict'],strict=True)
    return model.to(cfg['eagle']['device'])


def fit(cfg,checkpoint,output):
    setup(cfg)
    with labels_closed():
        data=CTImages(cfg);ids=data.indices('train');out=new_output(output)
        head=load_head(cfg,checkpoint);extractor=KeyExtractor(cfg,cfg['eagle']['device'])
        dim=cfg['eagle']['dim'];size=cfg['inference']['batch_size']
        codes=np.lib.format.open_memmap(out/'train_codes.npy',mode='w+',dtype=np.float32,shape=(len(ids)*784,dim))
        with torch.no_grad():
            for start in range(0,len(ids),size):
                rows=ids[start:start+size]
                z=head.embed(extractor(data.batch(rows))).permute(0,2,3,1).cpu().numpy()
                codes[start*784:(start+len(rows))*784]=z.reshape(-1,dim)
                print(f'Encoded train {start+len(rows)}/{len(ids)}',flush=True)
        codes.flush();p=cfg['clustering']
        km=KMeans(n_clusters=8,random_state=cfg['seed'],n_init=p['n_init'],max_iter=p['max_iter'],tol=p['tol'],algorithm=p['algorithm']).fit(codes)
        np.save(out/'centers.npy',km.cluster_centers_,allow_pickle=False)
        # Bound temporary memory; same full-population median-gap temperature.
        gaps=np.empty(len(codes),np.float32);sums=np.zeros((8,4),np.float64)
        for j,i in enumerate(ids):
            d=distances(codes[j*784:(j+1)*784],km.cluster_centers_)
            two=np.partition(d,1,axis=1)[:,:2]
            gaps[j*784:(j+1)*784]=two[:,1]-two[:,0]
            accumulate(sums,read_hu(resolve_path(cfg,data.records[i]['dicom'])),data.records[i],d.argmin(1),cfg)
        meta=dict(config=cfg,checkpoint_sha256=sha256(checkpoint),centers_sha256=sha256(out/'centers.npy'),
                  temperature=max(float(np.median(gaps)/np.log(4)),1e-6),naming=select(sums,cfg),
                  train_samples=len(ids),train_ids=[data.records[i]['sample_id'] for i in ids],labels_read=False,
                  inference='full two-branch key head; L2-normalized; no optimized P1 branch shortcut')
        write_json(out/'fit.json',meta);extractor.close()


def main():
    p=parser(__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();fit(load_config(a.config),Path(a.checkpoint),a.output)


if __name__=='__main__':main()
