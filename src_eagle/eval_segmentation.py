"""Seal EAGLE N2 predictions before opening validation annotations."""
from pathlib import Path
import numpy as np
import torch
from src2.clustering import fields
from src2.preprocessing import load_image,inverse_grid,resize224
from src2.postprocessing import refine
from src2.metrics import counts,scores,aggregate
from .utils import parser,load_config,setup,resolve_path,new_output,write_json,sha256,labels_closed,stamp
from .fit_clusters import load_head
from .backbone import KeyExtractor
from .data import CTImages


def evaluate(cfg,checkpoint,fit_dir,output):
    setup(cfg)
    import json
    fitted=json.loads((fit_dir/'fit.json').read_text())
    if fitted['config']!=cfg or fitted['checkpoint_sha256']!=sha256(checkpoint) or fitted['centers_sha256']!=sha256(fit_dir/'centers.npy'):
        raise ValueError('Fit/checkpoint contract mismatch')
    with labels_closed():
        data=CTImages(cfg);ids=data.indices('val');out=new_output(output)
        if {data.records[i]['sample_id'] for i in ids}&set(fitted['train_ids']):
            raise ValueError('Fit/evaluation sample leakage')
        head=load_head(cfg,checkpoint);extractor=KeyExtractor(cfg,cfg['eagle']['device'])
        centers=np.load(fit_dir/'centers.npy',allow_pickle=False)
        if centers.shape!=(8,cfg['eagle']['dim']):raise ValueError('Invalid EAGLE centers')
        raw=np.lib.format.open_memmap(out/'raw_clusters.npy',mode='w+',dtype=np.uint8,shape=(len(ids),28,28))
        hard=np.lib.format.open_memmap(out/'N2_hard.npy',mode='w+',dtype=np.uint8,shape=(len(ids),512,512))
        final=np.lib.format.open_memmap(out/'N2_refined.npy',mode='w+',dtype=np.uint8,shape=hard.shape)
        selected=fitted['naming']['selected_cluster'];size=cfg['inference']['batch_size']
        with torch.no_grad():
            for start in range(0,len(ids),size):
                rows=ids[start:start+size]
                z=head.embed(extractor(data.batch(rows))).permute(0,2,3,1).cpu().numpy()
                for offset,i in enumerate(rows):
                    j=start+offset;r=data.records[i]
                    assignment,field=fields(z[offset],centers,fitted['temperature'],selected)
                    raw[j]=assignment
                    hard[j]=inverse_grid(assignment,r,mode='nearest',outside=8)==selected if selected is not None else False
                    image=load_image(resolve_path(cfg,r['image']),cfg)
                    final[j]=refine(field,image,r,cfg)
                print(f'Predicted val {start+len(rows)}/{len(ids)}',flush=True)
        for a in (raw,hard,final):a.flush()
        manifest=dict(sealed_at_utc=stamp(),labels_read=False,config=cfg,indices=ids,
            records=[data.records[i] for i in ids],selected_cluster=selected,
            checkpoint_sha256=sha256(checkpoint),fit_sha256=sha256(fit_dir/'fit.json'),
            outputs={p.name:sha256(p) for p in (out/'raw_clusters.npy',out/'N2_hard.npy',out/'N2_refined.npy')})
        write_json(out/'prediction_manifest.json',manifest);extractor.close()
    # Labels are opened only after Stage A's prediction seal exists.
    target=np.load(resolve_path(cfg,cfg['paths']['scoring_masks']),mmap_mode='r',allow_pickle=False)
    result={}
    for name,predictions in [('hard',hard),('refined',final)]:
        result[name]={}
        for scale in (512,224):
            rows=[]
            for j,i in enumerate(ids):
                p,y=predictions[j],target[i]==1
                if scale==224:p,y=resize224(p),resize224(y)
                rows.append(dict(index=i,patient=data.records[i]['patient'],sample_id=data.records[i]['sample_id'],**scores(counts(p,y))))
            result[name][str(scale)]=aggregate(rows)
    write_json(out/'metrics.json',dict(units='fractions',results=result,
        labels_use='validation scoring only after sealed N2 predictions',selected_cluster=selected,
        manifest_sha256=sha256(out/'prediction_manifest.json')))
    print(out/'metrics.json')


def main():
    p=parser(__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--fit-dir',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();evaluate(load_config(a.config),Path(a.checkpoint),Path(a.fit_dir),a.output)


if __name__=='__main__':main()
