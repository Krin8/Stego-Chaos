"""Fit fold-only K8/N2 and seal held-out P1 predictions; never opens masks."""
from pathlib import Path
import argparse, json, hashlib, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src2.utils import load_config, setup, resolve_path, sha256, write_json, labels_closed
from src2.data import FeatureStore
from src2.modules import load_head
from src2.clustering import embed, fields, load_fit
from src2.preprocessing import load_image, inverse_grid
from src2.postprocessing import refine
from src2.fit_clusters import fit as fit_clusters

p=argparse.ArgumentParser();p.add_argument('--fold',type=int,required=True);a=p.parse_args()
folder=Path(__file__).resolve().parent/f'fold{a.fold}'
assert (folder/'training/complete.json').exists()
cfg=load_config(folder/'train_config.json')
ckpt=resolve_path(cfg,cfg['paths']['checkpoint'])
ckhash=sha256(ckpt);cfg['inference']['checkpoint_sha256']=ckhash
fitdir=folder/'fit';preddir=folder/'predictions'
if fitdir.exists() or preddir.exists():raise FileExistsError('Refusing to overwrite fold artifacts')
setup(cfg)
with labels_closed():
 fit_clusters(cfg,fitdir)
 store=FeatureStore(cfg);ids=store.indices('val')
 if not ids:raise ValueError('Fold has no held-out images')
 model,loaded_sha=load_head(cfg)
 if loaded_sha!=ckhash:raise ValueError('Checkpoint digest changed')
 centers,fmeta=load_fit(fitdir,cfg,ckhash)
 selected=fmeta['naming']['selected_cluster'];temp=fmeta['temperature']
 preddir.mkdir()
 raw=np.lib.format.open_memmap(preddir/'raw_clusters.npy',mode='w+',dtype=np.uint8,shape=(len(ids),28,28))
 hard=np.lib.format.open_memmap(preddir/'N2_hard.npy',mode='w+',dtype=np.uint8,shape=(len(ids),512,512))
 final=np.lib.format.open_memmap(preddir/'N2_refined.npy',mode='w+',dtype=np.uint8,shape=(len(ids),512,512))
 for j,start in enumerate(range(0,len(ids),cfg['inference']['batch_size'])):
  batch=ids[start:start+cfg['inference']['batch_size']]
  codes=embed(model,store.batch(batch))
  for q,i in enumerate(batch):
   r=store.records[i];assignment,field=fields(codes[q],centers,temp,selected)
   raw[start+q]=assignment
   native=inverse_grid(assignment,r,mode='nearest',outside=8)
   hard[start+q]=((native==selected) if selected is not None else np.zeros((512,512),bool)).astype(np.uint8)
   image=load_image(resolve_path(cfg,r['image']),cfg)
   final[start+q]=refine(field,image,r,cfg).astype(np.uint8)
 for arr in (raw,hard,final):arr.flush()
 outputs={x.name:sha256(x) for x in (preddir/'raw_clusters.npy',preddir/'N2_hard.npy',preddir/'N2_refined.npy')}
 manifest=dict(fold=a.fold,train_patients=json.loads((folder/'patients.json').read_text())['train'],test_patients=json.loads((folder/'patients.json').read_text())['test'],indices=ids,sample_ids=[store.records[i]['sample_id'] for i in ids],checkpoint_sha256=ckhash,fit_sha256=sha256(fitdir/'fit.json'),selected_cluster=selected,temperature=temp,threshold=cfg['postprocessing']['threshold'],labels_read=False,outputs=outputs)
 write_json(preddir/'prediction_manifest.json',manifest)
 seal=dict(fold=a.fold,protocol_sha256=sha256(Path(__file__).resolve().parent/'PROTOCOL.md'),checkpoint_sha256=ckhash,fit_sha256=sha256(fitdir/'fit.json'),prediction_manifest_sha256=sha256(preddir/'prediction_manifest.json'),prediction_outputs=outputs,labels_read=False)
 write_json(folder/'STAGE_A_SEAL.json',seal)
 print(json.dumps({'fold':a.fold,'train_images':len(store.indices('train')),'heldout_images':len(ids),'N2_cluster':selected,'threshold':cfg['postprocessing']['threshold'],'checkpoint_sha256':ckhash,'seal_sha256':sha256(folder/'STAGE_A_SEAL.json')},indent=2))
