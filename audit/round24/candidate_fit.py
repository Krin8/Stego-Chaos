"""Round24 image-only snapshot sample fitting. Outputs to ~/stego_scratch/round24."""
import os,sys,json,time,hashlib,shutil,math,argparse,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; AUD=ROOT/'audit/round24'; SCR=Path.home()/'stego_scratch/round24'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR))
sys.path.insert(0,str(AUD))
import train as base
import numpy as np, torch
from torch.nn import functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

SNAPS=(0,100,200,300,500,1000); KS=(16,32,48); N=1_000_000
SEAL=AUD/'RUN24_TRAINING_SEAL.json'; SEAL_SHA='79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d'
DECLS={'DECLARED.md':'c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037','DECLARED_AMENDMENT_1.md':'c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b','DECLARED_ADDENDUM_2.md':'571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142','DECLARED_ADDENDUM_3.md':'590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a'}
SCR_OUT=SCR/'candidate_fits'; AUD_OUT=AUD/'candidate_fits'
torch.set_num_threads(2); torch.set_grad_enabled(False)

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def free():return shutil.disk_usage(SCR).free/2**30
def gate(unit):
 v=free()
 with (AUD/'RUN24_FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps({'unit':'candidate fit: '+unit,'free_GiB':v,'time':time.time()})+'\n')
 if v<15:raise RuntimeError(f'STOP: scratch free space {v:.3f} GiB < 15 GiB before {unit}')
 elapsed=(time.time()-json.loads((SCR/'round24_session.json').read_text())['start_epoch'])/3600
 if elapsed>=24:raise RuntimeError('STOP: Round24 24-hour cap reached')
 return v
def atomic_json(path,obj):
 path=Path(path);gate('write '+str(path));path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(tmp,path)
def contract():
 assert sha(SEAL)==SEAL_SHA
 seal=json.loads(SEAL.read_text())
 for name,h in DECLS.items():assert sha(AUD/name)==h,(name,sha(AUD/name),h)
 assert seal['labels_opened']==0 and len(seal['training_units'])==60
 for u in seal['training_units']:
  assert sha(u['checkpoint'])==u['checkpoint_sha256']
  assert sha(u['sidecar'])==u['sidecar_sha256']
 return seal
def unit_samples(arm,fold):
 traincases=sorted(set(base.DEV)-set(base.folds[str(fold)]));feature_root=base.B if arm=='W' else base.R
 sizes=[];eligible=[];off=0
 for case in traincases:
  body=np.load(feature_root/f'{case}_body.npy',mmap_mode='r',allow_pickle=False);n=body.size
  ids=np.flatnonzero(body.reshape(-1)).astype(np.int64)+off
  sizes.append((case,n,off));eligible.append(ids);off+=n
 allids=np.concatenate(eligible)
 if len(allids)<N:raise RuntimeError(f'fold {fold}/{arm}: only {len(allids)} body patches')
 seed=20261111+1000*int(fold)
 if arm=='W':
  saved=np.load(Path.home()/f'stego_scratch/round16_v2/stageA/fits/fold_{fold}/sample_flat_patch_ids.npy',allow_pickle=False)
  # The frozen W sample order/seed is the controlling reference.
  chosen=np.sort(saved.astype(np.int64))
 else:chosen=np.sort(np.random.Generator(np.random.PCG64(seed)).choice(allids,size=N,replace=False))
 if len(chosen)!=N:raise RuntimeError('invalid body-patch sample length')
 ix=np.searchsorted(allids,chosen)
 if np.any(ix>=len(allids)) or not np.array_equal(allids[ix],chosen):raise RuntimeError('saved sample contains non-body patches')
 out=SCR_OUT/f'fold_{fold}'/arm
 out.mkdir(parents=True,exist_ok=True)
 ids_path=out/'sample_flat_patch_ids.npy'
 if ids_path.exists():
  if sha(ids_path)!=sha_bytes(np.lib.format.header_data_from_array_1_0(chosen).__repr__().encode()) and not np.array_equal(np.load(ids_path,mmap_mode='r'),chosen):raise RuntimeError('sample ID mismatch')
 else:
  gate(f'write sample IDs {arm}/fold{fold}')
  with ids_path.open('wb') as f:np.save(f,chosen,allow_pickle=False)
 return traincases,sizes,chosen,seed,out
def load_models(arm,fold):
 seal=json.loads(SEAL.read_text());rows={(u['arm'],u['fold'],u['batch']):u for u in seal['training_units']}
 models={};paths={}
 for b in SNAPS:
  u=rows[(arm,fold,b)];p=Path(u['checkpoint'])
  if sha(p)!=u['checkpoint_sha256']:raise RuntimeError('checkpoint hash changed '+str(p))
  ck=torch.load(p,map_location='cpu',weights_only=False)
  m=base.ResidualHead().cpu().eval();m.load_state_dict(ck['model'],strict=True);models[b]=m;paths[b]=u['checkpoint_sha256']
 return models,paths
def kmeans_dist(x,c):
 return np.maximum(0.0,(x*x).sum(1,keepdims=True)+(c*c).sum(1)[None,:]-2.0*x@c.T)
def fit_unit(arm,fold):
 free0=gate(f'begin sample+fit {arm}/fold{fold}')
 traincases,sizes,chosen,seed,out=unit_samples(arm,fold)
 ids_path=out/'sample_flat_patch_ids.npy'
 models,cp_hashes=load_models(arm,fold)
 arrays={}
 for b in SNAPS:
  p=out/f'sample_batch{b:04d}.npy'
  if not p.exists():gate(f'create {arm}/fold{fold}/sample batch{b}');arrays[b]=np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=(N,768))
  else:arrays[b]=np.lib.format.open_memmap(p,mode='r+',dtype=np.float32,shape=(N,768))
 progress=out/'sample_progress.json';done=set(json.loads(progress.read_text())['done_cases']) if progress.exists() else set()
 # Sorted training-only flat patch IDs are global within the fold's training corpus.
 offset={};q=0
 for c,n,st in sizes:offset[c]=q;q+=n
 device='mps' if torch.backends.mps.is_available() else 'cpu'
 models={b:m.to(device).eval() for b,m in models.items()}
 cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text());cfg['_root']=str(ROOT);cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 extractor=base.KeyExtractor(cfg,device=device)
 try:
  for ci,case in enumerate(traincases):
   if case in done:continue
   gate(f'extract sample case {arm}/fold{fold}/{case}')
   meta,x=base.load_case(arm,case);window=base.ensure_windowed(case,meta);body=np.load((base.B if arm=='W' else base.R)/f'{case}_body.npy',mmap_mode='r',allow_pickle=False)
   st=offset[case];baseoff=st
   for row0 in range(0,len(meta['z_indices']),8):
    nr=min(8,len(meta['z_indices'])-row0);imgs=[];tokens=[];rowids=[]
    for j in range(nr):
     row=row0+j;im=np.asarray(window[row],dtype=np.float32)/65535.
     if arm=='W':area=base.crop(im,meta['boxes'][row])
     else:
      y,x0,b,r=meta['rectangles'][row];area=im[y:b,x0:r]
     imgs.append(base.img_tensor(area));tokens.append(np.asarray(x[row],dtype=np.float32).reshape(28,28,768).transpose(2,0,1).copy());rowids.append(row)
    it=torch.stack(imgs).to(device);tt=torch.from_numpy(np.stack(tokens)).to(device)
    with torch.inference_mode():kk=extractor(it)
    values={}
    for b,m in models.items():
     with torch.inference_mode():
      ss=F.normalize(tt,dim=1) if b==0 else m(tt,kk)
     values[b]=ss.detach().cpu().numpy().transpose(0,2,3,1).reshape(nr,784,768)
    for j,row in enumerate(rowids):
     start=baseoff+row*784;end=start+784;lo=np.searchsorted(chosen,start,'left');hi=np.searchsorted(chosen,end,'left')
     if hi>lo:
      patches=chosen[lo:hi]-start
      for b in SNAPS:arrays[b][lo:hi]=values[b][j,patches]
   for a in arrays.values():a.flush()
   done.add(case);atomic_json(progress,{'arm':arm,'fold':fold,'stage':'training sample features','done_cases':sorted(done),'expected_cases':traincases,'sample_ids_sha256':sha(ids_path),'labels_opened':0,'checkpoint_sha256':cp_hashes})
   print('SAMPLE_CASE_DONE',arm,fold,ci+1,len(traincases),case,'free_GiB',round(free(),2),flush=True)
 finally:extractor.close()
 if done!=set(traincases):raise RuntimeError('sample extraction incomplete')
 fits=[]
 for b in SNAPS:
  sample_path=out/f'sample_batch{b:04d}.npy';sample=np.load(sample_path,mmap_mode='r',allow_pickle=False);sample_hash=sha(sample_path)
  fit_dir=out/f'batch{b:04d}';fit_dir.mkdir(exist_ok=True)
  for k in KS:
   cp=fit_dir/f'K{k}_centers.npy';rp=fit_dir/f'K{k}_fit.json'
   if rp.exists():
    rec=json.loads(rp.read_text());assert rec['sample_sha256']==sample_hash and sha(cp)==rec['centers_sha256'];fits.append(rec);continue
   gate(f'KMeans {arm}/fold{fold}/batch{b}/K{k}')
   started=time.monotonic();working=np.array(sample,dtype=np.float32,copy=True)
   with threadpool_limits(limits=2):km=KMeans(n_clusters=k,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',init='k-means++',random_state=seed,copy_x=False).fit(working)
   cent=km.cluster_centers_.astype(np.float32);tmp=cp.with_suffix('.npy.partial')
   with tmp.open('wb') as f:np.save(f,cent,allow_pickle=False)
   os.replace(tmp,cp)
   gaps=np.empty(N,np.float32)
   for st in range(0,N,50000):
    d=kmeans_dist(working[st:st+50000],cent);two=np.partition(d,1,axis=1)[:,:2];gaps[st:st+len(d)]=two[:,1]-two[:,0]
   temp=max(float(np.median(gaps))/math.log(4),1e-6)
   rec={'arm':arm,'fold':fold,'snapshot':b,'K':k,'seed':seed,'sample_ids_sha256':sha(ids_path),'sample_sha256':sample_hash,'sample_patches':N,'sample_dtype':'float32','kmeans':{'n_init':3,'max_iter':100,'tol':1e-4,'algorithm':'lloyd','init':'k-means++','random_state':seed,'copy_x':False,'threadpool_limit':2},'temperature':temp,'temperature_rule':'median nearest-vs-second-nearest squared-distance gap / log(4), floor 1e-6','fit_seconds':time.monotonic()-started,'iterations':int(km.n_iter_),'centers_sha256':sha(cp),'head_checkpoint_sha256':cp_hashes[b],'labels_opened':0}
   atomic_json(rp,rec);fits.append(rec);print('KM_DONE',arm,fold,b,k,round(rec['fit_seconds'],2),'free_GiB',round(free(),2),flush=True)
   del working,km,gaps
  del sample
 # Sample matrices are derived working data. Centers, sample IDs/hashes and fit metadata are retained.
 for b in SNAPS:
  p=out/f'sample_batch{b:04d}.npy'
  if p.exists():p.unlink()
 if progress.exists():progress.unlink()
 rec={'arm':arm,'fold':fold,'training_cases':traincases,'heldout_cases':sorted(base.folds[str(fold)]),'sample_seed':seed,'sample_ids_sha256':sha(ids_path),'fit_records':[str(out/f'batch{b:04d}'/f'K{k}_fit.json') for b in SNAPS for k in KS],'fits_sha256':{str(p):sha(p) for p in out.glob('batch*/K*_fit.json')},'labels_opened':0,'scratch_free_GiB_after':free(),'elapsed_session_seconds':time.time()-float(json.loads((SCR/'round24_session.json').read_text())['start_epoch'])}
 atomic_json(AUD_OUT/f'fold_{fold}_{arm}_fit_index.json',rec)
 print('FIT_UNIT_COMPLETE',arm,fold,'fits',len([f for f in fits if f['arm']==arm and f['fold']==fold]),'free_GiB',round(free(),2),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['W','R'],required=True);ap.add_argument('--fold',type=int,required=True);args=ap.parse_args()
 contract();SCR_OUT.mkdir(parents=True,exist_ok=True);AUD_OUT.mkdir(parents=True,exist_ok=True)
 index=AUD_OUT/f'fold_{args.fold}_{args.arm}_fit_index.json'
 if index.exists():
  rec=json.loads(index.read_text());assert all(sha(Path(p))==h for p,h in rec['fits_sha256'].items());print('FIT_UNIT_ALREADY_SEALED',args.arm,args.fold);return
 fit_unit(args.arm,args.fold)
if __name__=='__main__':main()
