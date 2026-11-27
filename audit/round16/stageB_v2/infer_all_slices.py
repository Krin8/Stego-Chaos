"""Round16 Stage B all-slice DEV inference. Label files/members are forbidden."""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path('/Users/navneetbavineni/STEGO').resolve();AUD=ROOT/'audit/round16/stageB_v2';SCR=Path.home()/'stego_scratch/round16/stageB_v2';OLD=Path.home()/'stego_scratch/round16';V=Path.home()/'stego_scratch/round16_v2';A=V/'stageA';CACHE=V/'features_third';ARCH=ROOT/'external_data/amos22/amos22.zip'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'),HF_HOME=str(Path.home()/'.cache/huggingface'))
import json,hashlib,shutil,datetime,time,ast,zipfile,gzip,argparse
SOURCES={};READS=set();IMAGE_MEMBERS=set()
def guard(event,args):
 if event=='socket.connect':raise PermissionError('No network')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];fl=args[2];wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(fl,int) and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr:
   if not(p.is_relative_to(AUD) or p.is_relative_to(SCR) or str(p)=='/dev/null'):raise PermissionError('Write outside new outputs '+str(p))
  else:
   low=str(p).lower()
   if '/labelstr/' in low or '/labelsva/' in low or '/ground/' in low or 'scoring_masks' in low or p.name.endswith('_labels.npy'):raise PermissionError('Labels closed '+str(p))
   if p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('Online-only '+str(p))
   READS.add(str(p))
sys.addaudithook(guard)
import numpy as np,torch,nibabel as nib
import torch.nn.functional as F
from scipy import ndimage as ndi
from torchvision.transforms import functional as TF,InterpolationMode
from types import SimpleNamespace
sys.path.insert(0,str(ROOT/'src'))
from chaos_preprocessing import normalize_pixels,MEAN,STD
torch.set_num_threads(2);torch.set_grad_enabled(False)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 with (AUD/'FREE_SPACE_ALLSLICES.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP below15GiB '+str(free))
 return free
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,d):
 p=Path(p);gate('write '+str(p));p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');os.replace(tmp,p)
def npz(p,**arrays):
 gate('write '+str(p));p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 os.replace(tmp,p)
def reuse(path,names):
 text=path.read_text();SOURCES[str(path)]=sha_bytes(text.encode());tree=ast.parse(text)
 for name in names:
  n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals())
reuse(ROOT/'audit/round13/geometry.py',['to_canonical'])
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['body_box','crop_image','image_tensor','inverse_grid','guided','largest'])
reuse(ROOT/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol','render_f1','dist_matrix'])
MODEL=None;NET=None
reuse(ROOT/'audit/round16/stageA_v2/rerun_v2.py',['model'])
_oldzip=zipfile.ZipFile.open
def zipopen(self,name,mode='r',*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name);p=Path(self.filename).resolve() if self.filename else None
 if p==ARCH:
  if mode!='r' or member not in IMAGE_MEMBERS:raise PermissionError('External member blocked '+member)
 elif p and p.is_relative_to(A/'scores'):
  if mode!='r' or member not in ['cluster_ids.npy','liver_soft.npy','spleen_soft.npy']:raise PermissionError(member)
 elif p and p.is_relative_to(SCR):pass
 else:raise PermissionError('Unknown ZIP '+str(p))
 return _oldzip(self,name,mode,*args,**kw)
zipfile.ZipFile.open=zipopen
ORGS=('liver','spleen');ARMS=('selected','baseline');BASELINE_THRESHOLDS={'liver':.30,'spleen':.30}

def preflight():
 gate('preflight');m=json.loads((A/'stageA_manifest.json').read_text());assert sha_file(A/'stageA_manifest.json')=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
 for p,h in m['declaration_sha256'].items():assert sha_file(p)==h
 assert sha_file(ROOT/'audit/round16/DECLARED_ADDENDUM_5.md')=='7fc6e856514252de2c91032b0d2094d4ff942be74eac5e5ae8dac51677296a43'
 assert json.loads((AUD/'HISTORICAL_AUDIT_COMPLETE.json').read_text())['TEST']==0
 dev=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split());test=set((ROOT/'audit/round15/TEST.txt').read_text().split());assert len(dev)==128 and not dev&test
 folds=json.loads((V/'fold_membership.json').read_text())['folds'];assert sha_file(V/'fold_membership.json')==m['fold_manifest_sha256']
 selections={};selhash={}
 for fid in range(5):
  p=AUD/'selections'/f'fold_{fid}.json';selhash[str(fid)]=sha_file(p);assert selhash[str(fid)]==p.with_suffix('.sha256').read_text().strip();d=json.loads(p.read_text());assert set(d['heldout_cases'])==set(folds[str(fid)]) and set(d['training_cases'])==dev-set(folds[str(fid)]);selections[fid]=d
 rows={r['case_id']:r for r in json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in dev};assert len(rows)==128;IMAGE_MEMBERS.update(r['source_zip_member'] for r in rows.values())
 for r in rows.values():
  aff=np.asarray(r['rule']['canonical_affine_lps']);assert aff[1,1]>0 and aff[0,2]>0
 # Bound earlier source functions and the recorded exact rendering parity.
 ledger=json.loads((A/'LABEL_USE_LEDGER.json').read_text());bound={v['source']:v['source_sha256'] for v in ledger['source_reuse'].values()}
 for p,h in SOURCES.items():
  if p in bound:assert h==bound[p]
 assert json.loads((AUD/'SELECTION_RENDERER_PARITY.json').read_text())['max_pixel_difference']==0
 return m,rows,folds,selections,selhash

def unit(case,fid,record,selection,selection_hash,m,z):
 out=SCR/'all_slices'/case;receipt=out/'UNIT_SEAL.json'
 if receipt.exists():
  d=json.loads(receipt.read_text());assert d['selection_sha256']==selection_hash
  for name,h in d['output_sha256'].items():assert sha_file(out/name)==h
  print('ALREADY_SEALED',case,flush=True);return d
 out.mkdir(parents=True,exist_ok=True);free0=gate('all-slice case '+case);start=time.monotonic();vol,imagehash=load_archive_vol(z,record);meta=json.loads((CACHE/(case+'.json')).read_text());assert imagehash==meta['image_member_sha256'];n=len(vol);assert vol.shape[1:]==(512,512)
 fp=CACHE/(case+'.npy');assert sha_file(fp)==m['feature_outputs_sha256'][str(fp)];cached=np.load(fp,mmap_mode='r');cache_rows={zi:j for j,zi in enumerate(meta['z_indices'])}
 cfg=selection['selected'];usedK=sorted({8,int(cfg['K'])});centres={};temps={};names={};inputs={str(fp):sha_file(fp),str(CACHE/(case+'.json')):sha_file(CACHE/(case+'.json'))};sample_scores={}
 for k in usedK:
  for p in [A/'fits'/f'fold_{fid}'/f'K{k}_centers.npy',A/'fits'/f'fold_{fid}'/f'K{k}_fit.json',A/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json',A/'scores'/f'fold_{fid}'/f'K{k}'/(case+'.npz')]:
   h=sha_file(p);assert h==m['outputs_sha256'][str(p.relative_to(A))];inputs[str(p)]=h
  centres[k]=np.load(A/'fits'/f'fold_{fid}'/f'K{k}_centers.npy');temps[k]=json.loads((A/'fits'/f'fold_{fid}'/f'K{k}_fit.json').read_text())['temperature'];names[k]=json.loads((A/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json').read_text())
  with np.load(A/'scores'/f'fold_{fid}'/f'K{k}'/(case+'.npz')) as ar:sample_scores[k]={org:ar[org+'_soft'] for org in ORGS}
 soft=np.zeros((2,2,n,28,28),np.float16);bits=np.zeros((2,2,n,512,64),np.uint8);boxes=[];extract_seconds=0.;render_seconds=0.;extracted=0;parity=0
 net=None
 for zi in range(n):
  gate('slice '+case+' '+str(zi));im=np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.;box,empty=body_box(im)
  if empty:raise RuntimeError('Empty body encountered; frozen raise policy '+case+' '+str(zi))
  boxes.append(box)
  if zi in cache_rows:
   si=cache_rows[zi];assert box==meta['boxes'][si];features=cached[si].astype(np.float32)
  else:
   if net is None:net,_=model()
   t=time.monotonic()
   with torch.inference_mode():f=F.normalize(net(image_tensor(crop_image(im,box),448)[None])[0],dim=1)[0].permute(1,2,0).contiguous().numpy().reshape(784,768)
   # Match the sealed sampled-slice fp16 feature representation before readout.
   features=f.astype(np.float16).astype(np.float32);extracted+=1;extract_seconds+=time.monotonic()-t
  grid_by_k={}
  for k in usedK:
   d=dist_matrix(features,centres[k]);w=np.exp(-(d-d.min(1,keepdims=True))/temps[k]);w/=w.sum(1,keepdims=True);grid_by_k[k]={}
   for org in ORGS:
    cluster=names[k]['N3'][org]
    if zi in cache_rows:
     # Every-third scores already exist in the v2 seal: consume those exact bytes instead of recomputing.
     grid=sample_scores[k][org][cache_rows[zi]];parity+=1
    else:grid=np.zeros((28,28),np.float16) if cluster is None else w[:,int(cluster)].reshape(28,28).astype(np.float16)
    grid_by_k[k][org]=grid
  t=time.monotonic()
  for ai,arm in enumerate(ARMS):
   k=cfg['K'] if arm=='selected' else 8
   for oi,org in enumerate(ORGS):
    grid=grid_by_k[k][org];thr=cfg[org+'_threshold'] if arm=='selected' else .30;soft[ai,oi,zi]=grid
    pred=render_f1(grid,im,box,thr);bits[ai,oi,zi]=np.packbits(pred,axis=-1)
  render_seconds+=time.monotonic()-t
 npz(out/'soft_scores.npz',scores=soft,arms=np.asarray(ARMS),organs=np.asarray(ORGS),z_indices=np.arange(n,dtype=np.int32))
 npz(out/'masks.npz',bits=bits,shape=np.asarray([2,2,n,512,512]),arms=np.asarray(ARMS),organs=np.asarray(ORGS))
 npz(out/'teacher_masks.npz',bits=bits[0],shape=np.asarray([2,n,512,512]),organs=np.asarray(ORGS))
 atomic(out/'geometry.json',dict(case_id=case,rule=record['rule'],canonical_shape=[n,512,512],boxes=boxes,format='bit-packed along columns, default big bit order; canonical z/y/x orientation; inverse native mapping via sealed rule'))
 d=dict(utc=utc(),case_id=case,fold=fid,configuration=cfg,baseline=dict(K=8,liver_threshold=.30,spleen_threshold=.30),selection_sha256=selection_hash,image_member_sha256=imagehash,input_sha256=inputs,output_sha256={name:sha_file(out/name) for name in ['soft_scores.npz','masks.npz','teacher_masks.npz','geometry.json']},naming={str(k):{name:names[k][name] for name in ['N1','N2','N3']} for k in usedK},slices=n,cached_slices=len(cache_rows),streamed_slices=extracted,sampled_soft_parity_checks=parity,seconds=time.monotonic()-start,extraction_seconds=extract_seconds,render_seconds=render_seconds,free_before_GiB=free0,free_after_GiB=gate('seal '+case),labels_opened=0,configuration_label_use='other DEVELOPMENT cases training labels; own labels excluded; TEST zero',producer_sha256=sha_file(__file__))
 atomic(receipt,d);print('ALLSLICE_CASE_SEALED',case,n,round(d['seconds'],2),flush=True);return d

def main():
 m,rows,folds,selections,selhash=preflight();gate('launch');atomic(AUD/'ALLSLICE_LAUNCH.json',dict(utc=utc(),producer_sha256=sha_file(__file__),sources=SOURCES,selection_sha256=selhash,labels_opened=0));receipts=[]
 with zipfile.ZipFile(ARCH) as z:
  for fid in range(5):
   for case in sorted(folds[str(fid)]):receipts.append(unit(case,fid,rows[case],selections[fid],selhash[str(fid)],m,z))
 files={};teachers=[]
 for d in receipts:
  out=SCR/'all_slices'/d['case_id']
  for name,h in d['output_sha256'].items():assert sha_file(out/name)==h;files[str(out/name)]=h
  files[str(out/'UNIT_SEAL.json')]=sha_file(out/'UNIT_SEAL.json');teachers.append(dict(case_id=d['case_id'],fold=d['fold'],path=str(out/'teacher_masks.npz'),sha256=d['output_sha256']['teacher_masks.npz'],configuration=d['configuration'],selection_sha256=d['selection_sha256']))
 atomic(AUD/'TEACHER_LIST.json',dict(utc=utc(),cases=teachers,TEST_teachers=0,labels_opened_in_inference=0));seal=dict(utc=utc(),stageA_v2_sha256=sha_file(A/'stageA_manifest.json'),selection_sha256=selhash,teacher_list_sha256=sha_file(AUD/'TEACHER_LIST.json'),files=files,cases=128,slices=sum(d['slices'] for d in receipts),source_sha256=SOURCES,producer_sha256=sha_file(__file__),label_opens=0,partial_units_included=False)
 atomic(AUD/'ALLSLICE_GLOBAL_SEAL.json',seal);(AUD/'ALLSLICE_GLOBAL_SEAL.sha256').write_text(sha_file(AUD/'ALLSLICE_GLOBAL_SEAL.json')+'\n')
 for p,h in files.items():assert sha_file(p)==h
 atomic(AUD/'ALLSLICE_SEAL_VERIFIED.json',dict(utc=utc(),seal_sha256=sha_file(AUD/'ALLSLICE_GLOBAL_SEAL.json'),verified_files=len(files),labels_opened=0));print('ALLSLICE_GLOBAL_SEAL_VERIFIED',sha_file(AUD/'ALLSLICE_GLOBAL_SEAL.json'),flush=True)
if __name__=='__main__':main()
