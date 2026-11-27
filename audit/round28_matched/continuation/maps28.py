from pathlib import Path
import os,sys,time,platform,hashlib,json,shutil,zipfile
import numpy as np,torch
from torch.nn import functional as F
out=Path(__file__).resolve().parent;root=out.parents[2];sys.path[:0]=[str(root),str(root/'audit/round24/stageb_v3')]
from infer_heldout import checked,base,sel,maps,features_and_keys
scratch=Path.home()/'stego_scratch/round28b'
def read(p):return json.loads(p.read_text())
def sha(p):
 if p.stat().st_flags & 0x40000000:raise RuntimeError('offline file required '+str(p))
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):assert sha(p)==h,p
def save(name,x):
 p=out/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def gate(unit):
 space=shutil.disk_usage(scratch).free/2**30
 with (out/'resources.jsonl').open('a') as f:print(json.dumps([time.time(),space,unit]),file=f)
 if space<15 or time.time()-(out/'DECLARED_CONTINUATION.md').stat().st_mtime>8*3600:raise RuntimeError('time or disk gate '+unit)
def ledger(case,member,role,fold=None):
 with (out/'MEMBER_OPENS.jsonl').open('a') as f:print(json.dumps(dict(case=case,member=member,role=role,fold=fold,time=time.time())),file=f)
def geo(c):return checked(root/'audit/round24/stageb_v3/all_slice_cases'/f'{c}.json')
def windows(ar,c,g):
 assert c in sel.DEV and c not in sel.TEST
 member=sel.IMAGE_MEMBER[c];ledger(c,member,'DEV image');blob=ar.read(member)
 assert hashlib.sha256(blob).hexdigest()==g['image_sha256']
 v=base.to_canonical(sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob)).get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
 return np.rint(np.clip((v+150.)/400.,0,1)*65535.).astype(np.uint16)
def main():
 gate('init');check(out/'DECLARED_CONTINUATION.md',(out/'DECLARED_CONTINUATION.sha256').read_text().split()[0]);torch.set_num_threads(2)
 seal=checked(root/'audit/round24/stageb_v3/HELDOUT_GLOBAL_SEAL.json');K=(16,32,48);held={c:int(f) for f,cs in sel.FOLDS.items() for c in cs}
 triples=sorted((f,c,k) for c,f in held.items() for k in K)
 tests=[triples[i] for i in np.random.default_rng(20261112).choice(len(triples),20,replace=False)]
 save('SAMPLE.json',tests);cfg=read(root/'src_eagle/configs/ct_seed0_full.json');cfg['_root']=str(root);cfg['paths']['backbone_folder']=str(scratch.parent/'round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 ext=base.KeyExtractor(cfg,'mps');centres={};fitdir=maps.FIT_ROOT
 for f in range(5):
  for k in K:
   p=fitdir/f'fold_{f}/W/batch0000'/f'K{k}_centers.npy';check(p,read(p.with_name(f'K{k}_fit.json'))['centers_sha256']);centres[f,k]=np.load(p)
 save('ENVIRONMENT.json',dict(assignment='CPU float32',backbone='MPS',device=platform.machine(),numpy=np.__version__,torch=str(torch.__version__),helper_file_sha256=sha(Path(maps.__file__)),centres={str(t):hashlib.sha256(v.tobytes()).hexdigest() for t,v in centres.items()}))
 results=[];receipts={}
 with torch.inference_mode(),zipfile.ZipFile(sel.ARCH) as ar:
  for c in dict.fromkeys([t[1] for t in tests]+sorted(held)):
   gate('features '+c);p=root/'audit/round24/stageb_v3/all_slice_cases'/f'{c}.json';check(p,seal['cases'][c]);g=geo(c);boxes=g['boxes']['W'];win=windows(ar,c,g);meta,t=base.load_case('W',c);sample=list(range(0,len(win),3));assert sample==meta['z_indices'] and [boxes[i] for i in sample]==meta['boxes']
   ids={t:np.empty((len(win),28,28),np.uint8) for t in centres}
   for sampled,ix in [(True,sample),(False,[i for i in range(len(win)) if i%3])]:
    for j in range(0,len(ix),8):
     gate('batch '+c);zz=ix[j:j+8]
     if sampled:
      tok=np.stack([np.asarray(t[i//3],np.float32).reshape(28,28,768).transpose(2,0,1).copy() for i in zz]);z=F.normalize(torch.from_numpy(tok),dim=1)
      flat=z.numpy().transpose(0,2,3,1).astype(np.float32,copy=True).reshape(-1,768)
     else:
      ims=[base.img_tensor(base.crop(win[i].astype(np.float32)/65535.,boxes[i])) for i in zz];tok,_=features_and_keys(ext,torch.stack(ims).to('mps'));flat=F.normalize(tok,dim=1).permute(0,2,3,1).contiguous().cpu().numpy().reshape(-1,768)
     for key,ctr in centres.items():ids[key][zz]=maps.kmeans_assign(flat,ctr).reshape(-1,28,28)
   for f,case,k in tests:
    if case!=c:continue
    item=next(x for x in g['outputs'] if (x['arm'],x['batch'],x['K'])==('W',0,k));ref=Path(item['path']);check(ref,item['sha256'])
    with np.load(ref) as z:expected=z['cluster_ids']
    actual=ids[f,k];bad=np.argwhere(actual!=expected);rec=dict(case=c,fold=f,K=k,differing_patches=len(bad),patches=actual.size)
    if len(bad):
     coord=tuple(bad[0]);rec.update(first=list(map(int,coord)),sealed=int(expected[coord]),regenerated=int(actual[coord]))
    results.append(rec);save('PARITY.json',results)
    if len(bad):raise RuntimeError('STOP parity '+str(rec))
   dst=scratch/(c+'.npz');np.savez_compressed(dst,**{f'{f}_{k}':v for (f,k),v in ids.items()});receipts[c]=sha(dst)
 assert len(results)==20;save('MAP_SEAL.json',receipts)
if __name__=='__main__':main()
