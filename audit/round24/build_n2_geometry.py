"""Build fold-independent N2 geometry for Round24 DEV image patches only."""
from __future__ import annotations
import ast, datetime, gzip, hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[2]
AUD=ROOT/'audit/round24'
SCR=Path.home()/'stego_scratch/round24'
DATA=SCR/'n2_geometry'; RECEIPTS=AUD/'N2_GEOMETRY_RECEIPTS'
SYS=ROOT/'src'
if str(SYS) not in sys.path:sys.path.insert(0,str(SYS))
if str(ROOT/'audit/round24') not in sys.path:sys.path.insert(0,str(ROOT/'audit/round24'))
import train as base
to_canonical=base.to_canonical
sys.path.insert(0,str(ROOT/'audit/round16/stageA_v2'))
from parity_geometry_sample import geometry as frozen_geometry, ns as frozen_ns
largest=frozen_ns['largest']
DEV=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
HEADER={r['case_id']:r for r in json.loads((AUD.parent/'round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV}
BM=json.loads((ROOT/'audit/round16/stageA_v2/final_evidence/FEATURE_CACHE_MANIFEST.json').read_text())
RM=json.loads((ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json').read_text())
WROOT=Path.home()/'stego_scratch/round16_v2/features_third'
RROOT=Path.home()/'stego_scratch/round17/roi_features'
ARCH=ROOT/'external_data/amos22/amos22.zip'
DECLS={
 'DECLARED.md':'c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037',
 'DECLARED_AMENDMENT_1.md':'c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b',
 'DECLARED_ADDENDUM_2.md':'571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142',
 'DECLARED_ADDENDUM_3.md':'590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a',
 'DECLARED_ADDENDUM_4.md':'ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def gate(case):
 free=shutil.disk_usage(SCR).free/2**30
 session=json.loads((SCR/'round24_session.json').read_text());elapsed=(time.time()-session['start_epoch'])/3600
 with (AUD/'RUN24_FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps({'unit':'N2 geometry '+case,'free_GiB':free,'elapsed_wall_hours':elapsed,'utc_epoch':time.time(),'labels_opened':0})+'\n')
 if free<15:raise RuntimeError(f'STOP below 15 GiB before {case}: {free:.3f}')
 if elapsed>=48:raise RuntimeError(f'STOP 48-hour cap before {case}: {elapsed:.3f} h')
 for n,h in DECLS.items():
  if sha(AUD/n)!=h:raise RuntimeError('declaration hash changed: '+n)

def read_raw_case(case,zf):
 r=HEADER[case];wm=json.loads((WROOT/f'{case}.json').read_text());rm=json.loads((RROOT/f'{case}.json').read_text())
 if sha(WROOT/f'{case}.json')!=BM['cases'][case]['output_sha256'][f'{case}.json']:raise RuntimeError('Round16 image metadata hash mismatch '+case)
 if sha(RROOT/f'{case}.json')!=RM['receipts'][f'{case}.json']:raise RuntimeError('Round17 ROI metadata hash mismatch '+case)
 expected=wm['image_member_sha256']
 if rm['image_sha256']!=expected:raise RuntimeError('source image hashes differ between feature caches '+case)
 p=Path(r['image_path']);online=bool(p.exists() and p.stat().st_flags&0x40000000)
 if p.exists() and not online:
  raw_sha=sha(p)
  if raw_sha!=expected:raise RuntimeError('local source image hash mismatch '+case)
  img=nib.load(str(p));raw=img.get_fdata(dtype=np.float32);del img
 else:
  member=r['source_zip_member']
  if case not in DEV or not (member.startswith('amos22/imagesTr/') or member.startswith('amos22/imagesVa/')) or '/labels' in member:raise PermissionError('blocked archive member '+member)
  blob=zf.read(member);raw_sha=hashlib.sha256(blob).hexdigest()
  if raw_sha!=expected:raise RuntimeError('archive image hash mismatch '+case)
  nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob));raw=nii.get_fdata(dtype=np.float32);del nii,blob
 vol=to_canonical(raw,r['rule']);del raw
 if tuple(vol.shape)!=tuple(r['canonical_shape']):raise RuntimeError('canonical shape mismatch '+case)
 return vol,raw_sha,wm,rm

def roi_geometry(hu,rect):
 """Round17 ROI patches, with Round16 frozen raw-HU/body N2 footprint rule."""
 disk=np.fromfunction(lambda y,x:(y-5)**2+(x-5)**2<=25,(11,11),dtype=int)
 body=ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=disk),np.ones((3,3),dtype=int)))
 ys,xs=np.where(body)
 if len(ys)==0:raise ValueError('empty N2 body; frozen behavior raises')
 y0,x0,y1,x1=map(int,rect);h=y1-y0;w=x1-x0
 if h<=0 or w<=0:raise ValueError('invalid ROI rectangle')
 gy,gx=np.mgrid[:28,:28];cy=y0+(gy.ravel()+.5)*h/28-.5;cx=x0+(gx.ravel()+.5)*w/28-.5
 ix=np.floor(cx+.5).astype(int);iy=np.floor(cy+.5).astype(int)
 inside=(ix>=0)&(iy>=0)&(ix<512)&(iy<512);eligible=inside.copy();eligible[inside]=body[iy[inside],ix[inside]]
 geom=np.zeros((784,5),np.float32)
 for t in np.flatnonzero(eligible):
  row,col=divmod(int(t),28);ya=max(0,int(np.ceil(y0+row*h/28-.5)));yb=min(512,int(np.ceil(y0+(row+1)*h/28-.5)));xa=max(0,int(np.ceil(x0+col*w/28-.5)));xb=min(512,int(np.ceil(x0+(col+1)*w/28-.5)))
  pixels=hu[ya:yb,xa:xb][body[ya:yb,xa:xb]]
  if not len(pixels):raise RuntimeError('eligible N2 center has empty footprint '+str(t))
  geom[t]=[1,(cx[t]-xs.min())/max(1,xs.max()-xs.min()),(cy[t]-ys.min())/max(1,ys.max()-ys.min()),pixels.mean(),len(pixels)]
 return geom

def main():
 DATA.mkdir(parents=True,exist_ok=True);RECEIPTS.mkdir(parents=True,exist_ok=True)
 if len(DEV)!=128 or len(HEADER)!=128:raise RuntimeError('DEV-only case inventory mismatch')
 if not ARCH.exists() or ARCH.stat().st_flags&0x40000000:raise RuntimeError('AMOS archive unavailable locally')
 original=zipfile.ZipFile.open
 allowed={HEADER[c]['source_zip_member'] for c in DEV}
 def guarded_open(self,name,mode='r',*args,**kwargs):
  member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
  if Path(self.filename).name=='amos22.zip' and member not in allowed:raise PermissionError('non-DEV-image archive member blocked: '+member)
  return original(self,name,mode,*args,**kwargs)
 zipfile.ZipFile.open=guarded_open
 allrows=[];t0=time.monotonic()
 with zipfile.ZipFile(ARCH,'r') as zf:
  for case in sorted(DEV):
   gate(case)
   meta=json.loads((WROOT/f'{case}.json').read_text());roi=json.loads((RROOT/f'{case}.json').read_text())
   dst=DATA/f'{case}.npz';rp=RECEIPTS/f'{case}.json'
   if dst.exists() or rp.exists():
    side=rp.with_suffix('.sha256')
    if not(dst.exists() and rp.exists() and side.exists()):raise RuntimeError('partial geometry unit exists; preserve and inspect '+case)
    rec=json.loads(rp.read_text())
    claimed=rec.pop('receipt_sha256','')
    actual=hashlib.sha256(json.dumps(rec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if sha(dst)!=rec['output_sha256'] or claimed!=actual or sha(rp)!=side.read_text().split()[0]:raise RuntimeError('existing geometry unit hash mismatch '+case)
    rec['receipt_sha256']=claimed
    allrows.append({'case':case,'output_sha256':sha(dst),'receipt_sha256':sha(rp),'resumed':True});continue
   vol,raw_sha,wm,rm=read_raw_case(case,zf)
   z_w=np.asarray(wm['z_indices'],dtype=int);z_r=np.asarray(rm['z_indices'],dtype=int)
   if not np.array_equal(z_w,z_r):raise RuntimeError('W/R sampled slice mismatch '+case)
   boxes=wm['boxes'];rects=rm['rectangles']
   if len(boxes)!=len(z_w) or len(rects)!=len(z_w):raise RuntimeError('geometry rows mismatch '+case)
   # Reuse exact Round16 N2 geometry for W from its hash-verified float32 cache.
   wgpath=WROOT/f'{case}_geometry.npy';wbodypath=WROOT/f'{case}_body.npy'
   if sha(wgpath)!=BM['cases'][case]['output_sha256'][f'{case}_geometry.npy']:raise RuntimeError('W geometry cache hash mismatch '+case)
   if sha(wbodypath)!=BM['cases'][case]['output_sha256'][f'{case}_body.npy']:raise RuntimeError('W body cache hash mismatch '+case)
   wg=np.load(wgpath,allow_pickle=False);wb=np.load(wbodypath,allow_pickle=False)
   if wg.dtype!=np.float32 or wg.shape!=(len(z_w),784,5) or wb.shape!=(len(z_w),784):raise RuntimeError('W geometry cache shape/dtype mismatch '+case)
   rg=np.empty_like(wg)
   for row,zi in enumerate(z_w):
    hu=np.asarray(vol[int(zi)],dtype=np.float32)
    if hu.shape!=(512,512) or not np.isfinite(hu).all():raise RuntimeError('invalid raw-HU slice '+case)
    rg[row]=roi_geometry(hu,rects[row])
   tmp=dst.with_suffix('.npz.partial')
   with tmp.open('wb') as f:np.savez_compressed(f,z_indices=z_w.astype(np.int32),W_geometry=wg,R_geometry=rg,W_body=wb.astype(bool))
   os.replace(tmp,dst)
   rec={'schema':'Round24 N2 geometry; DEV image-only','case':case,'raw_image_sha256':raw_sha,'W_metadata_sha256':sha(WROOT/f'{case}.json'),'R_metadata_sha256':sha(RROOT/f'{case}.json'),'W_geometry_sha256':sha(wgpath),'W_body_sha256':sha(wbodypath),'ROI_geometry_rule':'Round16 raw-HU body (> -500, disk5 opening, 8-connected largest component, hole filling); ROI rectangle patch footprints; center eligibility and raw-HU body-footprint mean; body-bbox normalized centroids; float32','z_indices':z_w.tolist(),'rows':len(z_w),'output_sha256':sha(dst),'labels_opened':0,'test_features_opened':0,'mri_opened':0}
   rec['receipt_sha256']=hashlib.sha256(json.dumps(rec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   rp.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
   rp.with_suffix('.sha256').write_text(sha(rp)+'  '+rp.name+'\n')
   allrows.append({'case':case,'output_sha256':rec['output_sha256'],'receipt_sha256':sha(rp),'resumed':False})
   del vol,wg,wb,rg
   print('N2_GEOMETRY_CASE_DONE',case,'rows',len(z_w),'seconds',round(time.monotonic()-t0,1),'free_GiB',round(shutil.disk_usage(SCR).free/2**30,2),flush=True)
 manifest={'schema':'Round24 partial N2 geometry manifest; DEV image-only','cases':allrows,'case_count':len(allrows),'labels_opened':0,'test_features_opened':0,'mri_opened':0,'stageA_complete':False,'declarations_sha256':{n:sha(AUD/n) for n in DECLS},'n1_rankings_sha256':sha(AUD/'N1_RANKINGS.json'),'round16_feature_manifest_sha256':sha(ROOT/'audit/round16/stageA_v2/final_evidence/FEATURE_CACHE_MANIFEST.json'),'round17_roi_manifest_sha256':sha(ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json'),'seconds':time.monotonic()-t0,'scratch_free_GiB':shutil.disk_usage(SCR).free/2**30}
 p=AUD/'N2_GEOMETRY_PARTIAL_MANIFEST.json';p.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n');(AUD/'N2_GEOMETRY_PARTIAL_MANIFEST.sha256').write_text(sha(p)+'  '+p.name+'\n')
 print('N2_GEOMETRY_MANIFEST',sha(p),'cases',len(allrows),'labels_opened',0,flush=True)

if __name__=='__main__':main()
