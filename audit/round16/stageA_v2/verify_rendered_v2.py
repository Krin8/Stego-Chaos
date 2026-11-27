"""Zero-label replay of the five declared v2 regression samples, before sealing."""
import sys
sys.dont_write_bytecode=True
import rerun_v2 as m
rows,folds=m.preflight();by={r['case_id']:r for r in rows};samples=m.json.loads((m.OUT/'regression/sample_list.json').read_text())['samples'];results=[]
with m.zipfile.ZipFile(m.ARCH) as z:
 for s in samples:
  c=s['case_id'];fid=s['fold'];zi=s['z_index'];si=s['slice_row'];m.gate('regression replay '+c);vol,imgh=m.load_archive_vol(z,by[c]);meta=m.json.loads((m.CACHE/(c+'.json')).read_text());assert imgh==meta['image_member_sha256'];window=m.np.rint(m.normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(m.np.uint16).astype(m.np.float32)/65535.;box=meta['boxes'][si]
  for k in m.KS:
   with m.np.load(m.OUT/'scores'/f'fold_{fid}'/f'K{k}'/f'{c}.npz',allow_pickle=False) as a:
    for org,key in [('liver','liver_soft'),('spleen','spleen_soft')]:
     for thr in m.THRS:
      p=m.OUT/'regression'/f'fold_{fid}_{c}_z{zi}_K{k}_{org}_thr{thr:.2f}.npy';got=m.render_f1(a[key][si],window,box,thr);ref=m.np.load(p);ok=bool(m.np.array_equal(got,ref));results.append({'path':str(p),'bitwise_equal':ok,'sha256':m.sha_file(p)});assert ok,str(p)
assert len(results)==90
m.atomic_json(m.OUT/'regression/REPLAY_VERIFICATION.json',{'pass':True,'masks':90,'samples':samples,'results':results,'labels_opened':0,'producer':__file__,'producer_sha256':m.sha_file(__file__)})
print('ALL_90_REGRESSION_MASKS_EXACT')
