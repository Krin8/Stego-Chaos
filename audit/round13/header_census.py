"""Read exactly348 decompressed NIfTI header bytes per publicly labeled image; no pixel arrays."""
from pathlib import Path
import sys,os,json,hashlib,gzip,zipfile,io,datetime,collections
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent;R=O.parents[1];D=R/'external_data/amos22';E=D/'extracted/amos22'
import numpy as np,nibabel as nib
from geometry import affine_rule
m=json.loads((O/'DECLARATION_AMENDED_MANIFEST.json').read_text())
for n,h in m['files'].items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h,n
assert all(r['matches'] for r in json.loads((O/'AMOS_CHECKSUMS.json').read_text())['files'])
manifest=json.loads((E/'dataset.json').read_text());rows=[];audit=[]
with zipfile.ZipFile(D/'amos22.zip') as z:
 names=set(z.namelist())
 # Confirm local README equals the documentation shipped in verified official archive.
 info=z.getinfo('amos22/readme.md');b=z.read(info);local=(O/'AMOS_README_LOCAL_COPY.md').read_bytes();assert b==local
 readme_sha=hashlib.sha256(b).hexdigest()
 for split in ['training','validation']:
  for case in manifest[split]:
   path=E/case['image'];label=E/case['label'];assert label.exists() and path.exists()
   stem=path.name.split('.')[0];cid=int(stem.split('_')[-1]);mod='CT' if cid<500 else 'MRI_unknown'
   member='amos22/'+case['image'].removeprefix('./');info=z.getinfo(member)
   # Use local verified archive as source even if extracted file online-only; no hydration.
   with z.open(info) as raw,gzip.GzipFile(fileobj=raw) as gz:header_bytes=gz.read(348)
   assert len(header_bytes)==348
   h=nib.Nifti1Header.from_fileobj(io.BytesIO(header_bytes));shape=list(h.get_data_shape());a=h.get_best_affine();s,sc=h.get_sform(coded=True);q,qc=h.get_qform(coded=True)
   unit=h.get_xyzt_units()[0];v=a[:3,2]/np.linalg.norm(a[:3,2]);axis=int(np.argmax(abs(v)));angle=float(np.degrees(np.arccos(np.clip(abs(v[2]),0,1))))
   reasons=[];rule=None
   if len(shape)!=3:reasons.append('not3D')
   if not(sc or qc):reasons.append('uncoded_affine')
   if sc and qc and not np.allclose(s,q,rtol=0,atol=1e-4):reasons.append('conflicting_qform_sform')
   if unit!='mm':reasons.append('units_not_mm')
   if axis!=2 or angle>2.5+1e-7:reasons.append('stored_slice_axis_nonaxial_or_over2.5deg')
   try:rule=affine_rule(a,shape)
   except ValueError as ex:reasons.append(str(ex))
   can_shape=[shape[j] for j in rule['perm']] if rule else None
   if mod=='CT' and can_shape and can_shape[1:]!=[512,512]:reasons.append('CT_native_frame_not512')
   slope,inter=h.get_slope_inter()
   r={'case_id':stem,'numeric_id':cid,'split':split,'modality_from_readme':mod,'image_path':str(path),'label_path_stat_only':str(label),'source_zip_member':member,'zip_crc32':f'{info.CRC:08x}','zip_member_bytes':info.file_size,'header_sha256':hashlib.sha256(header_bytes).hexdigest(),'shape':shape,'canonical_shape':can_shape,'spatial_unit':unit,'slope':slope,'intercept':inter,'qform_code':int(qc),'sform_code':int(sc),'affine_ras':a.tolist(),'stored_slice_axis_nearest_cardinal':axis,'stored_slice_angle_from_axial_deg':angle,'eligible_header':not reasons,'exclusion_reasons':reasons,'rule':rule,'header_descrip':bytes(h['descrip']).split(b'\x00')[0].decode(errors='replace')}
   rows.append(r);audit.append({'case':stem,'member':member,'read':'348 header bytes only','label_open':False})
counts={}
for mod in ['CT','MRI_unknown']:
 rr=[r for r in rows if r['modality_from_readme']==mod];counts[mod]={'public_cases':len(rr),'eligible_headers':sum(r['eligible_header'] for r in rr),'nonaxial_stored_plane':sum('stored_slice_axis_nonaxial_or_over2.5deg' in r['exclusion_reasons'] for r in rr),'excluded_other_or_multiple':sum(not r['eligible_header'] for r in rr),'by_split':dict(collections.Counter(r['split'] for r in rr))}
summary={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'readme_official_archive_match':True,'readme_sha256':readme_sha,'readme_routing':'IDs<500 CT; otherwise MRI','sequence_or_phase_or_per_case_plane_in_readme':False,'counts':counts,'image_pixel_array_opens':0,'label_content_opens':0,'header_reads':len(rows),'plane_limitation':'Native third-axis affine identifies stored slice plane only; original acquisition after resampling cannot be established from affine alone.'}
(O/'HEADER_CENSUS.json').write_text(json.dumps({'summary':summary,'records':rows},indent=2)+'\n');(O/'HEADER_READ_LEDGER.json').write_text(json.dumps(audit,indent=2)+'\n')
(O/'MRI_EXCLUDED.json').write_text(json.dumps([r for r in rows if r['modality_from_readme']=='MRI_unknown' and not r['eligible_header']],indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
if counts['MRI_unknown']['eligible_headers']<10:raise SystemExit('STOP: fewer than10 MRI volumes qualify')
