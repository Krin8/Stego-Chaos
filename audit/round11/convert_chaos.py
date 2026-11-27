"""Image-only conversion of predeclared patient-1 three-slice subvolumes."""
from runtime import *
survey=json.loads((OUT/'HEADER_SURVEY.json').read_text());selected=[]
# Choose only by metadata: physical center, patient 1, one series per sequence.
import math
for seq in ['CT','T1DUAL','T2SPIR']:
 rr=[r for r in survey['header_records'] if r['sequence']==seq and r['patient']=='1']
 c,r=rr[0]['iop'][:3],rr[0]['iop'][3:];n=[c[1]*r[2]-c[2]*r[1],c[2]*r[0]-c[0]*r[2],c[0]*r[1]-c[1]*r[0]]
 rr.sort(key=lambda r:sum(a*b for a,b in zip(r['ipp'],n)));mid=len(rr)//2;selected.append((seq,rr[mid-1:mid+2]))
install('conversion',[r['path'] for _,rr in selected for r in rr])
import numpy as np,pydicom,nibabel as nib
from geometry import load_nifti,orientation,canonical
folder=OUT/'chaos_nifti';folder.mkdir(exist_ok=False);jobs=[];checks=[]
for seq,rr in selected:
 ds=[pydicom.dcmread(r['path']) for r in rr]
 assert len({str(d.SeriesInstanceUID) for d in ds})==1
 assert all(np.allclose(d.ImageOrientationPatient,ds[0].ImageOrientationPatient,atol=1e-5,rtol=0) for d in ds)
 pos=np.array([r['ipp'] for r in rr]);step=pos[1]-pos[0];assert np.linalg.norm(step)>0;assert np.allclose(pos[2]-pos[1],step,atol=1e-4,rtol=0)
 values=[]
 for d in ds:
  a=d.pixel_array.astype(np.float32)
  if seq=='CT':a=a*float(d.RescaleSlope)+float(d.RescaleIntercept)
  values.append(a)
 vox=np.stack([a.T for a in values],axis=2)
 c=np.asarray(ds[0].ImageOrientationPatient[:3]);r=np.asarray(ds[0].ImageOrientationPatient[3:]);sp=np.array(ds[0].PixelSpacing,float)
 lps=np.eye(4);lps[:3,0]=c*sp[1];lps[:3,1]=r*sp[0];lps[:3,2]=step;lps[:3,3]=pos[0];ras=np.diag([-1,-1,1,1])@lps
 image=nib.Nifti1Image(vox,ras);image.header.set_xyzt_units('mm');image.set_sform(ras,1);image.set_qform(None,0)
 path=folder/(seq+'_patient1_three_slices.nii.gz');nib.save(image,path)
 documentation=dict(sequence=seq,source='CHAOS exact DICOM signatures; conversion from recorded source SOPs',intensity_units='HU' if seq=='CT' else 'CHAOS-compatible stored MR signal')
 can,rule=load_nifti(path,documentation);tr=orientation(rr[1]['iop']);assert np.array_equal(can[1],canonical(values[1],tr))
 checks.append(dict(sequence=seq,shape=list(vox.shape),middle_slice_exact=True,affine_ras=ras.tolist(),native_geometry_max_abs_error=float(np.max(abs(np.array(rule['affine_ras'])-ras))),dicoms=[dict(path=r['path'],sha256=sha(r['path']),sop_uid=r['sop_uid']) for r in rr]))
 jobs.append(dict(kind='nifti',sequence=seq,path=str(path),sha256=sha(path),documentation=documentation))
 jobs.append(dict(kind='dicom',sequence=seq,path=rr[1]['path'],sha256=sha(rr[1]['path'])))
(OUT/'CONVERSION_CHECKS.json').write_text(json.dumps(checks,indent=2)+'\n')
(OUT/'CHAOS_CONVERTED_IMAGES.json').write_text(json.dumps(dict(scope='CHAOS_DEVELOPMENT_ONLY',images=jobs,sequence_rules=json.loads((OUT/'CHAOS_DRY_RUN_IMAGES.json').read_text())['sequence_rules']),indent=2)+'\n')
print('Converted three 3-slice volumes; all central intensities exactly match DICOM; labels closed')
