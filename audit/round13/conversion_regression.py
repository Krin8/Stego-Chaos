"""Three adjacent CHAOS DICOM slices to NIfTI, same entry, no ground truth."""
from runtime import OUT,ROOT,install,sha,stamp
import json
fixtures=json.loads((OUT/'CHAOS_TIMING_FIXTURES.json').read_text());selected=[]
for group in fixtures:
    mid=len(group['slices'])//2
    selected.append((group,group['slices'][mid-1:mid+2]))
install('conversion_regression_attempt2',[r['dicom'] for _,part in selected for r in part])
import numpy as np,nibabel as nib,pydicom
from geometry import canonical,orientation,load_nifti,to_native,to_canonical
from external_eval_v32 import Runner,prepare
folder=OUT/'conversion_regression';folder.mkdir(exist_ok=False)
runner=Runner();rows=[];rejected_nonuniform=[]
for group,part in selected:
    seq=group['sequence'];pid=group['patient'];datasets=[pydicom.dcmread(r['dicom']) for r in part]
    values=[]
    for ds in datasets:
        a=ds.pixel_array.astype(np.float64)
        if seq=='CT':a=a*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
        values.append(a)
    ds=datasets[0];iop=np.asarray(ds.ImageOrientationPatient,float);spacing=np.asarray(ds.PixelSpacing,float)
    ipp=np.array([d.ImagePositionPatient for d in datasets],float);delta=ipp[1]-ipp[0]
    nonuniform=not np.allclose(ipp[2]-ipp[1],delta,atol=1e-4)
    if nonuniform:
        rejected_nonuniform.append(dict(sequence=seq,patient=pid,successive_displacements=[delta.tolist(),(ipp[2]-ipp[1]).tolist()],action='Reject multi-slice affine fixture; test central single-slice volume without resampling'))
        ds=datasets[1];ipp=ipp[1:2];delta=np.cross(iop[:3],iop[3:])*float(ds.SliceThickness)
    lps=np.eye(4);lps[:3,0]=iop[3:]*spacing[0];lps[:3,1]=iop[:3]*spacing[1];lps[:3,2]=delta;lps[:3,3]=ipp[0]
    ras=np.diag([-1,-1,1,1])@lps;volume=np.stack([values[1]] if nonuniform else values,axis=2)
    path=folder/f'{seq}_{pid}.nii.gz';image=nib.Nifti1Image(volume,ras);image.header.set_xyzt_units('mm');image.set_sform(ras,1);image.set_qform(None,0);nib.save(image,path)
    vox,rule=load_nifti(path,dict(sequence=seq,source='CHAOS documented DICOM metadata',intensity_units='HU' if seq=='CT' else 'CHAOS-compatible stored MR signal'))
    center=canonical(values[1],orientation(datasets[1].ImageOrientationPatient));vi=0 if nonuniform else 1;assert np.array_equal(vox[vi],center)
    p1,r1=prepare(center,seq);p2,r2=prepare(vox[vi],seq);assert np.array_equal(p1,p2) and r1==r2
    pred,soft,im,rec,tm=runner.run_slice(vox[vi],seq)
    for arm,mask in pred.items():
        original=OUT/'timing'/seq/pid/f"{len(group['slices'])//2:04d}_{arm}.npz"
        with np.load(original,allow_pickle=False) as f:
            shape=tuple(f['shape']);old=np.unpackbits(f['bits'],axis=-1)[...,:shape[-1]].reshape(shape)
        error=int(np.count_nonzero(mask!=old));assert error==0,(seq,pid,arm,error)
        # Check native inverse of a synthetic three-slice predicted field.
        can=np.stack([mask] if nonuniform else [mask,mask,mask],axis=-3);assert np.array_equal(to_canonical(to_native(can,rule),rule),can)
        rows.append(dict(sequence=seq,patient=pid,arm=arm,input_max_abs_error=float(abs(p1-p2).max()),prediction_pixel_difference=error,nifti_sha256=sha(path),reference_prediction_sha256=sha(original),native_inverse_exact=True))
    print('CONVERSION_PASS',seq,pid,stamp(),flush=True)
(OUT/'CONVERSION_REGRESSION.json').write_text(json.dumps(dict(passed=True,producer='conversion_regression.py',rows=rows,rejected_nonuniform_fixtures=rejected_nonuniform,real_label_opens=0,external_image_opens=0),indent=2)+'\n')
