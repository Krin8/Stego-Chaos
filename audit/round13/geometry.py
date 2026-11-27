"""No-resampling orientation adapter. All geometry operates on trailing axes."""
import json
from pathlib import Path
import numpy as np
from legacy_geometry import canonical,native,sequence_from_metadata,map_ids
from metadata import directions
HERE=Path(__file__).resolve().parent

def tolerance():return json.loads((HERE/'orientation_contract.json').read_text())['max_angle_deg']

def orientation(iop):
 vectors,axes,angles=directions(iop)
 if max(angles)>tolerance()+1e-7:raise ValueError('Orientation exceeds declared angular tolerance')
 signs=[1 if v[ax]>0 else -1 for v,ax in zip(vectors,axes)];transpose=axes[0]==1
 return dict(transpose=transpose,flip_x=(signs[1] if transpose else signs[0])<0,flip_y=(signs[0] if transpose else signs[1])<0,iop=list(map(float,iop)),angles_deg=angles)

def affine_rule(affine_ras,shape):
 a=np.asarray(affine_ras,dtype=float)
 if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):raise ValueError('Invalid affine')
 if len(shape)!=3 or any(n<=0 for n in shape):raise ValueError('Only nonempty 3D input is supported')
 lps=np.diag([-1.,-1.,1.,1.])@a;mat=lps[:3,:3];spacing=np.linalg.norm(mat,axis=0)
 if min(spacing)<=0 or abs(np.linalg.det(mat))<1e-12:raise ValueError('Singular affine')
 v=mat/spacing
 if not np.allclose(v.T@v,np.eye(3),rtol=0,atol=.001):raise ValueError('Sheared/nonorthogonal affine unsupported; no resampling')
 axes=np.argmax(abs(v),axis=0).tolist()
 if len(set(axes))!=3:raise ValueError('Ambiguous nearest signed axes')
 angles=np.degrees(np.arccos(np.clip(np.max(abs(v),axis=0),0,1)))
 if max(angles)>tolerance()+1e-7:raise ValueError('Orientation exceeds declared angular tolerance')
 perm=[axes.index(i) for i in [2,1,0]];flip=[v[[2,1,0][j],i]<0 for j,i in enumerate(perm)]
 # Native voxel index = index_transform @ canonical (slice,row,column,1).
 t=np.zeros((4,4));t[3,3]=1
 for j,i in enumerate(perm):t[i,j]=-1 if flip[j] else 1;t[i,3]=shape[i]-1 if flip[j] else 0
 return dict(perm=perm,flip=list(map(bool,flip)),shape=list(shape),affine_ras=a.tolist(),affine_lps=lps.tolist(),canonical_index_to_native=t.tolist(),canonical_affine_lps=(lps@t).tolist(),angles_deg=angles.tolist(),spacing=spacing.tolist())

def to_canonical(a,rule):
 a=np.asarray(a);n=a.ndim-3;a=a.transpose(list(range(n))+[n+i for i in rule['perm']])
 for j,f in enumerate(rule['flip']):
  if f:a=np.flip(a,n+j)
 return np.ascontiguousarray(a)

def to_native(a,rule):
 a=np.asarray(a);n=a.ndim-3
 for j,f in enumerate(rule['flip']):
  if f:a=np.flip(a,n+j)
 return np.ascontiguousarray(a.transpose(list(range(n))+[n+int(i) for i in np.argsort(rule['perm'])]))

def load_nifti(path,documentation):
 import nibabel as nib
 seq=documentation.get('sequence')
 if seq not in ['CT','T1DUAL','T2SPIR'] or not documentation.get('source'):raise ValueError('Sequence must be explicitly documented; unknown sequences rejected')
 expected='HU' if seq=='CT' else 'CHAOS-compatible stored MR signal'
 if documentation.get('intensity_units')!=expected:raise ValueError('Unverified intensity convention')
 img=nib.load(str(path));unit=img.header.get_xyzt_units()[0]
 if unit!='mm':raise ValueError('Physical affine units must be explicitly mm')
 s,sc=img.get_sform(coded=True);q,qc=img.get_qform(coded=True)
 if not sc and not qc:raise ValueError('Coded affine required')
 if sc and qc and not np.allclose(s,q,rtol=0,atol=1e-4):raise ValueError('Conflicting qform/sform')
 rule=affine_rule(s if sc else q,img.shape)
 vox=img.get_fdata(dtype=np.float64) # applies NIfTI slope/intercept once; CT already HU
 if not np.isfinite(vox).all():raise ValueError('Nonfinite intensity')
 return to_canonical(vox,rule),rule

def save_native_prediction(path,prediction,rule):
 import nibabel as nib
 pred=to_native(prediction,rule).astype(np.uint8)
 img=nib.Nifti1Image(pred,np.asarray(rule['affine_ras']));img.header.set_xyzt_units('mm');img.set_sform(rule['affine_ras'],code=1);img.set_qform(None,code=0);nib.save(img,str(path))
