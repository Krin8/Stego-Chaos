"""Prospective orientation and label-ID adapter; no label file IO."""
import numpy as np
ORGANS=('liver','right_kidney','left_kidney','spleen')
def orientation(iop,tol=.001):
 a=np.asarray(iop,dtype=float)
 if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError('Missing/invalid ImageOrientationPatient')
 c,r=a[:3],a[3:];axes=[];signs=[]
 for v in (c,r):
  axis=int(np.argmax(np.abs(v)));sgn=1 if v[axis]>=0 else -1;target=np.zeros(3);target[axis]=sgn
  if axis==2 or not np.allclose(v,target,rtol=0,atol=tol):raise ValueError('Oblique/non-axial orientation unsupported; no resampling declared')
  axes.append(axis);signs.append(sgn)
 if axes[0]==axes[1]:raise ValueError('Nonorthogonal orientation')
 transpose=axes[0]==1
 return dict(transpose=transpose,flip_x=(signs[1] if transpose else signs[0])<0,flip_y=(signs[0] if transpose else signs[1])<0,iop=a.tolist())
def canonical(a,rule):
 a=np.asarray(a)
 if rule['transpose']:a=np.swapaxes(a,-2,-1)
 if rule['flip_y']:a=np.flip(a,-2)
 if rule['flip_x']:a=np.flip(a,-1)
 return np.ascontiguousarray(a)
def native(a,rule):
 if rule['flip_x']:a=np.flip(a,-1)
 if rule['flip_y']:a=np.flip(a,-2)
 if rule['transpose']:a=np.swapaxes(a,-2,-1)
 return np.ascontiguousarray(a)
def map_ids(a,mapping,background=(0,),ignore=()):
 a=np.asarray(a)
 if not np.issubdtype(a.dtype,np.integer):raise ValueError('Integer label IDs required')
 if not set(mapping).issubset(ORGANS) or not mapping:raise ValueError('Unknown/missing organ names')
 seen=set();out={}
 for organ,ids in mapping.items():
  if not ids or any(type(i) is not int for i in ids):raise ValueError('Explicit integer ID list required')
  if len(set(ids))!=len(ids) or seen.intersection(ids):raise ValueError('Duplicate organ label IDs')
  seen.update(ids);out[organ]=np.isin(a,ids)
 bg=set(background);ig=set(ignore)
 if seen&(bg|ig) or bg&ig:raise ValueError('Overlapping background/ignore/organ IDs')
 unknown=set(np.unique(a).tolist())-seen-bg-ig
 if unknown:raise ValueError('Undeclared label IDs: '+str(sorted(unknown)))
 return out,~np.isin(a,list(ig))
def sequence_from_metadata(ds,rules):
 """Use exact USER-frozen metadata signatures; no image-dependent inference."""
 modality=str(getattr(ds,'Modality','')).upper()
 if modality=='CT':return 'CT'
 if modality!='MR':raise ValueError('Unsupported modality')
 fields=['SeriesDescription','ProtocolName','SequenceName','ImageType']
 vals={k:str(getattr(ds,k,'')) for k in fields}
 compact=' '.join(vals.values()).lower().replace('-','').replace('_','').replace(' ','')
 if any(t in compact for t in ['outphase','outofphase','opposedphase']):raise ValueError('Out-phase excluded')
 matches=[]
 for rule in rules:
  required=rule['equals']
  if not required or not set(required).issubset(fields):raise ValueError('Invalid metadata signature')
  if all(vals[k]==v for k,v in required.items()):matches.append(rule['sequence'])
 if len(matches)!=1 or matches[0] not in ('T1DUAL','T2SPIR'):raise ValueError('Unknown or contradictory MRI sequence: no fallback prediction')
 return matches[0]
