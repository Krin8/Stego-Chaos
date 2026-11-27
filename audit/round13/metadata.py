"""Header-only helpers. Pixel Data is excluded from dcmread and never decoded."""
from pathlib import Path
import numpy as np
import pydicom
from legacy_geometry import sequence_from_metadata
TAGS=['Modality','PatientID','SeriesInstanceUID','SOPInstanceUID','ImageOrientationPatient','ImagePositionPatient','PixelSpacing','Rows','Columns','SeriesDescription','ProtocolName','SequenceName','ImageType','RescaleSlope','RescaleIntercept','NumberOfFrames']
def image_paths(root):
 root=Path(root)
 # Directory enumeration does not open annotation files. Reject annotation paths.
 return sorted(p for p in root.rglob('*.dcm') if not any(x.lower() in ('ground','labels','masks','outphase') for x in p.parts))
def header(path):
 ds=pydicom.dcmread(path,stop_before_pixels=True,specific_tags=TAGS)
 assert 'PixelData' not in ds
 return ds

def directions(iop):
 a=np.asarray(iop,dtype=float)
 if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError('Missing/invalid IOP')
 c,r=a[:3],a[3:]
 if abs(np.linalg.norm(c)-1)>1e-3 or abs(np.linalg.norm(r)-1)>1e-3:raise ValueError('Nonunit IOP')
 c=c/np.linalg.norm(c);r=r/np.linalg.norm(r)
 if abs(c@r)>1e-3:raise ValueError('Nonorthogonal IOP')
 n=np.cross(c,r);n/=np.linalg.norm(n)
 vectors=[c,r,n];axes=[int(np.argmax(abs(v))) for v in vectors]
 if len(set(axes))!=3 or axes[2]!=2:raise ValueError('Nonaxial or ambiguous IOP')
 angles=[float(np.degrees(np.arccos(np.clip(max(abs(v)),0,1)))) for v in vectors]
 return vectors,axes,angles

def record(path):
 ds=header(path)
 d={'path':str(Path(path).resolve()),'patient':str(ds.PatientID),'series_uid':str(ds.SeriesInstanceUID),'sop_uid':str(ds.SOPInstanceUID),'modality':str(ds.Modality),'fields':{k:str(getattr(ds,k,'')) for k in ['SeriesDescription','ProtocolName','SequenceName','ImageType']},'shape':[int(ds.Rows),int(ds.Columns)],'iop':list(map(float,ds.ImageOrientationPatient)),'ipp':list(map(float,ds.ImagePositionPatient)),'spacing':list(map(float,ds.PixelSpacing))}
 vectors,axes,angles=directions(d['iop']);d.update(angles_deg=dict(column=angles[0],row=angles[1],normal=angles[2]),nearest_axes=axes)
 return d,ds
