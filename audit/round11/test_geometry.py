from runtime import *
install('geometry_tests')
import itertools,numpy as np,nibabel as nib
from geometry import affine_rule,to_canonical,to_native,load_nifti,save_native_prediction,orientation,tolerance
folder=OUT/'synthetic';folder.mkdir(exist_ok=False)
passed=[];failclosed=[];dims=[5,7,3];spacing=[.7,1.3,4.2];expected=np.indices((3,7,5));expected=(expected[2]+10*expected[1]+100*expected[0]).astype(np.float64)
for perm in itertools.permutations(range(3)):
 for signs in itertools.product([-1,1],repeat=3):
  shape=[dims[j] for j in perm];coords=np.indices(shape);world=[None]*3;aff=np.eye(4);aff[:3,:3]=0;aff[:3,3]=[30,-40,100]
  for i,j in enumerate(perm):
   world[j]=coords[i] if signs[i]>0 else dims[j]-1-coords[i]
   aff[j,i]=signs[i]*spacing[j]
   if signs[i]<0:aff[j,3]+=(dims[j]-1)*spacing[j]
  vox=world[0]+10*world[1]+100*world[2];ras=np.diag([-1,-1,1,1])@aff
  name='p'+''.join(map(str,perm))+'_s'+''.join('p' if s>0 else 'm' for s in signs)
  path=folder/(name+'.nii.gz');img=nib.Nifti1Image(vox.astype(np.float64),ras);img.header.set_xyzt_units('mm');img.set_sform(ras,1);img.set_qform(None,0);nib.save(img,path)
  data,rule=load_nifti(path,dict(sequence='CT',intensity_units='HU',source='synthetic test'))
  assert np.array_equal(data,expected),name
  assert np.array_equal(to_native(data,rule),vox)
  multi=np.stack([data,data+1]);assert np.array_equal(to_canonical(to_native(multi,rule),rule),multi)
  pt=np.array([2,3,4,1]);assert np.allclose(np.asarray(rule['affine_lps'])@np.asarray(rule['canonical_index_to_native'])@pt,np.asarray(rule['canonical_affine_lps'])@pt)
  # Actual binary prediction inverse, no label content.
  pred=data>120;out=folder/(name+'_prediction.nii.gz');save_native_prediction(out,pred,rule)
  read=nib.load(out);assert np.array_equal(np.asarray(read.dataobj),(vox>120).astype(np.uint8));assert np.allclose(read.affine,ras,atol=1e-4)
  passed.append(name)

def reject(name,fn):
 try:fn()
 except ValueError:failclosed.append(name)
 else:raise AssertionError(name+' should reject')
ang=np.deg2rad(tolerance()+.1);rot=np.array([[1,0,0],[0,np.cos(ang),-np.sin(ang)],[0,np.sin(ang),np.cos(ang)]])
a=np.eye(4);a[:3,:3]=rot
reject('over_tolerance_affine',lambda:affine_rule(a,[3,4,5]))
reject('over_tolerance_dicom',lambda:orientation([1,0,0,0,np.cos(ang),np.sin(ang)]))
a=np.eye(4);a[0,1]=.1;reject('shear',lambda:affine_rule(a,[3,4,5]))
reject('4D',lambda:affine_rule(np.eye(4),[3,4,5,2]));a=np.zeros((4,4));reject('singular',lambda:affine_rule(a,[3,4,5]))
path=folder/'bad.nii';img=nib.Nifti1Image(np.zeros((3,4,5)),np.eye(4));nib.save(img,path)
reject('unknown_units',lambda:load_nifti(path,dict(sequence='CT',source='test',intensity_units='HU')))
reject('unknown_sequence',lambda:load_nifti(path,dict(sequence='unknown',source='test',intensity_units='HU')))
reject('missing_HU_evidence',lambda:load_nifti(path,dict(sequence='CT',source='test',intensity_units='stored pixels')))
img.header.set_xyzt_units('mm');img.set_sform(np.eye(4),1);q=np.eye(4);q[0,3]=1;img.set_qform(q,1);nib.save(img,path)
reject('conflicting_affines',lambda:load_nifti(path,dict(sequence='CT',source='test',intensity_units='HU')))
# NIfTI scaling once, before CT window. No second HU rescaling.
img=nib.Nifti1Image(np.ones((3,4,5),dtype=np.int16)*5,np.eye(4));img.header.set_xyzt_units('mm');img.header.set_slope_inter(2,-10);img.set_qform(None,0);nib.save(img,path)
z,_=load_nifti(path,dict(sequence='CT',source='test',intensity_units='HU'));assert np.array_equal(z,np.zeros_like(z))
survey=json.loads((OUT/'HEADER_SURVEY.json').read_text());worst=max(survey['header_records'],key=lambda r:max(r['angles_deg'].values()));tr=orientation(worst['iop'])
(OUT/'GEOMETRY_TESTS.json').write_text(json.dumps(dict(passed=True,permutations=passed,negative_cases=failclosed,HU_scaling_once=True,most_tilted_header={'path':worst['path'],'angles_deg':worst['angles_deg'],'accepted':True},label_opens=0),indent=2)+'\n')
print('PASS',len(passed),'permutations;',len(failclosed),'rejections; HU scaling once; worst-angle header accepted')
