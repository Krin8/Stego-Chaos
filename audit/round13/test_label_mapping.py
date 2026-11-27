from runtime import OUT,install,sha
install('synthetic_label_mapping')
import numpy as np,nibabel as nib,itertools,json
from geometry import affine_rule,to_canonical,to_native,map_ids
# Synthetic integers only. No real label file read.
a=np.arange(16,dtype=np.uint8).reshape(2,2,4);mapping={'liver':[6],'right_kidney':[2],'left_kidney':[3],'spleen':[1]};bg=[0,4,5,7,8,9,10,11,12,13,14,15]
m,valid=map_ids(a,mapping,background=bg)
for organ,ids in mapping.items():assert np.array_equal(m[organ],a==ids[0])
assert valid.all()
negative=[]
for name,arr,mp in [('unknown_id',np.array([99]),mapping),('duplicate_id',a,{'liver':[6],'spleen':[6]}),('float_labels',a.astype(float),mapping)]:
 try:map_ids(arr,mp,background=bg)
 except ValueError:negative.append(name)
 else:raise AssertionError(name)
passed=0
for perm in itertools.permutations(range(3)):
 for signs in itertools.product([-1,1],repeat=3):
  aff=np.eye(4);aff[:3,:3]=0
  for j,world in enumerate(perm):aff[world,j]=signs[j]
  rule=affine_rule(aff,a.shape);can=to_canonical(a,rule);assert np.array_equal(to_native(can,rule),a)
  cm,_=map_ids(can,mapping,background=bg)
  for organ in mapping:assert np.array_equal(to_native(cm[organ],rule),m[organ])
  passed+=1
p=OUT/'synthetic'/'synthetic_label_volume.nii.gz';img=nib.Nifti1Image(a,np.eye(4));img.header.set_xyzt_units('mm');nib.save(img,p)
result=dict(passed=True,synthetic_only=True,real_label_opens=0,orientation_mapping_cases=passed,negative_cases=negative,mapping=mapping,non_target_ids_as_background=bg,synthetic_volume_sha256=sha(p))
(OUT/'LABEL_MAPPING_TESTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
