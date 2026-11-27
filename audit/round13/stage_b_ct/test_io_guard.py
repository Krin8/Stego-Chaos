"""Synthetic ZIP label and packed prediction integration check; no external labels."""
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import nibabel as nib
import numpy as np
import run_ct as r

base=Path(__file__).resolve().parent
root=base/'synthetic_io'
root.mkdir(exist_ok=False)
(root/'label_receipts').mkdir()
r.OUT=root
r.ARCHIVE=root/'synthetic.zip'
r.PRED=root/'predictions'
r.PRED.mkdir()
case='amos_0001'
member='amos22/labelsTr/amos_0001.nii.gz'
affine=np.diag([-1.,1.,2.,1.])
labels=np.zeros((512,512,2),np.uint8)
labels[70:150,90:170,0]=6
labels[180:200,190:210,0]=1
image=nib.Nifti1Image(labels,affine)
image.header.set_xyzt_units('mm');image.set_qform(affine,code=1);image.set_sform(affine,code=1)
with zipfile.ZipFile(r.ARCHIVE,'w') as z:z.writestr(member,gzip.compress(image.to_bytes()))
rule=r.affine_rule(affine,labels.shape)
record=dict(slices=2,geometry=rule,attempt='case')
(r.PRED/'case').mkdir()
target=r.to_canonical(labels,rule)==6
seal={'files':{}}
for z in range(2):
 p=r.PRED/'case'/f'{z:04d}_A1.npz'
 np.savez_compressed(p,bits=np.packbits(target[z][None],axis=-1),shape=np.array([1,512,512]))
 seal['files'][f'case/{z:04d}_A1.npz']=r.sha(p)
accesses=r.install_guard({case:member})
with zipfile.ZipFile(r.ARCHIVE,'r') as archive:
 decoded,geometry=r.decode_label_once(archive,case,member,record,set(range(16)))
 assert np.array_equal(decoded,labels)
 try:archive.read(member)
 except RuntimeError:pass
 else:raise AssertionError('Repeated label access was not blocked')
 try:archive.read('amos22/labelsTr/amos_0501.nii.gz')
 except RuntimeError:pass
 else:raise AssertionError('MRI member was not blocked')
pred=r.load_prediction(record,'A1',seal)
a=r.counts_canonical(pred,target);b=r.counts_native(pred,decoded,affine,6)
assert np.array_equal(a,b) and r.metrics_a(a)=={'iou':1,'dice':1}
assert accesses=={member:1}
r.write_json(root/'RESULT.json',dict(passed=True,synthetic_label_opens=1,external_label_opens=0,
 label_decode_roundtrip=True,packed_prediction_roundtrip=True,scorer_counts_equal=True,
 repeated_member_blocked=True,MRI_member_blocked=True))
print('PASS synthetic ZIP IO, packed predictions, single-read guard and MRI guard')
