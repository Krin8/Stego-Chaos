from runtime import *
install('parity')
import numpy as np,nibabel as nib
from geometry import to_canonical
folder=OUT/'dry_run_001';seal=json.loads((folder/'STAGE_A_SEAL.json').read_text())
for rel,h in seal['files'].items():assert sha(folder/rel)==h,rel
records=json.loads((folder/'records.json').read_text());results=[]
for i,seq in [(0,'CT'),(2,'T1DUAL'),(4,'T2SPIR')]:
 a=np.load(folder/f'{i:03d}_preprocessed.npy',allow_pickle=False)[1];b=np.load(folder/f'{i+1:03d}_preprocessed.npy',allow_pickle=False)[0]
 assert np.array_equal(a,b),seq
 p=np.load(folder/f'{i:03d}_probabilities.npy',allow_pickle=False)[1];q=np.load(folder/f'{i+1:03d}_probabilities.npy',allow_pickle=False)[0]
 err=float(np.max(abs(p-q)));assert err<=1e-6
 for arm in ['base','shift']:
  a=np.load(folder/f'{i:03d}_{arm}_canonical.npy',allow_pickle=False);b=np.load(folder/f'{i+1:03d}_{arm}_canonical.npy',allow_pickle=False)
  assert np.array_equal(a[:,:,1],b[:,:,0]),(seq,arm)
  native_array=np.load(folder/f'{i:03d}_{arm}_native.npy',allow_pickle=False)
  assert np.array_equal(to_canonical(native_array,records[i]['orientation']),a)
  for method in range(2):
   for j,organ in enumerate(['liver','right_kidney','left_kidney','spleen']):
    ni=nib.load(folder/f'{i:03d}_{arm}_{method}_{organ}.nii.gz')
    assert np.array_equal(np.asarray(ni.dataobj),native_array[method,j])
    assert np.allclose(ni.affine,records[i]['orientation']['affine_ras'],rtol=0,atol=1e-6)
  results.append(dict(sequence=seq,arm=arm,input_exact=True,probability_max_abs_error=err,differing_mask_pixels=0,all_four_organs_and_both_hard_F1=True,native_inverse_exact=True))
(OUT/'PARITY.json').write_text(json.dumps(dict(passed=True,producer='verify_parity.py',stageA_seal_sha256=sha(folder/'STAGE_A_SEAL.json'),probability_tolerance=1e-6,results=results,label_opens=0),indent=2)+'\n')
print(json.dumps(results,indent=2))
