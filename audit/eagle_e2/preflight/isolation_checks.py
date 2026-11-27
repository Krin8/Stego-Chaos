from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
results={}
for key,path in [('original_validation','/dummy/val/images/test.png'),('ground_truth','/dummy/scoring_masks_224.npy'),('heldout_teacher',str(A/'eagle_r4/grid'/f'{HELD[0]:04}.npz'))]:
 try:sys.audit('open',path,'r',0)
 except PermissionError:results[key]='blocked before open'
 else:raise AssertionError(key)
a=Rows(A/'improve/B2_448_features.npy',FIT)
try:a[HELD[0]]
except AssertionError:results['heldout_in_fit_features']='blocked before payload read'
else:raise AssertionError('heldout allowed')
try:sys.audit('socket.connect',None,('example.invalid',443))
except PermissionError:results['network']='blocked before connection'
else:raise AssertionError('network allowed')
results.update(label_payload_reads=0,network_connections=0,utc=stamp());put(PF/'isolation_checks.json',results);print(results)
