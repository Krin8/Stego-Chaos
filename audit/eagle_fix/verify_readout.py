"""Reproduce the corrected prior train-only code-AUC diagnostics."""
from readout import *
from src_eagle.utils import load_config
plan,records,target,score_fn=context()
codes=array('audit/eagle_diag/sample_codes.npy');cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'))
result=code_metrics(codes,plan,records,target,cfg)
old=read('audit/eagle_diag/affinity_results.json')['results']['codes']
result['prior_intra']=old['intra']['auc'];result['prior_random']=old['random']['auc']
result['max_auc_difference']=max(abs(result[k]-result['prior_'+k]) for k in ['intra','random'])
assert result['max_auc_difference']<1e-6,result
try:target[1869]
except PermissionError:result['validation_row_rejected']=True
else:raise AssertionError('Validation row access was not rejected')
result['training_rows_read']=len(target.values)
result['labels']='Training rows only, explicit byte ranges recorded in provenance'
dump('readout_verification.json',result);print(json.dumps(result,indent=2))
