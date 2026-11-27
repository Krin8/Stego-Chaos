from helpers import *
R=guard('A');outputs={};deps={};scripts={n:sha(OUT/n) for n in ['helpers.py','mask_rule.py','stage_a.py','stage_b.py','diagnostics.py','run_stage_a.py','seal.py']}
for seq in ['T1DUAL','T2SPIR']:
 for arm in ['original_crop_all','original_crop_body','full_frame_all','full_frame_body']+(['repair_full_body'] if seq=='T2SPIR' else []):
  folder=OUT/seq/arm;v=read(folder/'stageA_seal.json')
  for n,h in v['scripts'].items():assert sha(OUT/n)==h,n
  for n,h in v['outputs'].items():assert sha(OUT/n)==h,n;outputs[n]=h
  for n,h in v['dependencies'].items():
   if n in deps:assert deps[n]==h
   else:assert sha(Path(n))==h,n;deps[n]=h
  outputs[str((folder/'stageA_seal.json').relative_to(OUT))]=sha(folder/'stageA_seal.json')
for n in ['DECLARED.md','MASK_DECISION.json','mask_inspection.json']:outputs[n]=sha(OUT/n)
for n,h in read(OUT/'mask_inspection.json')['figures'].items():assert sha(OUT/n)==h;outputs[n]=h
dump(OUT/'stageA_manifest.json',dict(timestamp=stamp(),labels_read=False,outputs=outputs,dependencies=deps,scripts=scripts));print(sha(OUT/'stageA_manifest.json'))
