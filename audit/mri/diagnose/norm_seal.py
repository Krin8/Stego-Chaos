from helpers import *
R=guard('A');d=OUT/'normalization';outputs={};scripts={f.name:sha(f) for f in [OUT/'helpers.py',OUT/'norm_helpers.py',OUT/'norm_stage_a.py',OUT/'norm_stage_b.py']}
for seq in ('T1DUAL','T2SPIR'):
 seal=read(d/seq/'stageA_seal.json')
 for name,h in seal['scripts'].items():assert sha(OUT/name)==h
 for name,h in seal['outputs'].items():assert sha(d/name)==h;outputs[name]=h
 outputs[f'{seq}/stageA_seal.json']=sha(d/seq/'stageA_seal.json')
for name in ('PROTOCOL.json','patient_bounds.json','image_records.json','fixed_slices.json'):outputs[name]=sha(d/name)
dump(d/'stageA_manifest.json',dict(timestamp=stamp(),scripts=scripts,outputs=outputs,labels_read=False,declaration_sha256=sha(OUT/'DECLARED.md')));print(sha(d/'stageA_manifest.json'))
