from helpers import *
R=guard('A');outputs={};scripts={f.name:sha(f) for f in [OUT/'helpers.py',OUT/'full_helpers.py',OUT/'stage_a.py',OUT/'stage_b.py']}
for seq in ('T1DUAL','T2SPIR'):
 seal=read(OUT/seq/'stageA_seal.json')
 for name,h in seal['scripts'].items():assert sha(OUT/name)==h
 for name,h in seal['outputs'].items():assert sha(OUT/name)==h;outputs[name]=h
 outputs[f'{seq}/stageA_seal.json']=sha(OUT/seq/'stageA_seal.json')
for name in ('PROTOCOL.json','DECLARED.md','image_records.json','fixed_slices.json'):outputs[name]=sha(OUT/name)
dump(OUT/'stageA_manifest.json',dict(timestamp=stamp(),outputs=outputs,scripts=scripts,labels_read=False));print(sha(OUT/'stageA_manifest.json'))
