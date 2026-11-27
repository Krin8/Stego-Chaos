from common import *
R,B=guard('A');outputs={};scripts={p.name:sha(p) for p in OUT.glob('*.py')}
for seq in ('T1DUAL','T2SPIR'):
 p=OUT/seq/'stageA_seal.json';v=read(p);assert v['scripts']==scripts
 for name,h in v['outputs'].items():assert sha(OUT/name)==h;outputs[name]=h
 outputs[str(p.relative_to(OUT))]=sha(p)
for name in ('PROTOCOL.json','AMENDMENTS.md','image_records.json','fixed_slices.json','checks.json'):outputs[name]=sha(OUT/name)
dump(OUT/'stageA_manifest.json',dict(timestamp=stamp(),labels_read=False,scripts=scripts,outputs=outputs))
print('GLOBAL_SEAL',stamp(),sha(OUT/'stageA_manifest.json'))
