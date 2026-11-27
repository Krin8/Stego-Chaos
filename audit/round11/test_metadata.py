from runtime import *
install('metadata_tests')
import csv,ast,subprocess
from types import SimpleNamespace
from metadata import sequence_from_metadata
rules=json.loads((OUT/'CHAOS_DRY_RUN_IMAGES.json').read_text())['sequence_rules'];tests=[]
for r in rules:
 assert sequence_from_metadata(SimpleNamespace(Modality='MR',**r['equals']),rules)==r['sequence'];tests.append(r['sequence']+'_exact')
for val in ['T1DUAL_OutPhase','unknown','T1DUAL_inphase']:
 try:sequence_from_metadata(SimpleNamespace(Modality='MR',ProtocolName=val),rules)
 except ValueError:tests.append(val+'_rejected')
 else:raise AssertionError(val)
assert sequence_from_metadata(SimpleNamespace(Modality='CT',ProtocolName='T2SPIR'),rules)=='CT';tests.append('CT_modality_precedes_protocol')
node=ast.parse((OUT/'metadata.py').read_text());fn=next(x for x in node.body if isinstance(x,ast.FunctionDef) and x.name=='header')
call=next(x for x in ast.walk(fn) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='dcmread')
kw={k.arg:ast.unparse(k.value) for k in call.keywords};assert kw['stop_before_pixels']=='True' and kw['specific_tags']=='TAGS'
assert not any(isinstance(x,ast.Attribute) and x.attr in ['pixel_array','PixelData'] for x in ast.walk(ast.parse((OUT/'feasibility.py').read_text())))
(OUT/'METADATA_TESTS.json').write_text(json.dumps(dict(passed=True,tests=tests,header_call=kw,no_pixel_array_access_in_feasibility=True),indent=2)+'\n')
# Exercise the documented CSV route using metadata already collected, no extra image IO.
rows=[]
for i,r in enumerate(rules):rows.append(dict(Modality='MR',patient='synthetic',series_uid='doc'+str(i),documentation_source='Round10 exact CHAOS signature, synthetic documentation example',**r['equals']))
rows.append(dict(Modality='CT',patient='synthetic',series_uid='docCT',documentation_source='CHAOS Modality tag',SeriesDescription='',ProtocolName='',SequenceName='',ImageType=''))
rows.append(dict(rows[0],series_uid='docUnknown',ProtocolName='UNKNOWN'))
with (OUT/'DOCUMENTATION_EXAMPLE.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Exact signatures and fail-closed tests passed; CSV example written')
