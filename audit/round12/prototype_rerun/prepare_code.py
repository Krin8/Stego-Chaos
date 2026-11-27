from pathlib import Path
import hashlib,json,datetime,ast
D=Path(__file__).resolve().parent;R=D.parents[2];P=R/'audit/round12'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prep=json.loads((D/'PREPARATION.json').read_text())
for rel,v in prep['sources'].items():assert sha(R/rel)==v['sha256'],rel
common=(P/'common.py').read_text().replace('ROOT=OUT.parents[1]','ROOT=OUT.parents[2]')
(D/'common.py').write_text(common)
(D/'v31_amended.py').write_bytes((P/'v31_amended.py').read_bytes())
(D/'calibration.py').write_bytes((P/'calibration.py').read_bytes())
s=(P/'stage_a_resume.py').read_text()
s=s.replace("assert read(OUT/'availability_after_recovery/gate.json')['passed']", "assert read(OUT/'STAGE_A_RESUME_AUTHORIZATION.json')['stage_a_nonlabel_inputs_resident']")
s=s.replace("for f in ['common.py','v31_amended.py']:verify(OUT/f,sm['files'][f])", "for f in ['common.py','v31_amended.py']:verify(OUT/'reference_code'/('audit__round12__'+f),sm['files'][f])")
s=s.replace("read(OUT/'partial_b12_manifest.json')", "read(ROOT/'audit/round12/partial_b12_manifest.json')")
s=s.replace("OUT/'stage_a_resume.py'", "OUT/'dense_stage_a.py'").replace("OUT/'stage_b_resume.py'", "OUT/'prototype_stage_a.py'")
s=s.replace("OUT/'STAGE_A_SEAL.json'", "OUT/'DENSE_STAGE_A_SEAL.json'")
(D/'dense_stage_a.py').write_text(s)
# Load E1 functions only, never execute its label-dependent or run-level code.
for source,names,target in [('audit/eagle_e1/preflight/panel.py',['patch','medoids','soft'],'prototype_helpers.py'),('audit/eagle_r2b/inherited.py',['inverse','guided','disk','finish'],'refinement_helpers.py')]:
 code=(R/source).read_text();tree=ast.parse(code);header='import numpy as np\nfrom scipy import ndimage as nd\n'
 blocks=[ast.get_source_segment(code,node) for name in names for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name]
 assert len(blocks)==len(names)
 (D/target).write_text(header+'\n\n'.join(blocks)+'\n')
mods=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),changes=['common ROOT adjusted one directory for isolated outputs; no inference formula changed','dense Stage A reads new authorization; authenticates immutable copied common/v31 source; reads original B12 manifest; component seal renamed, no scoring entry point','E1 patch/medoids/soft and R2b inverse/guided/disk/finish extracted verbatim using AST, avoiding original script execution'],sources={k:v['sha256'] for k,v in prep['sources'].items()},outputs={p.name:sha(p) for p in [D/x for x in ['common.py','v31_amended.py','calibration.py','dense_stage_a.py','prototype_helpers.py','refinement_helpers.py']]})
(D/'CODE_PREPARATION.json').write_text(json.dumps(mods,indent=2)+'\n')
with (D/'commands.txt').open('a') as f:f.write(mods['utc']+' | python3 audit/round12/prototype_rerun/prepare_code.py; copy/adapt output paths only; extract exact E1 functions without executing historical scripts\n')
