from support import *
m=json.loads((PARENT/'EVIDENCE_MANIFEST_ADDENDUM4.json').read_text())
for rel,h in m['outputs_sha256'].items():assert sha(PARENT/rel)==h,rel
for p,h in m['scratch_parity_lists_sha256'].items():assert sha(p)==h,p
j=lambda p:json.loads(p.read_text())
a=j(OUT/'N1_FRESH_DECISION_PARITY.json');e=j(OUT/'N1_BATCH_PARITY.json');f=j(OUT/'N2_FULL_PARITY.json');b=j(PARENT/'AMOS_CANDIDATE_PARITY.json');s=j(PARENT/'SYNTHETIC_PARITY.json');g=j(PARENT/'FEATURE_PARITY.json');cached=j(PARENT/'CHAOS_CACHED_PARITY.json')
gates={'a':a['pass'] and cached['a_patch_list']['pass'],'b':b['pass'],'c':s['c']['pass'],'e':e['pass'],'f':f['pass'],'g':g['pass'],'h':s['h']['pass']}
assert all(gates.values()),gates
files={str(p):sha(p) for p in [OUT/'AVAILABILITY.json',OUT/'N1_FRESH_DECISION_PARITY.json',OUT/'N1_BATCH_PARITY.json',OUT/'N2_FULL_PARITY.json',PARENT/'EVIDENCE_MANIFEST_ADDENDUM4.json']}
dump('ALL_GATES_PASS.json',{'gates':gates,'completed_evidence_hashes_unchanged':True,'evidence_sha256':files,'labels_opened':0,'authorized_next':'raw-input v2 Stage A rerun only; Stage B remains stopped'})
print(gates)
