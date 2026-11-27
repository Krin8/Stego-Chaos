"""Hash all relied-on project inputs and diagnostic outputs; verify originals unchanged."""
from pathlib import Path
import datetime
import hashlib
import json
import sys

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
assert json.loads((OUT/'h2_completed.json').read_text())['source_unchanged']
assert (OUT/'h2_readout.json').exists()
claimed={};reads=set();conflicts=[];ledger={}
for p in sorted(OUT.glob('*_provenance.json')):
    d=json.loads(p.read_text())
    reads.update(d.get('project_files_opened',[]))
    ledger[p.name]=[n for n in d.get('project_files_opened',[]) if 'scoring_masks' in n or 'train_patch_labels' in n or '/Ground/' in n or '/labels/' in n]
    for name,v in d.get('inputs',{}).items():
        if name.startswith('audit/eagle_diag/'):continue
        if name in claimed and claimed[name]['sha256']!=v['sha256']:conflicts.append(name)
        claimed[name]=v
assert not conflicts,conflicts
(OUT/'label_ledger.json').write_text(json.dumps(dict(
    note='This includes the derived train_patch_labels.npz cache. The older per-script label_arrays_opened convenience field detects source mask paths only; it must not be interpreted as zero label use when derived labels were read. Full project_files_opened lists and explicit script labels fields are authoritative.',
    labels_by_script=ledger,gradient_training_label_access='h2_ablation.py enforced labels_closed for both runs; no source or derived label array opened',
    split_policy='Train labels: mappings, purity, train readouts only. Validation labels: requested scoring/oracle diagnostics and fixed figures only; no hyperparameter/design selection.'),indent=2)+'\n')
input_names=set(claimed)|{n for n in reads if not n.startswith('audit/eagle_diag/')}
inputs={};missing=[]
for n in sorted(input_names):
    p=Path(n) if Path(n).is_absolute() else ROOT/n
    if not p.is_file():missing.append(n);continue
    value=dict(bytes=p.stat().st_size,sha256=sha(p))
    if n in claimed:assert value['sha256']==claimed[n]['sha256'],('Input changed',n)
    inputs[n]=value
    if len(inputs)%250==0:print('Hashed inputs',len(inputs),flush=True)
# The wrapper appends its exit status after this process ends, so the transport
# output log cannot be sealed here. A separate final log hash is written later.
excluded={'MANIFEST.json','MANIFEST.sha256','transport_logs.sha256','command_outputs.txt','h2.lock'}
outputs={}
for p in sorted(OUT.rglob('*')):
    if not p.is_file() or p.name in excluded:continue
    outputs[str(p.relative_to(OUT))]=dict(bytes=p.stat().st_size,sha256=sha(p))
manifest=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    purpose='EAGLE CT diagnosis; all pipeline fixes proposed only',
    inputs=inputs,outputs=outputs,explicit_input_hashes_verified_unchanged=len(claimed),
    read_paths_unavailable_at_seal=missing,exclusions=sorted(excluded),
    note='Input reads include Python imports and metadata as well as data. Label arrays shared by train/val are identified at file level; scripts and report identify the indexed split. commands.txt is sealed; final command_outputs.txt hash is in transport_logs.sha256.')
(OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
digest=sha(OUT/'MANIFEST.json');(OUT/'MANIFEST.sha256').write_text(digest+'  MANIFEST.json\n')
print('Sealed',len(inputs),'inputs,',len(outputs),'outputs; explicitly verified unchanged',len(claimed),'manifest',digest,flush=True)
