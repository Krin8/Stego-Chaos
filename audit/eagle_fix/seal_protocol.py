"""Freeze exact experiment rules and code before any training starts."""
from common import *
import subprocess

assert not (OUT/'protocol_seal.json').exists(),'Do not overwrite a protocol seal'
assert read(OUT/'input_preflight.json')['passed']
assert read(OUT/'adapter_verification.json')['existing_sources_unchanged']
assert read(OUT/'readout_verification.json')['validation_row_rejected']
baseline=read(OUT/'baseline_spread.json')
assert abs(baseline['seed0_reproduction_difference_pp'])<.001
baseline['definition_status']='Operational definition predeclared in PROTOCOL.md before training; no user answer is implied.'
dump('baseline_spread.json',baseline)
for p in OUT.glob('*.py'):compile(p.read_text(),str(p),'exec')
with (OUT/'commands.txt').open('a') as f:f.write('\nINTERNAL READ-ONLY COMMAND: git rev-parse HEAD\n')
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()
paths=list(OUT.glob('*.py'))+[OUT/'PROTOCOL.md',OUT/'CALIBRATION_RULES.md',OUT/'phase_a_measurements.json',OUT/'baseline_spread.json']
paths+=list((ROOT/'src_eagle').glob('*.py'))+list((ROOT/'src_eagle/vendor').glob('*.py'))+list((ROOT/'src2').glob('*.py'))
paths+=[ROOT/'src_eagle/configs/ct_seed0_full.json',ROOT/'src2/configs/chaos_splits_v2.json']
seal=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),git_commit=commit,
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))},
    training_runs_started=0,validation_labels_opened=0,threshold_iou_percent=baseline['proposed_pass_threshold_iou_percent'])
dump('protocol_seal.json',seal)
(OUT/'PROTOCOL.sha256').write_text(sha(OUT/'PROTOCOL.md')+'  PROTOCOL.md\n')
print(json.dumps(dict(timestamp_utc=seal['timestamp_utc'],protocol_sha256=sha(OUT/'PROTOCOL.md'),seal_sha256=sha(OUT/'protocol_seal.json'),threshold=seal['threshold_iou_percent']),indent=2))
