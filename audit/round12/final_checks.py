"""Post-score consistency checks, complete the label ledger and bind the released report."""
from pathlib import Path
import csv,difflib,hashlib,json
from collections import Counter
from datetime import datetime,timezone
out=Path(__file__).resolve().parent;a=out.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
assert (out/'FINAL_MANIFEST.json').is_file() and (out/'stage_b_ledger.json').is_file()
pre=out/'offline_recovery/scoring_input_reads.jsonl'
reads=[json.loads(s) for s in pre.read_text().splitlines()]
ledger=read(out/'stage_b_ledger.json')
assert len(reads)==len(ledger['label_rows'])==3333
assert Counter(str(Path(r['mask']).resolve()) for r in ledger['label_rows'])==Counter(r['path'] for r in reads)
groups=read(out/'predictions/groups.json')
old=read(a/'round9/amended/PATIENT_RESULTS.json')
by={(r['sequence'],r['arm'],str(r['patient']),r['organ']):r for r in old if r['group'].endswith('_448') and r['kind']=='F1' and r['scale']=='native'}
overlap={};newrows=0
with (out/'native_patient_scores.csv').open() as f:
    for r in csv.DictReader(f):
        newrows+=1
        k=(r['sequence'],r['cell'],r['patient'],r['organ'])
        if k in by:
            oldrow=by[k]
            bucket=overlap.setdefault(k[0],dict(patient_organ_cells=0,identical_counts=0,max_abs_iou_points=0.,max_abs_dice_points=0.))
            bucket['patient_organ_cells']+=1
            bucket['identical_counts']+=int(all(int(r[n.upper()])==int(oldrow[n]) for n in ['tp','fp','fn']))
            for nm in ['iou','dice']:
                d=abs(float(r['IoU_pct' if nm=='iou' else 'Dice_pct'])-100*oldrow[nm])
                bucket['max_abs_'+nm+'_points']=max(d,bucket['max_abs_'+nm+'_points'])
assert newrows==3040 and set(overlap)==set(groups),(newrows,overlap)
write(out/'round9_overlap_check.json',dict(source_sha256=sha(a/'round9/amended/PATIENT_RESULTS.json'),comparison='post-seal historical count verification only',by_sequence=overlap))
seal=out/'STAGE_A_SEAL.json'
ledger_final=dict(StageA=dict(raw_label_read_events=0,prediction_seal_sha256=sha(seal)),StageB=dict(score_mask_reads=len(ledger['label_rows']),scoring_ledger='stage_b_ledger.json',additional_hash_reads=len(reads),hashing_ledger='offline_recovery/scoring_input_reads.jsonl',additional_unique_paths=len(set(x['path'] for x in reads)),patient_cohort='same 20 patients per modality; development scoring and inner-fold setting selection'),historical='CT_VALIDATION_LEDGER.md',external_accesses=0)
initial=out/'LABEL_USE_LEDGER.json'
(out/'offline_checkpoint/LABEL_USE_LEDGER.json').write_bytes(initial.read_bytes())
write(initial,ledger_final)
report=out/'ROUND12.md';txt=report.read_text().split('\nFinal evidence manifest SHA-256:')[0].rstrip()
txt=txt.replace('for unsupervised fitting','for label-free fitting')
txt+='\n\n## Verification after scoring\n\nThe post-seal scoring input verification also read and hashed the same 3,333 masks. LABEL_USE_LEDGER.json distinguishes those reads from 3,333 scorer reads. No additional patients or external images were used.\n\n'
for seq,b in overlap.items():
    txt+=f"- {seq}: {b['identical_counts']}/{b['patient_organ_cells']} overlapping Round 9 patient/organ/cell records reproduced TP, FP and FN exactly; maximum absolute IoU difference {b['max_abs_iou_points']:.8f} points.\n"
frozen=out/'FROZEN_V32.md'
extra=[]
if frozen.is_file():
    cv=read(out/'cv_results.json');prior={'CT':[1.,.4],'T1DUAL':[1.,.5],'T2SPIR':[.5,.4]}
    settings={s:(arms['base']['all20'] if arms['base']['adopt'] else prior[s]) for s,arms in cv.items()}
    contract=read(a/'round9/FROZEN_V31.json')
    for seq,(s,t) in settings.items():contract['settings'][seq].update(scale_multiplier=s,threshold=t,adopted_tuning=cv[seq]['base']['adopt'])
    contract.update(stageA_seal_sha256=sha(seal),amendment_sha256=sha(out/'DECLARED_AMENDMENT.md'),grid_size={'CT':6,'T1DUAL':16,'T2SPIR':16},parent='Round9 FROZEN_V31.json',version='3.2',selection_seed=20261015)
    write(out/'FROZEN_V32.json',contract)
    v=frozen.read_text()
    start=v.index('## Selection and limits');end=v.index('## CT/base verbatim',start)
    v=v[:start]+'''## Selection and limits

The Round 12 declaration and amendment govern selection. The CT grid has six thresholds at scale 1. The MRI grid has 16 scale/threshold cells. Each outer fold holds out four patients. Adopt the all20 choice only when the OOF gain over the previous sequence-specific freeze is at least 2.0 IoU points, the paired 99% interval has lower bound above zero, and fewer than three fold choices differ from the all20 choice. Otherwise retain the previous per-sequence setting. Edge settings are flagged without extending the grid.

All patients informed earlier choices. These are exploratory development results. External performance is UNVERIFIED.

'''+f"Machine-readable V3.2 contract SHA-256: {sha(out/'FROZEN_V32.json')}. Round 12 prediction seal: {sha(seal)}.\n\n"+v[end:]
    frozen.write_text(v);original=(a/'round9/FROZEN_V31.md').read_text()
    (out/'FROZEN_V32.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),v.splitlines(True),'FROZEN_V31.md','FROZEN_V32.md')))
    (out/'FROZEN_V32.sha256').write_text(sha(frozen)+'  FROZEN_V32.md\n')
    extra=list(out.glob('FROZEN_V32.*'))
man=out/'FINAL_MANIFEST.json';m=read(man)
for p in [out/'round9_overlap_check.json',initial,pre,out/'availability_after_recovery/gate.json',out/'offline_recovery/historical_ct_events.json',out/'final_checks.py']+extra:m['files'][str(p.relative_to(out))]=sha(p)
for rel,h in m['files'].items():assert sha(out/rel)==h,rel
m['finalized_utc']=datetime.now(timezone.utc).isoformat()
write(man,m)
digest=sha(man);(out/'FINAL_MANIFEST.sha256').write_text(digest+'  FINAL_MANIFEST.json\n');report.write_text(txt+'\nFinal evidence manifest SHA-256: '+digest+'.\n');(out/'ROUND12_FINAL.sha256').write_text(sha(report)+'  ROUND12.md\n')
print(overlap,digest)
