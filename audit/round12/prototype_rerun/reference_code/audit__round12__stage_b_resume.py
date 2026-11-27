"""Score only after verifying the complete native prediction seal."""
import csv,difflib,itertools
from common import *
from calibration import analyze,bootstrap
R=guard(True);started=now()
seal=OUT/'STAGE_A_SEAL.json'
assert seal.is_file()
for rel,h in read(seal)['files'].items():assert sha(OUT/rel)==h,rel
groups=read(OUT/'predictions/groups.json')
foldfile=ROOT/'audit/round9/AMENDED_FOLDS.json'
assert sha(foldfile)==read(ROOT/'audit/round9/STAGE_A_SEAL_AMENDED.json')['files']['AMENDED_FOLDS.json']
folds=read(foldfile)
from data import CHAOS
masklist=read(MRI/'phase0_label_records.json')
mapping={r['sample_id']:r['mask'] for r in masklist}
mapping.update({r['sample_id']:r['mask'] for r in read(ROOT/'audit/improve/metadata.json')['records']})
pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1,dtype=np.uint8)
ref={'CT':(1,.4),'T1DUAL':(1,.5),'T2SPIR':(.5,.4)}
rows=[];allcv={};ledger=[]
for seq,meta in groups.items():
    rr=read(meta['records']);cells=meta['cells'];pats=meta['patients'];org=meta['organs']
    counts=np.zeros((len(cells),len(pats),len(org),3),np.int64)
    for i,r in enumerate(rr):
        path=mapping[r['sample_id']];pid=str(r.get('patient_id',r.get('patient')))
        if seq=='CT': y=np.array(CHAOS._load_mask(path,'CT'))
        else:
            with Image.open(path) as image:y=np.array(image)
        ledger.append(dict(sequence=seq,patient=pid,image_index=i,mask=path))
        assert list(y.shape)==r['shape']
        truth=np.packbits(np.stack([y==c for c in ([1] if seq=='CT' else [63,126,189,252])]),axis=-1)
        with np.load(OUT/'predictions'/seq/f'{i:04}.npz',allow_pickle=False) as a:pred=a['bits']
        assert pred.shape==(len(cells),*truth.shape)
        tp=pop[pred&truth].sum(axis=(-2,-1),dtype=np.int64)
        pos=pop[pred].sum(axis=(-2,-1),dtype=np.int64)
        gt=pop[truth].sum(axis=(-2,-1),dtype=np.int64)
        counts[:,pats.index(pid)]+=np.stack([tp,pos-tp,gt-tp],axis=-1)
    tp,fp,fn=np.moveaxis(counts,-1,0)
    def div(n,d):return np.divide(100.*n,d,out=np.zeros_like(n,dtype=float),where=d!=0)
    values=np.stack([div(tp,tp+fp+fn),div(2*tp,2*tp+fp+fn)],axis=-1)
    fi=[[pats.index(p) for p in f['test']] for f in folds[seq]]
    by={}
    for arm in dict.fromkeys(c[1] for c in cells):
        ids=[j for j,c in enumerate(cells) if c[1]==arm]
        grid=[tuple(cells[j][2:]) for j in ids]
        by[arm]=analyze(grid,values[ids],fi,ref[seq])
        by[arm]['grid_scores']=[dict(scale=s,tau=t,organ_metrics=values[j].mean(axis=0).tolist(),objective_iou=float(values[j,...,0].mean())) for j,(s,t) in zip(ids,grid)]
    allcv[seq]=by
    for k,(name,*_) in enumerate(cells):
        for j,p in enumerate(pats):
            for o,organ in enumerate(org):
                rows.append([seq,name,p,organ,*counts[k,j,o],*values[k,j,o]])
with (OUT/'native_patient_scores.csv').open('x') as f:
    writer=csv.writer(f);writer.writerow(['sequence','cell','patient','organ','TP','FP','FN','IoU_pct','Dice_pct']);writer.writerows(rows)
dump(OUT/'cv_results.json',allcv)
dump(OUT/'stage_b_ledger.json',dict(started=started,finished=now(),label_rows=ledger,inputs=R,seal=sha(seal)))
diffs=[]
for a,b in itertools.combinations(allcv['CT'],2):
    diff=np.squeeze(np.asarray(allcv['CT'][a]['oof'])-np.asarray(allcv['CT'][b]['oof']),axis=1)
    diffs.append(dict(a=a,b=b,mean=diff.mean(0).tolist(),ci=[bootstrap(diff[:,k]) for k in (0,1)]))
dump(OUT/'paired_CT.json',diffs)
def pm(x):
    v=np.squeeze(np.array(x['oof']),axis=1);return ' | '.join(f'{m:.3f} ± {s:.3f}' for m,s in zip(v.mean(0),v.std(0,ddof=1)))
def edge(f):return ','.join(n for n,v in zip(['scale','τ'],f) if v) or 'interior'
def pair(s):return f'{s[0]:g}/{s[1]:g}'
lines=['# Round 12 · matched calibration and freeze','',
       'All patients informed earlier choices. Every score is exploratory. Label-free inference with label-assisted development choices. Native masks and pooled pixels within patient; equal patient weight, sample SD. No external data accessed.',
       '', '## Matched CT comparison, all 20 patients, 448 input','','| Arm | OOF liver IoU % ± SD | OOF liver Dice % ± SD | Thresholds in folds 1–5 (edge flags) | N3 abstentions fits / patients / slices |','|---|---:|---:|---|---|']
for a,x in allcv['CT'].items():
    abst=groups['CT']['N3'].get(a)
    ab='n/a' if abst is None else f"{abst['fit_abstentions']}/1, {abst['abstained_patients']}/20, {abst['abstained_slices']}/{groups['CT']['slices']}"
    settings=', '.join(f'{p[1]:g} ({edge(e)})' for p,e in zip(x['selected'],x['edges']))
    lines.append(f'| {a} | {pm(x)} | {settings} | {ab} |')
lines+=['','Both K8 arms use all 20 imagesets for unsupervised fitting and N3 naming. All slices and patients, including abstentions, are scored. The 2,327 earlier B12 predictions used a different fit cohort and were excluded. Dense base and shift have no fit. Only thresholds are selected inside the matched CT comparison.','',
        '| Paired OOF difference (first minus second) | Liver IoU points [99% CI] | Dice points [99% CI] |','|---|---:|---:|']
for d in diffs:
    contrasts=' | '.join(f'{v:+.3f} [{l:+.3f}, {h:+.3f}]' for v,(l,h) in zip(d['mean'],d['ci']))
    lines.append(f"| {d['a']} − {d['b']} | {contrasts} |")
lines+=['','## Bracketed retuning of dense base','',
        '| Sequence | Frozen V3.1 scale/τ | OOF tuned IoU | Gain points [99% CI] | Five fold choices (edge flags) | All20 (edge flags) | Folds differ /5 | Freeze outcome |','|---|---|---:|---:|---|---|---:|---|']
settings={}
for seq,arms in allcv.items():
    x=arms['base'];choice=x['all20'] if x['adopt'] else ref[seq];settings[seq]=choice
    fs=', '.join(pair(p)+' ('+edge(e)+')' for p,e in zip(x['selected'],x['edges']))
    lines.append(f"| {seq} | {pair(ref[seq])} | {np.array(x['oof'])[:,:,0].mean():.3f} | {x['gain']:+.3f} [{x['ci99'][0]:+.3f}, {x['ci99'][1]:+.3f}] | {fs} | {pair(x['all20'])} ({edge(x['all20_edges'])}) | {x['folds_differ']} | {pair(choice)} {'adopt' if x['adopt'] else 'retain'} |")
lines+=['','Bootstrap uses 10,000 paired patient resamples, seed 20261015; no multiplicity correction. MRI objective averages liver, right kidney, left kidney and spleen equally. Round 9’s CT threshold 0.40 was at its lower grid edge. Round 12 searches both sides. No edge triggered a grid extension.',
        '','## In-sample grid, all arms','',
        '| Sequence | Arm | Scale | Threshold | Mean pooled IoU % | Mean pooled Dice % |','|---|---|---:|---:|---:|---:|']
for seq,arms in allcv.items():
    for arm,x in arms.items():
        for row in x['grid_scores']:
            met=np.array(row['organ_metrics']).mean(0)
            lines.append(f"| {seq} | {arm} | {row['scale']:g} | {row['tau']:g} | {met[0]:.3f} | {met[1]:.3f} |")
changed=any(tuple(settings[s])!=ref[s] for s in settings)
if changed:
    previous=(ROOT/'audit/round9/FROZEN_V31.md').read_text()
    a=previous.index('## Gate-selected settings');b=previous.index('## Preprocessing',a)
    freeze='## Round 12 frozen settings\n\n| Sequence | Scale multiplier | Threshold |\n|---|---:|---:|\n'+''.join(f'| {s} | {p[0]:g} | {p[1]:g} |\n' for s,p in settings.items())+'\nBase448 only. All 20 patients informed development. See ROUND12.md and cv_results.json for the amended adoption test and paired intervals.\n\n'
    v=(previous[:a]+freeze+previous[b:]).replace('# FROZEN V3.1 —','# FROZEN V3.2 —',1)
    v=v.replace('Five patient folds use seed','Historical Round 9 rule (superseded for setting selection by the hashed Round 12 protocol and amendment). Five patient folds use seed')
    (OUT/'FROZEN_V32.md').write_text(v)
    (OUT/'FROZEN_V32.diff').write_text(''.join(difflib.unified_diff(previous.splitlines(True),v.splitlines(True),'FROZEN_V31.md','FROZEN_V32.md')))
    (OUT/'FROZEN_V32.sha256').write_text(sha(OUT/'FROZEN_V32.md')+'  FROZEN_V32.md\n')
lines+=['','## EAGLE closure, access and remaining uncertainty','',
    'EAGLE_SUMMARY.md and CT_VALIDATION_LEDGER.md document six EAGLE audits and historical CT patient use. The refreshed verification is in offline_recovery/tree_verification.json. Local and Drive roots share the same underlying directory. Independent remote backup and exhaustive unlogged historical label opens remain UNVERIFIED.',
    f"Stage A opened zero raw labels. Stage B opened {len(ledger)} native scoring masks; see stage_b_ledger.json for each sequence, patient and path. cv_results.json gives every held-out result, selected cell, edge flag and CI. native_patient_scores.csv contains pooled counts, IoU and Dice for every grid cell. External generalization remains UNVERIFIED.",
    '',('New freeze and diff: FROZEN_V32.md, FROZEN_V32.diff, FROZEN_V32.sha256.' if changed else 'The freeze gate retained V3.1 for all sequences. No V3.2 freeze was issued.')]
# Preserve the original partial report and its manifest before updating the requested report.
old=OUT/'ROUND12.md'
(OUT/'ROUND12_offline_checkpoint.md').write_bytes(old.read_bytes())
files=[OUT/s for s in ['DECLARED.md','DECLARED_AMENDMENT.md','EAGLE_SUMMARY.md','CT_VALIDATION_LEDGER.md','STAGE_A_SEAL.json','stage_b_ledger.json','native_patient_scores.csv','cv_results.json','paired_CT.json','offline_recovery/tree_verification.json']]+list(OUT.glob('FROZEN_V32.*'))
dump(OUT/'FINAL_MANIFEST.json',dict(sealed=now(),files={str(p.relative_to(OUT)):sha(p) for p in files}))
hashval=sha(OUT/'FINAL_MANIFEST.json')
(OUT/'FINAL_MANIFEST.sha256').write_text(hashval+'  FINAL_MANIFEST.json\n')
old.write_text('\n'.join(lines)+f'\n\nFinal evidence manifest SHA-256: {hashval}.\n')
(OUT/'ROUND12_FINAL.sha256').write_text(sha(old)+'  ROUND12.md\n')
print('COMPLETE',hashval,flush=True)
