from common import *
import common as env
from src2.metrics import counts,scores,aggregate
split=sys.argv[1];assert split in ['train','val']
seal=read(OUT/(split+'_seal.json'));records=read('audit/naming/image_records.json')
assert seal['protocol']==sha(OUT/'PROTOCOL.md') and seal['labels_opened']==0
if split=='val':assert read(OUT/'freeze.json')['passes']
ids=[i for i,r in enumerate(records) if r['split']==split];folder=OUT/(split+'_fields')
assert set(map(int,seal['masks']))==set(ids)
for i in ids:assert sha(folder/f'{i:04d}.npz')==seal['masks'][str(i)]
path=ROOT/'audit/improve/scoring_masks_224.npy';env.ALLOW_TRAIN_CONTAINER=True
try:f=path.open('rb',buffering=0)
finally:env.ALLOW_TRAIN_CONTAINER=False
assert np.lib.format.read_magic(f)==(1,0)
shape,order,dt=np.lib.format.read_array_header_1_0(f);assert shape==(len(records),224,224) and not order and dt==np.uint8
offset=f.tell();f.seek(0);h=f.read(offset);ledger=dict(container=str(path),header_sha256=hashlib.sha256(h).hexdigest(),rows=[])
rows={};times={}
with f, (OUT/(split+'_label_reads.jsonl')).open('x') as log:
    log.write(json.dumps({'header':ledger['header_sha256'],'bytes':offset})+'\n')
    for i in ids:
        r=records[i];assert r['split']==split
        pos=offset+i*224**2;f.seek(pos);data=f.read(224**2);assert len(data)==224**2
        event=dict(row=i,patient=r['patient'],offset=pos,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        log.write(json.dumps(event)+'\n');log.flush();ledger['rows'].append(event)
        y=np.frombuffer(data,np.uint8).reshape(224,224).astype(bool)
        edge=y&~ndi.binary_erosion(y,structure=np.ones((3,3)))
        band=ndi.distance_transform_edt(~edge)<=8 if edge.any() else np.zeros_like(y)
        with np.load(folder/f'{i:04d}.npz',allow_pickle=False) as a:
            for name in a.files:
                if name=='times':
                    for k,v in json.loads(a[name].item()).items():times.setdefault(k,[]).append(v)
                    continue
                pred=np.unpackbits(a[name]).reshape(224,224).astype(bool);m=scores(counts(pred,y))
                fp=pred&~y;fn=~pred&y
                rows.setdefault(name,[]).append(dict(index=i,patient=r['patient'],sample_id=r['sample_id'],**m,fp_band=int((fp&band).sum()),fn_band=int((fn&band).sum())))
dump(split+'_label_ledger.json',ledger)
base=aggregate(rows['F1']);results={};pts=sorted(base['patients'],key=int)
boot=np.random.default_rng(20261102).integers(len(pts),size=(10000,len(pts)))
for k,rr in rows.items():
    summ=aggregate(rr);deltas={p:{m:100*(summ['patients'][p]['pooled'][m]-base['patients'][p]['pooled'][m]) for m in ['liver_iou','liver_dice']} for p in pts}
    di=np.array([deltas[p]['liver_iou'] for p in pts]);dd=np.array([deltas[p]['liver_dice'] for p in pts])
    errors={v:sum(r[v] for r in rr) for v in ['fp','fn','fp_band','fn_band']}
    results[k]=dict(summary=summ['patient_summary'],patients=summ['patients'],paired=deltas,delta=di.mean(),dice_delta=dd.mean(),ci=np.percentile(di[boot].mean(1),[.5,99.5]),dice_ci=np.percentile(dd[boot].mean(1),[.5,99.5]),improved=int((di>0).sum()),errors=errors,worst=sorted(rr,key=lambda r:(r['liver_iou'],r['index']))[:5])
dump(split+'_scores.json',results);dump(split+'_timing.json',{k:np.mean(v) for k,v in times.items()})
lines=['# Gate R1 | '+split,'','Native-frame diffusion versus guided filtering; patient-pooled metrics at 224 (%). CI is the paired patient bootstrap 99% interval for mean IoU change in points. Full per-patient deltas, Dice intervals, boundary/interior counts and worst slice IDs are in the linked evidence.','','| Arm | IoU ± SD | Dice ± SD | Mean-slice IoU / Dice | Δ IoU [99% CI] | Improved | FP band / interior | FN band / interior |','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,v in results.items():
    p=v['summary']['pooled'];s=v['summary']['mean_slice'];e=v['errors'];ci=v['ci']
    lines.append(f"|{k}|{100*p['liver_iou']['mean']:.3f} ± {100*p['liver_iou']['std']:.3f}|{100*p['liver_dice']['mean']:.3f} ± {100*p['liver_dice']['std']:.3f}|{100*s['liver_iou']['mean']:.2f} / {100*s['liver_dice']['mean']:.2f}|{v['delta']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]|{v['improved']}/{len(pts)}|{e['fp_band']} / {e['fp']-e['fp_band']}|{e['fn_band']} / {e['fn']-e['fn_band']}|")
if split=='train':
    assert round(100*base['patient_summary']['pooled']['liver_iou']['mean'],2)==78.93,'Baseline parity failed'
    selected=[max((k for k in sorted(results) if k.startswith(f'R{a}_')),key=lambda k:results[k]['delta']) for a in range(1,5)]
    passed=[k for k in selected if results[k]['delta']>=1 and results[k]['improved']>=12]
    winner=min(passed,key=lambda k:(-results[k]['delta'],-results[k]['improved'],k)) if passed else None
    freeze=dict(passes=passed,setting=[int(winner[1]),float(winner[3:])] if winner else None,selected=selected,protocol=seal['protocol'],score_sha=sha(OUT/'train_scores.json'))
    dump('freeze.json',freeze)
    lines+=['','Selected alpha per arm: '+', '.join(selected)+'.','Passed: '+(', '.join(passed) if passed else 'none')+'.']
    for a,b in [(f'R1_{alpha}',f'R3_{alpha}') for alpha in ['0.90','0.95','0.99']]+[(selected[0],selected[2])]:
        diff=0
        for i in ids:
            with np.load(folder/f'{i:04d}.npz') as masks:diff+=np.count_nonzero(np.unpackbits(masks[a]^masks[b]))
        lines.append(f'- {a} vs {b}: {diff} differing scored pixels; semantic arm minus HU arm {results[b]["delta"]-results[a]["delta"]:+.4f} IoU points.')
    lines+=['','Semantic factor check: min / p05 / median / p95 / max, SD on valid edges.']
    for v in read(OUT/'factor_check.json'):lines.append(f"- Image {v['id']}: "+', '.join(f'{x:.5f}' for x in v['quantiles'])+f"; SD {v['sd']:.5f}.")
lines+=['','Runtime, seconds per slice (shared input and cumulative graph increments separately; arm-alpha entries are solve plus morphology).',str({k:round(np.mean(v),4) for k,v in times.items()}),'','Worst five slices by IoU (manifest IDs, worst first):']
for k,v in results.items():lines.append('- '+k+': '+', '.join(str(r['sample_id']) for r in v['worst']))
lines+=['',f'Label-use ledger: prediction 0 masks; scoring 1 header and {len(ids)} {split} rows; offsets, patients and hashes in [{split}_label_ledger.json]({split}_label_ledger.json). Train labels determined alpha and passage under the declared rule.','',f'[Full patient results]({split}_scores.json). UNVERIFIED: performance beyond the CHAOS development cohort.']
(OUT/(split+'_report.md')).write_text('\n'.join(lines)+'\n')
