"""Aggregate held-out all-slice case scores, preserving the paired bootstrap unit."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from infer_heldout import checked,require,save_json
import select_stageb as sel
out=sel.OUT
seed=20261112

def csvfile(name, rows):
    p=out/name
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    return p

def main():
    sel.gate('complete report')
    seal=checked(out/'HELDOUT_GLOBAL_SEAL.json')
    cases=sorted(seal['cases'])
    require(set(cases)==sel.DEV and len(cases)==128,'coverage')
    ref16=sel.ROOT/'audit/round16/stageB_v2/RESULTS.json'
    ref20=sel.ROOT/'audit/round20/PER_CASE.csv'
    m16=ref16.with_name('STAGEB_RESULT_MANIFEST.json');m20=ref20.with_name('MANIFEST.json')
    for p in (m16,m20):
        require(sel.sha(p)==p.with_suffix('.sha256').read_text().split()[0],p)
    require(sel.sha(ref16) in m16.read_text() and sel.sha(ref20) in m20.read_text(),'reference hashes')
    r16={r['case_id']:r['results']['selected'] for r in json.loads(ref16.read_text())['patient_results']}
    with ref20.open() as f:r20={(r['case'],r['organ']):r for r in csv.DictReader(f) if r['arm']=='B1' and r['scope']=='all-slice'}
    allrows=[]; grouped=defaultdict(dict)
    for c in cases:
        record=checked(out/'scored_cases'/f'{c}.json');require(record['seal']==sel.sha(out/'HELDOUT_GLOBAL_SEAL.json'),c)
        for r in record['rows']:
            key=r['arm'],r['batch'],r['K'],r['method'],r['organ']
            grouped[key][c]=r
            if r['selected']:grouped[r['arm'],'selected','selected',r['method'],r['organ']][c]=r
            allrows.append(r)
    csvfile('PER_CASE_ALL_SLICES.csv',allrows)
    idx=np.random.default_rng(seed).integers(0,128,(10000,128))
    def interval(d):
        return np.quantile(np.mean(d[idx],axis=1),[.005,.995])
    def vals(rows,metric):return 100*np.array([float(rows[c][metric]) for c in cases])
    table=[]; folds=[]; decisions={}
    for (arm,b,k,m,o),rows in grouped.items():
        if len(rows)!=128:
            require(m=='fixed030' and b!='selected','partial trajectory');continue
        iou=vals(rows,'iou');dice=vals(rows,'dice')
        row=dict(scope='all-slice OOF',arm=arm,batch=b,K=k,readout=m,organ=o,cases=128,iou=iou.mean(),iou_sd=iou.std(ddof=1),dice=dice.mean(),dice_sd=dice.std(ddof=1),empty_slice_fp=sum(v['empty_slice_fp'] for v in rows.values()),empty_slices_with_fp=sum(v['empty_slices_with_fp'] for v in rows.values()))
        rivals={'R16':(np.array([r16[c][o]['iou'] for c in cases])*100,np.array([r16[c][o]['dice'] for c in cases])*100),'B1':(np.array([float(r20[c,o]['iou']) for c in cases])*100,np.array([float(r20[c,o]['dice']) for c in cases])*100)}
        if b!='selected' and m!='fixed030':
            off=grouped[arm,0,k,m,o];rivals['head_off']=(vals(off,'iou'),vals(off,'dice'))
        for ref,pair in rivals.items():
            for metric,x,y in [('iou',iou,pair[0]),('dice',dice,pair[1])]:
                delta=x-y;lo,hi=interval(delta)
                row.update({f'{ref}_{metric}_delta':delta.mean(),f'{ref}_{metric}_low':lo,f'{ref}_{metric}_high':hi})
        if m.startswith('L2_'):
            l1=vals(grouped[arm,b,k,'L1',o],'iou')
            delta=l1-iou;lo,hi=interval(delta)
            row.update(L1_minus_naming=delta.mean(),L1_minus_naming_low=lo,L1_minus_naming_high=hi)
        table.append(row)
        for f in range(5):
            v=[j for j,c in enumerate(cases) if rows[c]['fold']==f]
            folds.append(dict(scope='all-slice OOF',fold=f,arm=arm,batch=b,K=k,method=m,organ=o,cases=len(v),iou=iou[v].mean(),dice=dice[v].mean()))
    columns=list(dict.fromkeys(k for r in table for k in r))
    csvfile('TRAJECTORIES.csv',[{k:r.get(k,'') for k in columns} for r in table]);csvfile('FOLDS.csv',folds)
    exported = {}
    teacher_dir = out/'teachers'
    teacher_dir.mkdir(exist_ok=True)
    for c, artifacts in seal['teachers'].items():
        for item in artifacts:
            sel.gate('export compressed teachers '+c)
            path=Path(item['path'])
            require(sel.sha(path)==item['sha256'],path)
            target=teacher_dir/f"{c}_{item['arm']}.npz"
            with np.load(path,allow_pickle=False) as src:
                np.savez_compressed(target,**{o:src[o] for o in sel.ORGS})
                with np.load(target,allow_pickle=False) as dst:
                    require(all(np.array_equal(src[o],dst[o]) for o in sel.ORGS),target)
            exported[target.name]={'sha256':sel.sha(target),'source_sha256':item['sha256']}
    save_json(out/'TEACHER_EXPORT.json',exported)
    lines=['# Round 24 held-out results','','All figures use all slices of 128 AMOS development cases, pooled within each case and averaged across cases in the five outer folds. The bootstrap uses 10,000 paired case resamples and seed 20261112.','']
    selection_table=[]
    for fold in range(5):
        record=checked(out/'selections'/f'fold_{fold}.json')
        for arm,pick in record['selected'].items():
            selection_table.append(dict(fold=fold,arm=arm,batch=pick['snapshot'],K=pick['K'],liver_threshold=pick['liver_threshold'],spleen_threshold=pick['spleen_threshold'],K_edge=pick['edge_flags']['K'],liver_threshold_edge=pick['edge_flags']['liver_threshold'],spleen_threshold_edge=pick['edge_flags']['spleen_threshold']))
    csvfile('FOLD_SELECTIONS.csv',selection_table)
    lines.extend(['| Method, all-slice OOF | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice |','|---|---:|---:|---:|---:|'])
    for name,source_ref in [('Round 16 selected K-means','R16'),('Round 20 dense B1','B1')]:
        values=[]
        for organ in sel.ORGS:
            for metric in ('iou','dice'):
                values.append(100*np.mean([float(r16[c][organ][metric] if source_ref=='R16' else r20[c,organ][metric]) for c in cases]))
        lines.append('| '+name+' | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
    for arm in sel.ARMS:
        for method,label in [('L3','fold-selected thresholds'),('fixed030','fixed 0.30, secondary')]:
            orgrows={r['organ']:r for r in table if r['arm']==arm and r['batch']=='selected' and r['readout']==method}
            values=[orgrows[o][metric] for o in sel.ORGS for metric in ('iou','dice')]
            lines.append('| '+arm+' '+label+' | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
    lines.extend(['','[Selected K, snapshot, thresholds and grid-edge flags by fold](FOLD_SELECTIONS.csv).',''])
    for arm in sel.ARMS:
        primary={r['organ']:r for r in table if r['arm']==arm and r['batch']=='selected' and r['readout']=='L3'}
        spleen=primary['spleen'];liver=primary['liver']
        passes=bool(spleen['iou']>=55 and liver['iou']>=78 and spleen['R16_iou_low']>0)
        decisions[arm]=passes
        lines += [f'## {arm} arm','',f"Selected L3 spleen IoU {spleen['iou']:.2f}%, liver IoU {liver['iou']:.2f}%. Spleen delta versus Round 16 {spleen['R16_iou_delta']:+.2f} points (99% CI {spleen['R16_iou_low']:+.2f} to {spleen['R16_iou_high']:+.2f}). The advancement rule was {'met' if passes else 'missed'}.",'']
        for o in sel.ORGS:
            z=primary[o]
            lines.append(f"- {o.title()} Dice {z['dice']:.2f}%. IoU difference from B1 {z['B1_iou_delta']:+.2f} points (99% CI {z['B1_iou_low']:+.2f} to {z['B1_iou_high']:+.2f}).")
        lines.append('')
        gains=[r for r in table if r['arm']==arm and r['batch'] not in (0,'selected') and r['organ']=='spleen' and r['readout']=='L1']
        lo=min(r['head_off_iou_delta'] for r in gains);hi=max(r['head_off_iou_delta'] for r in gains)
        lines.extend([f"Across trained snapshots and K, matched spleen L1 differences from head-off range from {lo:+.2f} to {hi:+.2f} points. The +10-point diagnostic was {'reached' if hi>=10 else 'missed'}.",''])
    lines+=['## Tables and evidence','','[Full trajectories and paired intervals](TRAJECTORIES.csv) · [Fold-specific scores](FOLDS.csv) · [Case scores and empty-slice false positives](PER_CASE_ALL_SLICES.csv) · [Fold selections](selections/) · [All-slice seal and teacher list](HELDOUT_GLOBAL_SEAL.json). The fixed-0.30 rows are secondary.','']
    opens=[json.loads(line) for line in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()]
    held=[r['case'] for r in opens if r['role']=='heldout_scoring']
    require(len(held)==128 and set(held)==set(cases) and all(r['case'] in sel.DEV for r in opens),'label policy')
    lines+=['## Label-use ledger','',f'{len(opens)-len(held)} training-role DEV opens and {len(held)} held-out DEV opens in v3. TEST and MRI opens were zero. Earlier v2 had 108 DEV training-role decode events. [Actual member opens](MEMBER_OPENS.jsonl).','','## UNVERIFIED','','Generalization to the locked TEST set, MRI, and another training seed remains unmeasured.','','The global report manifest and its SHA-256 sidecar are stored alongside this report.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    members=[p for p in out.iterdir() if p.is_file() and p.suffix in ('.csv','.md','.json','.jsonl','.py') and p.name!='REPORT_MANIFEST.json']
    save_json(out/'REPORT_MANIFEST.json',{'sha256':{p.name:sel.sha(p) for p in members},'scored_case_hashes':{c:sel.sha(out/'scored_cases'/f'{c}.json') for c in cases},'advance':decisions,'scope':'all-slice OOF 128 DEV','bootstrap_seed':seed})
if __name__=='__main__':main()
