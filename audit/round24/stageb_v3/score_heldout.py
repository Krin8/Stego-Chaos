"""Score all configurations with a single held-out label decode per case."""
import collections
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import select_stageb as sel
from infer_heldout import checked, require, save_json


def metrics(tp, fp, gt, empty_fp, empty_hit):
    den=gt+fp
    return dict(tp=int(tp),fp=int(fp),fn=int(gt-tp),iou=float(tp/den if den else 1),dice=float(2*tp/(den+tp) if den else 1),empty_slice_fp=int(empty_fp),empty_slices_with_fp=int(empty_hit))


def counts(mask, organ, gt_z):
    pred=mask.sum(axis=(1,2),dtype=np.int64)
    tp=np.logical_and(mask,organ).sum(dtype=np.int64)
    return metrics(tp,pred.sum()-tp,gt_z.sum(),pred[gt_z==0].sum(),np.count_nonzero(pred[gt_z==0]))


def heldout_label(zf,case,fold):
    require(sel.HELDOUT_SEAL and case in sel.FOLDS[str(fold)] and case in sel.DEV and case not in sel.TEST,case)
    prior=sel.OUT/'MEMBER_OPENS.jsonl'
    if prior.exists() and any(r['case']==case and r['role']=='heldout_scoring' for r in map(json.loads,prior.read_text().splitlines())):
        raise RuntimeError('Held-out label previously opened without a completed scoring unit: '+case)
    member=sel.LABEL_MEMBER[case]
    sel.ACTIVE_LABEL,sel.ACTIVE_FOLD=member,fold
    try: blob=zf.read(member)
    finally: sel.ACTIVE_LABEL,sel.ACTIVE_FOLD=None,None
    rec=sel.HEADER[case];nii=sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob))
    require(tuple(nii.shape)==tuple(rec['rule']['shape']) and np.allclose(nii.affine,rec['rule']['affine_ras'],rtol=0,atol=1e-4),case+' orientation')
    lab=sel.to_canonical(np.asarray(nii.dataobj),rec['rule'])
    require(tuple(lab.shape)==tuple(rec['canonical_shape']),case)
    with (sel.OUT/'LABEL_ACCESS_STAGEB.jsonl').open('a') as f:
        f.write(json.dumps({'utc':sel.utc(),'case_id':case,'member':member,'outer_fold':fold,'role':'heldout_scoring','action':'label_volume_decoded','sha256':sel.sha_bytes(blob),'slices':len(lab),'predictions_global_seal':sel.HELDOUT_SEAL})+'\n')
    return lab


def main():
    sel.gate('post-seal scoring')
    sel.verify_static()
    sealfile=sel.OUT/'HELDOUT_GLOBAL_SEAL.json'
    seal=checked(sealfile);sel.HELDOUT_SEAL=sel.sha(sealfile)
    require(set(seal['cases'])==sel.DEV and seal['stageA_sha256']==sel.SEAL_SHA,'cohort/seal')
    selections=[checked(sel.OUT/'selections'/f'fold_{f}.json') for f in range(5)]
    for f in range(5):
        require(sel.sha(sel.OUT/'selections'/f'fold_{f}.json')==seal['selection_hashes'][f],'fold selection')
    # Verify the complete prediction inventory before the first held-out read.
    for c,expected in seal['cases'].items():
        p=sel.OUT/'all_slice_cases'/f'{c}.json'
        require(sel.sha(p)==expected,c)
        for r in checked(p)['outputs']:require(sel.sha(r['path'])==r['sha256'],r['path'])
    folder=sel.OUT/'scored_cases';folder.mkdir(exist_ok=True)
    with sel.zipfile.ZipFile(sel.ARCH) as zf:
        for case in sorted(seal['cases']):
            sel.gate('score '+case)
            target=folder/f'{case}.json'
            if target.exists():
                r=checked(target);require(r['seal']==sel.HELDOUT_SEAL and r['case']==case,target)
                continue
            rec=checked(sel.OUT/'all_slice_cases'/f'{case}.json')
            fold=rec['fold'];s=selections[fold]
            lab=heldout_label(zf,case,fold);rows=[]
            for ab in rec['outputs']:
                arm,b,k=ab['arm'],ab['batch'],ab['K'];boxes=rec['boxes'][arm]
                setting=s['configs'][f'{arm}_b{b}_K{k}'];name=sel.NAMING_LOOKUP[(fold,arm,b,k)]
                with np.load(ab['path'],allow_pickle=False) as d:
                    hard=d['cluster_ids']
                    for org in sel.ORGS:
                        gt=lab==sel.IDS[org];gz=gt.sum(axis=(1,2),dtype=np.int64)
                        pairs=[sel.confusion_by_clusters(h,truth,box,k) for h,truth,box in zip(hard,gt,boxes,strict=True)]
                        tp=np.stack([pair[0] for pair in pairs]);fp=np.stack([pair[1] for pair in pairs])
                        subsets={'L1':setting['L1'][org]['best_subset']}
                        for m in ('N1','N2','N3','N_dense'):
                            pick=name[m][org];subsets['L2_'+m]=[] if pick is None else [pick]
                        def add(method,stats):
                            rows.append(dict(case=case,fold=fold,arm=arm,batch=b,K=k,organ=org,method=method,selected=ab['selected_teacher'],empty_gt_slices=int(np.count_nonzero(gz==0)),**stats))
                        for method,ids in subsets.items():
                            pt=tp[:,ids].sum(1);pf=fp[:,ids].sum(1);outside=pf[gz==0]
                            add(method,metrics(pt.sum(),pf.sum(),gz.sum(),outside.sum(),np.count_nonzero(outside)))
                        add('L3',counts(np.unpackbits(d[org],axis=-1),gt,gz))
                        if ab['selected_teacher']:add('fixed030',counts(np.unpackbits(d[org+'_fixed030'],axis=-1),gt,gz))
            save_json(target,{'case':case,'fold':fold,'seal':sel.HELDOUT_SEAL,'rows':rows})
            print('SCORED',case,flush=True)
    print('HELDOUT_SCORING_COMPLETE',flush=True)
if __name__=='__main__':main()
