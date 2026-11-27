"""Prepared single-run AMOS image-only driver. Requires a later explicit approval receipt."""
from pathlib import Path
import argparse,json,time
from runtime import OUT,ROOT,sha,install,stamp

def execute(authorization_path):
    authorization=json.loads(Path(authorization_path).read_text())
    case_lock=OUT/'EXTERNAL_CASE_LOCK.json'
    declaration=OUT/'DECLARED_EXTERNAL.md'
    required={'explicit_user_approval':True,'case_lock_sha256':sha(case_lock),'declaration_sha256':sha(declaration)}
    if any(authorization.get(k)!=v for k,v in required.items()):
        raise ValueError('Missing or mismatched explicit external-run approval receipt')
    output=OUT/'external_single_run'
    output.mkdir(exist_ok=False)
    install('external_stage_a',[ROOT/'external_data/amos22/amos22.zip'])
    from external_eval_v32 import Runner
    from archive_input import load_public_image
    from geometry import to_native
    import numpy as np
    lock=json.loads(case_lock.read_text())
    runner=Runner();records=[]
    jobs=[(case,['CT']) for case in lock['selected_ct_cases']]
    jobs.extend((r['case_id'],['T1DUAL','T2SPIR']) for r in lock['MRI_stress_records'])
    for case,routes in jobs:
        values,geometry,receipt=load_public_image(case)
        for route in routes:
            folder=output/case/route
            folder.mkdir(parents=True,exist_ok=False)
            start=time.monotonic()
            for index,image in enumerate(values):
                predictions,_,_,preprocessing,timing=runner.run_slice(image,route)
                for arm,mask in predictions.items():
                    np.savez_compressed(folder/f'{index:04d}_{arm}.npz',bits=np.packbits(mask,axis=-1),shape=np.asarray(mask.shape))
                # Every axial slice included. The geometry inverse is retained for scoring.
                (folder/f'{index:04d}_geometry.json').write_text(json.dumps(preprocessing))
            record=dict(case_id=case,route=route,slices=len(values),seconds=time.monotonic()-start,geometry=geometry,image_receipt=receipt,sequence_status='documented_CT' if route=='CT' else 'sequence_unknown_stress_test',actual_MRI_sequence=None)
            (folder/'record.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
            print('SEALED_CASE_PENDING_GLOBAL_SEAL',case,route,len(values),stamp(),flush=True)
    (output/'records.json').write_text(json.dumps(records,indent=2)+'\n')
    seal={'timestamp':stamp(),'declaration_sha256':sha(declaration),'case_lock_sha256':sha(case_lock),'labels_opened':0,'source_sha256':{n:sha(OUT/n) for n in ['external_stage_a.py','external_eval_v32.py','archive_input.py','v31_amended.py','common.py','geometry.py','prototype_helpers.py','refinement_helpers.py']},'files':{str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()}}
    (output/'STAGE_A_SEAL.json').write_text(json.dumps(seal,indent=2)+'\n')
    print('GLOBAL_STAGE_A_SEAL',sha(output/'STAGE_A_SEAL.json'),flush=True)
    # Stage B is a separately authorized scoring step after all image predictions are sealed.

def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--authorization',type=Path,required=True)
    args=parser.parse_args()
    execute(args.authorization)
if __name__=='__main__':main()
