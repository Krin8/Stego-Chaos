"""Supplement the hard-mask Dice/native/224 summary; no selection or tuning."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src2.utils import sha256,write_json
from src2.preprocessing import resize224

def main():
    d=HERE/'predict_preserve_v2'; seal=json.loads((d/'seal.json').read_text())
    assert seal['labels_opened']==0 and seal['prediction_rows']==1869
    integrity_path=ROOT/'audit/round12/prototype_rerun/mask_integrity_opens.jsonl'
    integ=json.loads((ROOT/'audit/round12/prototype_rerun/STAGE_B_INTEGRITY_PASS.json').read_text())
    assert sha256(integrity_path)==integ['events_sha256']
    masks={e['sample']:e for e in map(json.loads,integrity_path.read_text().splitlines())
           if e['sequence']=='CT' and e['patient'] not in {'5','6','8','30'}}
    patients={'fit12':sorted({r['patient'] for r in seal['rows'] if r['fit']},key=int),
              'heldout4':sorted({r['patient'] for r in seal['rows'] if not r['fit']},key=int)}
    counts={s:{p:{sc:np.zeros(3,np.int64) for sc in ('native512','224')}
               for p in ps} for s,ps in patients.items()}
    with (HERE/'score_hard_supplement_reads.jsonl').open('x') as log:
        for r in seal['rows']:
            scope='fit12' if r['fit'] else 'heldout4'; e=masks[r['sample_id']]
            assert e['patient']==r['patient'] and '/train/labels/' in e['path']
            with open(e['path'],'rb') as f: b=f.read()
            log.write(json.dumps({'sample':r['sample_id'],'patient':r['patient'],
              'path':e['path'],'sha256':e['expected_sha256'],
              'purpose':'supplementary hard mask metric: recover native and 224 Dice/IoU omitted from first summary'})+'\n')
            assert hashlib.sha256(b).hexdigest()==e['expected_sha256']
            y=np.asarray(Image.open(__import__('io').BytesIO(b)).convert('L'))==255
            file=d/'predictions'/f"{r['index']}.npz"
            assert sha256(file)==r['sha256']
            with np.load(file,allow_pickle=False) as z: packed=z['hard']
            p=np.unpackbits(packed,axis=-1,count=512).astype(bool)
            for scale,pp,yy in [('native512',p,y),('224',resize224(p.astype(np.float32))>=.5,
                                                resize224(y.astype(np.float32))>=.5)]:
                tp=np.count_nonzero(pp&yy);counts[scope][r['patient']][scale]+=np.array(
                    [tp,np.count_nonzero(pp)-tp,np.count_nonzero(yy)-tp],np.int64)
    out={}
    for scope,ps in patients.items():
        out[scope]={}
        for scale in ('native512','224'):
            by={}
            for p in ps:
                tp,fp,fn=counts[scope][p][scale]
                by[p]={'IoU':float(100*tp/(tp+fp+fn)),
                       'Dice':float(200*tp/(2*tp+fp+fn)),
                       'TP':int(tp),'FP':int(fp),'FN':int(fn)}
            vals=np.array([[v['IoU'],v['Dice']] for v in by.values()])
            out[scope][scale]={'patient_mean':vals.mean(0).tolist(),
                               'patient_sd_ddof1':vals.std(0,ddof=1).tolist(),
                               'patients':by}
    write_json(HERE/'hard_metrics.json',out)
    print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
