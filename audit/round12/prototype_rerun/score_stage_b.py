"""Pool sealed native prediction bits, reading each verified mask once for scoring."""
import io
from common import *
from data import CHAOS
guard(True)
receipt=read(OUT/'STAGE_B_INTEGRITY_PASS.json')
events=OUT/'mask_integrity_opens.jsonl'
assert receipt['matched']==3333 and receipt['mismatches']==0 and sha(events)==receipt['events_sha256']
registry={e['sample']:e for e in map(json.loads,events.read_text().splitlines())}
groups=read(OUT/'predictions/groups.json')
protos=read(OUT/'prototype_predictions/groups.json')
folds=read(ROOT/'audit/round9/AMENDED_FOLDS.json')
assert sha(ROOT/'audit/round9/AMENDED_FOLDS.json')==read(ROOT/'audit/round9/STAGE_A_SEAL_AMENDED.json')['files']['AMENDED_FOLDS.json']
ct=read(groups['CT']['records'])
for key,fit in protos.items():
    records=read(fit['records'])
    assert [r['sample_id'] for r in records]==[r['sample_id'] for r in ct]
    fold=folds['CT'][fit['fold']-1]
    for partition,col in [('test','test'),('fit','train')]:
        assert set(fold[col])==set(fit[partition+'_patients'])
        assert set(fit[partition+'_indices'])=={i for i,r in enumerate(ct) if r['patient'] in fold[col]}
    assert len(fit['fit_patients'])==16 and len(fit['test_patients'])==4
pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1,dtype=np.uint8)
def tally(path,truth,n):
    with np.load(path,allow_pickle=False) as z: bits=z['bits']
    if bits.ndim==3: bits=bits[:,None]
    assert bits.shape==(n,*truth.shape)
    def count(x):
        return (np.bitwise_count(x) if hasattr(np,'bitwise_count') else pop[x]).sum(axis=(-2,-1),dtype=np.int64)
    tp=count(bits & truth)
    return np.stack([tp,count(bits)-tp,count(truth)-tp],axis=-1)
counts={k.replace('/','_'):np.zeros((6,20,1,3),np.int64) for k in protos}
with (OUT/'mask_score_opens.jsonl').open('x',buffering=1) as log:
    for seq,m in groups.items():
        rows=read(m['records'])
        counts[seq]=np.zeros((len(m['cells']),20,len(m['organs']),3),np.int64)
        for i,r in enumerate(rows):
            e=registry[r['sample_id']]
            pid=str(r.get('patient_id',r.get('patient')))
            assert (seq,i,pid)==(e['sequence'],e['slice'],e['patient'])
            path=Path(e['path']);assert not path.stat().st_flags & 0x40000000
            with path.open('rb') as stream:
                log.write(json.dumps(dict(sequence=seq,patient=pid,slice=i,sample=e['sample'],path=str(path),utc=now(),purpose='Stage B native pooled counts for declared fold calibration and held-out scoring'))+'\n')
                payload=stream.read()
            assert hashlib.sha256(payload).hexdigest()==e['actual_sha256']
            with io.BytesIO(payload) as buf:
                if seq=='CT': y=np.asarray(CHAOS._load_mask(buf,'CT'))
                else:
                    with Image.open(buf) as im:y=np.array(im)
            assert list(y.shape)==r['shape']
            truth=np.packbits(np.stack([y==c for c in ([1] if seq=='CT' else [63,126,189,252])]),axis=-1)
            j=m['patients'].index(pid)
            counts[seq][:,j]+=tally(OUT/'predictions'/seq/f'{i:04}.npz',truth,len(m['cells']))
            if seq=='CT':
                for key in protos:
                    counts[key.replace('/','_')][:,j]+=tally(OUT/'prototype_predictions'/key/'predictions'/f'{i:04}.npz',truth,6)
        print(seq,len(rows),'complete',flush=True)
np.savez(OUT/'stage_b_counts.npz',**counts)
