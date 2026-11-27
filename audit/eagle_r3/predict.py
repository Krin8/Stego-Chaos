from pathlib import Path
import json,hashlib,sys,ast,time,os
import numpy as np
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
p=Path(__file__).resolve().parent;root=p.parents[1];r2=root/'audit/eagle_r2b';out=p/'predictions'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path):return json.loads(path.read_text())
def dump(name,obj):(p/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def guard(ev,a):
    if ev=='socket.connect':raise PermissionError('offline')
    if ev=='open' and not isinstance(a[0],int) and any(t in str(a[0]) for t in ['scoring_masks','/labels/','/Ground/','val_predictions']):raise PermissionError(str(a[0]))
sys.addaudithook(guard)
def init():
    global helper,records,old,forms
    sys.path.insert(0,str(r2));import inherited as helper
    records=load(root/'audit/naming/image_records.json')
    old=load(root/'audit/eagle_gate1h/train_seal.json')['prediction_hashes']
    forms=load(r2/'train_seal.json')['predictions']
def sample(i):
    r=records[i];assert r['split']=='train'
    n=f'{i:04d}.npz';native=root/'audit/eagle_gate1h/train_predictions'/n;cache=r2/'train_predictions'/n
    assert sha(native)==old[n] and sha(cache)==forms[str(i)]
    with np.load(native) as data:v=helper.inverse(data['original_field'],r['box']);f1=data['F1']
    im=helper.image(r['image']);g=helper.guided(im,v);assert np.array_equal(helper.finish(g),f1)
    m0=v>=.5;take=np.arange(224)*512//224
    def pack(b):return np.packbits(b[np.ix_(take,take)])
    with np.load(cache) as a:
        saved={k:a[k] for k in ['F1','N1_0.995','W1_16','W2_16','W3_16']}
    assert np.array_equal(pack(f1),saved['F1'])
    saved.update({f'D2_{t:.2f}':pack(helper.finish(g>=t)) for t in [.45,.40,.35,.30]})
    for key,mask,radii in [('D1',f1,[4,8,12,16]),('D3',m0,[8,16])]:
        dist=nd.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape,np.inf)
        for radius in radii:saved[f'{key}_{radius}']=pack(helper.finish(dist<=radius))
    # pad with background to reproduce zero-border erosion
    inside=nd.distance_transform_edt(np.pad(m0,1))[1:-1,1:-1]
    sizes={str(rad):int(((dist<=rad)&(inside<=rad)).sum()) for rad in [6,10,16]}
    dest=out/n;np.savez(dest,**saved)
    return i,dict(sha256=sha(dest),image_sha256=helper.inputs[str(Path(r['image']))],native_sha256=old[n],r2_sha256=forms[str(i)],band=sizes)
if __name__=='__main__':
    assert sha(p/'PROTOCOL.md')==(p/'PROTOCOL.sha256').read_text().split()[0]
    assert load(r2/'status.json')['stage']=='complete'
    manifest=load(r2/'manifest.json');init()
    for name in ['train_seal.json','train_rows.jsonl','inherited.py','val_seal.json','val_metrics.json']:
        assert sha(r2/name)==manifest[name]
    ids=[i for i,r in enumerate(records) if r['split']=='train'];assert len(ids)==1869
    out.mkdir();rows={}
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        for i,r in pool.map(sample,ids,chunksize=4):
            rows[str(i)]=r
            if len(rows)%200==0:print('Predicted',len(rows),flush=True)
    dump('prediction_seal.json',dict(rows=rows,label_reads=0,inputs={str(f):sha(f) for f in [p/'PROTOCOL.md',p/'predict.py',p/'score.py',p/'report.py',r2/'inherited.py',r2/'manifest.json',r2/'MANIFEST.sha256',r2/'train_rows.jsonl',r2/'train_seal.json',root/'audit/naming/image_records.json',root/'audit/eagle_gate1h/train_seal.json']}))

