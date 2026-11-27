from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import ast, json, sys, hashlib, multiprocessing as mp
import numpy as np
from scipy import ndimage as nd
p=Path(__file__).resolve().parent
audit=p.parent
r2=audit/'eagle_r2b'
r3=audit/'eagle_r3'
sys.path.insert(0,str(r2))
import inherited as s
from graph import harmonic,FLOOR
def read(q):return json.loads(q.read_text())
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
records=read(audit/'naming/image_records.json')
old=read(r3/'prediction_seal.json')['rows']
stage=sys.argv[1]
grid=[.5,.4,.3,.25,.2,.15,.1]
take=np.arange(224)*512//224
def init():
    if stage=='grid':
        source=audit/'eagle_r1/predict.py'
        fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='semantic')
        ns=dict(vars(s),records=records,tokens=np.load(audit/'improve/B2_448_features.npy',mmap_mode='r'),grid=s.g)
        exec(compile(ast.Module([fn],[]),str(source),'exec'),ns);s.sem_r1=ns['semantic']
def exponent(x):
    d=np.abs(x.ravel()[s.left]-x.ravel()[s.right]);return -.5*(d/max(5.,np.median(d)))**2
def otsu(im,g):
    labels,n=nd.label(im>.05,np.ones((3,3)))
    if not n:return None,'empty body'
    area=np.bincount(labels.ravel());area[0]=0
    body=nd.binary_fill_holes(labels==area.argmax())
    h=np.histogram(g[body],bins=256,range=(0.,1.))[0]
    if (h>0).sum()<2:return None,'degenerate histogram'
    a=h.cumsum()[:-1];b=h.sum()-a;total=(np.arange(256)*h).sum()
    sums=(np.arange(256)*h).cumsum()[:-1];ok=(a>0)&(b>0)
    score=np.full(255,-np.inf);score[ok]=(float(total)*a[ok]-float(h.sum())*sums[ok])**2/(a[ok].astype(float)*b[ok])
    return float((score.argmax()+1)/256),'valid'
def sample(i):
    r=records[i];assert r['split']=='train' and '/train/images/' in r['image']
    prior=old[str(i)];name=f'{i:04d}.npz';src=audit/'eagle_gate1h/train_predictions'/name
    assert sha(src)==prior['native_sha256']
    with np.load(src) as z:v=s.inverse(z['original_field'],r['box']);f1=z['F1']
    im=s.image(r['image']);assert s.inputs[str(Path(r['image']))]==prior['image_sha256']
    g=s.guided(im,v);assert np.array_equal(s.finish(g),f1)
    ref=r3/'predictions'/name;assert sha(ref)==prior['sha256']
    bits=lambda mask:np.packbits(mask[np.ix_(take,take)])
    masks={};tau=None;reason=None
    with np.load(ref) as z:
        masks['T1_0.30']=bits(s.finish(g>=.30))
        assert np.array_equal(masks['T1_0.30'],z['D2_0.30'])
        if stage=='grid':
            m=v>=.5
            for t in grid:
                if t!=.30:masks[f'T1_{t:.2f}']=bits(s.finish(g>=t))
            tau,reason=otsu(im,g);masks['TAUTO']=bits(s.finish(g>=tau) if tau is not None else np.zeros_like(m))
            if m.any():
                hu=im.astype(float)*400-150;energy=exponent(hu)
                fg=nd.binary_erosion(m,structure=s.disk(16)).ravel();bg=~nd.binary_dilation(m,structure=s.disk(16)).ravel()
            for arm,key in [('T2','W1_16'),('T3','W3_16')]:
                prob=m
                if m.any():
                    if arm=='T3':
                        energy+=exponent(np.hypot(*np.gradient(hu)))+exponent(np.sqrt(np.maximum(0,nd.uniform_filter(hu**2,3)-nd.uniform_filter(hu,3)**2)))
                        sem,_=s.semantic(i);energy+=np.log(sem)
                    G=s.graph(np.maximum(FLOOR,np.exp(energy)));prob=harmonic(G,fg,bg,m.ravel())[0].reshape(m.shape);del G
                for t in grid:masks[f'{arm}_{t:.2f}']=bits(s.finish(prob>=t))
            src2=r2/'train_predictions'/name;assert sha(src2)==prior['r2_sha256']
            with np.load(src2) as zz:
                for k,h in [('T1','F1'),('T2','W1_16'),('T3','W3_16')]:assert np.array_equal(masks[k+'_0.50'],zz[h])
    dest=p/stage/name;np.savez(dest,**masks)
    return str(i),dict(sha256=sha(dest),otsu=tau,status=reason)
if __name__=='__main__':
    assert stage in ('first','grid')
    assert sha(p/'PROTOCOL.md')==(p/'PROTOCOL.sha256').read_text().split()[0]
    verified={}
    def verify(q,h):
        assert sha(q)==h,q;verified[str(q)]=h
    for folder,names in [(r2,['train_seal.json','inherited.py','graph.py','predict.py']),(r3,['prediction_seal.json','metrics.json'])]:
        for ln in (folder/'MANIFEST.sha256').read_text().splitlines():
            h,f=ln.split();verify(folder/f,h)
        for f in names:verify(folder/f,read(folder/'manifest.json')[f])
    ins=read(r2/'train_seal.json')['inputs']
    for q in [audit/'naming/image_records.json',audit/'eagle_gate1h/train_seal.json']+([audit/'eagle_r1/predict.py',audit/'improve/B2_448_features.npy'] if stage=='grid' else []):verify(q,ins[str(q)])
    if stage=='grid':assert read(p/'first_check.json')['passed']
    ids=[i for i,r in enumerate(records) if r['split']=='train'];assert len(ids)==1869 and set(map(int,old))==set(ids)
    (p/stage).mkdir();rows={}
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn'),initializer=init) as ex:
        for i,row in ex.map(sample,ids,chunksize=4):
            rows[i]=row
            if len(rows)%100==0:print(stage,len(rows),flush=True)
    dest=p/(stage+'_seal.json');dest.write_text(json.dumps(dict(rows=rows,labels=0,inputs=verified,script=sha(Path(__file__))),indent=1))
    (p/(stage+'_seal.sha256')).write_text(sha(dest)+'  '+dest.name+'\n')
