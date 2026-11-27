import inherited as s
from graph import harmonic,normalized,FLOOR,check
import numpy as np
from scipy import ndimage as nd
from pathlib import Path
import ast,json,time,sys,os,traceback
p=s.p;track=s.track
stage=sys.argv[1]
assert stage in ['panel','train','val']
def read(path):return json.loads(track(path).read_text())
assert s.digest(track(p/'PROTOCOL.md'))==track(p/'PROTOCOL.sha256').read_text().split()[0]
assert len(read(p/'tests.json'))==3
for f in ['predict.py','graph.py','inherited.py','tests.py']:track(p/f)
records=read('audit/naming/image_records.json')
r2seal=read('audit/eagle_gate1h/train_seal.json')
tokens=np.load(track('audit/improve/B2_448_features.npy'),mmap_mode='r')
fnsource=track('audit/eagle_r1/predict.py')
fn=next(n for n in ast.parse(fnsource.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='semantic')
ns=dict(vars(s),records=records,tokens=tokens,grid=s.g)
exec(compile(ast.Module([fn],[]),str(fnsource),'exec'),ns)
s.sem_r1=ns['semantic']
settings=[f'N1_{a}' for a in [.95,.99,.995]]+[f'W{a}_{r}' for a in [1,2,3] for r in [6,10,16]]
ids=r2seal['indices'];panel=[ids[j] for j in np.linspace(0,len(ids)-1,8,dtype=int)]
if stage=='panel':ids=panel
else:assert read(p/'panel_decision.json')['passed']
if stage=='val':
    frozen=read(p/'freeze.json');assert frozen['passes'];settings=[frozen['selected']]
    ids=[i for i,r in enumerate(records) if r['split']=='val']
    naming=read('audit/naming/inductive_s0_naming.json');chosen=naming['N3']['selected_cluster']
    centers=np.load(track('audit/final_pipeline_n3/inductive_seed0_centers.npy'))
def exponent(v):
    d=np.abs(v.ravel()[s.left]-v.ravel()[s.right]);return -.5*(d/max(5.,np.median(d)))**2
def run(i):
    start=time.monotonic();r=records[i];assert r['split']==('val' if stage=='val' else 'train')
    im=s.image(r['image'])
    if stage!='val':
        name=f'{i:04d}.npz';path=track('audit/eagle_gate1h/train_predictions/'+name)
        assert s.inputs[str(path)]==r2seal['prediction_hashes'][name]
        with np.load(path) as pred:field=pred['original_field'];saved=pred['F1']
    else:
        x=tokens[i].reshape(784,-1);d=np.maximum(0,(x*x).sum(1)[:,None]+(centers*centers).sum(1)-2*x@centers.T)
        z=np.exp(-(d-d.min(1,keepdims=True))/naming['temperature'])
        field=(z[:,chosen]/z.sum(1)).reshape(28,28) if chosen is not None else np.zeros((28,28),np.float32)
    v=s.inverse(field,r['box']);m=v>=.5
    row=dict(index=i,patient=r['patient'],stats={},area={},seconds={},empty_M0=not m.any());packed={}
    row['seconds']['shared_input']=time.monotonic()-start
    def add(k,b):
        row['area'][k]=int(b.sum());take=np.arange(224)*512//224
        packed[k]=np.packbits(b[np.ix_(take,take)])
    t=time.monotonic();base=s.finish(s.guided(im,v));add('F1',base);row['seconds']['F1']=time.monotonic()-t
    if stage!='val':row['parity_diff']=int((base!=saved).sum())
    t=time.monotonic();add('soft',s.finish(v));row['stats']['soft']=dict(**check(v,0),unseeded=0,unseeded_pixels=0);row['seconds']['soft']=time.monotonic()-t
    hu=im.astype(float)*400-150;t=time.monotonic();energy=exponent(hu)
    def weights():return s.graph(np.maximum(FLOOR,np.exp(energy)))
    G=weights();row['seconds']['HU_graph']=time.monotonic()-t
    d=np.asarray(G.sum(1)).ravel();inv=1/np.sqrt(d);S=G.multiply(inv[:,None]).multiply(inv).tocsr()
    for key in settings:
        if key.startswith('N'):
            t=time.monotonic();a=float(key.split('_')[1]);out,stat=normalized(S,v.ravel().astype(float),a)
            add(key,s.finish(out.reshape(m.shape)));row['stats'][key]=stat;row['seconds'][key]=time.monotonic()-t
    requested=[int(k[1]) for k in settings if k.startswith('W')]
    for arm in range(1,max(requested,default=0)+1):
        if arm==2:
            t=time.monotonic();energy+=exponent(np.hypot(*np.gradient(hu)))+exponent(np.sqrt(np.maximum(0,nd.uniform_filter(hu**2,3)-nd.uniform_filter(hu,3)**2)))
            G=weights();row['seconds']['texture_graph']=time.monotonic()-t
        if arm==3:
            t=time.monotonic();sem,row['semantic']=s.semantic(i);energy+=np.log(sem);G=weights();row['seconds']['semantic_graph']=time.monotonic()-t
        for key in [k for k in settings if k.startswith(f'W{arm}_')]:
            t=time.monotonic();radius=int(key.split('_')[1]);fg=nd.binary_erosion(m,structure=s.disk(radius));bg=~nd.binary_dilation(m,structure=s.disk(radius))
            out,stat=harmonic(G,fg.ravel(),bg.ravel(),m.ravel()) if m.any() else (m,dict(min=0.,max=0.,residual=0.,unseeded=0,unseeded_pixels=0))
            add(key,s.finish(out.reshape(m.shape)));row['stats'][key]=stat;row['seconds'][key]=time.monotonic()-t
    row['seconds']['wall']=time.monotonic()-start
    return row,packed
folder=p/(stage+'_predictions');folder.mkdir(exist_ok=False)
rows=[];digests={}
try:
    for i in ids:
        row,packed=run(i);rows.append(row);path=folder/f'{i:04d}.npz'
        np.savez(path,**packed);digests[str(i)]=s.digest(path)
        with (p/(stage+'_rows.jsonl')).open('a') as f:f.write(json.dumps(row,default=lambda x:x.tolist())+'\n')
        if len(rows)%50==0 or stage=='panel':print(stage,len(rows),i,flush=True)
    s.dump(stage+'_seal.json',dict(predictions=digests,inputs=s.inputs,labels=0))
    if stage=='panel':
        pts=sorted({r['patient'] for r in rows},key=int);ratios={};fails=[]
        for k in ['soft']+settings:
            ratios[k]={}
            for pt in pts:
                a=sum(r['area'][k] for r in rows if r['patient']==pt);b=sum(r['area']['F1'] for r in rows if r['patient']==pt)
                ratio=a/b if b else (1. if not a else None);ratios[k][pt]=ratio
                if ratio is None or not .5<=ratio<=2:fails.append([k,pt,ratio])
        s.dump('panel_decision.json',dict(passed=not fails and all(r['parity_diff']==0 for r in rows),area_failures=fails,ratios=ratios))
except Exception:
    s.dump(stage+'_failure.json',dict(index=i,error=traceback.format_exc(),inputs=s.inputs));raise
