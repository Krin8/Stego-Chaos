from common import *
import argparse,time
from scipy.special import expit
from scipy.sparse import csr_matrix,eye
from scipy.sparse.linalg import cg
from threadpoolctl import threadpool_limits
from src2.preprocessing import load_image
threadpool_limits(1)
torch.set_num_threads(1)
pa=argparse.ArgumentParser()
pa.add_argument('split',choices=['train','val'])
args=pa.parse_args()
def closed(event,a):
    if event=='open' and not isinstance(a[0],int) and any(t in str(a[0]) for t in ['/Ground/','/labels/','scoring_masks','_results.json']):raise PermissionError(str(a[0]))
sys.addaudithook(closed)
assert sha(OUT/'PROTOCOL.md')==(OUT/'PROTOCOL.sha256').read_text().split()[0]
cfg=read('src_eagle/configs/ct_seed0_full.json')
manifest=read('audit/naming/stageA_manifest.json')
assert sha(track('audit/naming/stageA_manifest.json'))==track('audit/naming/stageA_manifest.sha256').read_text().split()[0]
for key,path in [('inductive_s0_centers.npy','audit/final_pipeline_n3/inductive_seed0_centers.npy'),('inductive_s0_naming.json','audit/naming/inductive_s0_naming.json'),('inductive_s0_grids.npy','audit/naming/inductive_s0_grids.npy'),('image_records.json','audit/naming/image_records.json')]:
    assert sha(track(path))==manifest['output_sha256'][key]
centers=array('audit/final_pipeline_n3/inductive_seed0_centers.npy')
naming=read('audit/naming/inductive_s0_naming.json')
chosen=naming['N3']['selected_cluster'];assert chosen==naming['N2']['selected_cluster']
records=read('audit/naming/image_records.json'); raw=array('audit/naming/inductive_s0_grids.npy')
tokens=array('audit/improve/B2_448_features.npy')
fns=reuse('audit/final_pipeline/segment_ct.py',['inverse_grid','resize224','guided','largest','distances','predict_features'])
for path in [OUT/'common.py',OUT/'predict.py',OUT/'score.py',OUT/'PROTOCOL.md','src2/preprocessing.py','src2/metrics.py']:track(path)
ids=[i for i,r in enumerate(records) if r['split']==args.split]
settings=[(arm,alpha) for arm in range(1,5) for alpha in [.90,.95,.99]]
if args.split=='val':
    freeze=read(OUT/'freeze.json');assert freeze['passes'];settings=[tuple(freeze['setting'])]
grid=np.arange(512**2,dtype=np.int32).reshape(512,512)
left=np.concatenate([g.ravel() for g in (grid[:,:-1],grid[:-1],grid[:-1,:-1],grid[:-1,1:])])
right=np.concatenate([g.ravel() for g in (grid[:,1:],grid[1:],grid[1:,1:],grid[1:,:-1])])
disk=np.sum(np.mgrid[-3:4,-3:4]**2,axis=0)<=9
def semantic(i):
    y,x,s=records[i]['box'];axis=np.arange(512)
    def interp(start):
        pos=np.clip((axis-start+.5)*28/s-.5,0,27)
        idx=pos.astype(int);return idx,np.minimum(idx+1,27),pos-idx
    y0,y1,dy=interp(y);x0,x1,dx=interp(x)
    indexes=[];weights=[]
    for yy,wy in [(y0,1-dy),(y1,dy)]:
        for xx,wx in [(x0,1-dx),(x1,dx)]:
            indexes.append((yy[:,None]*28+xx).ravel());weights.append((wy[:,None]*wx).ravel())
    feat=tokens[i].reshape(784,-1).astype(np.float64)
    gram=feat@feat.T
    # Dot products of bilinear interpolants from the 4 x 4 contributing patch pairs.
    def dot(a,b):
        v=np.zeros(len(a))
        for j in range(4):
            for k in range(4):v+=weights[j][a]*weights[k][b]*gram[indexes[j][a],indexes[k][b]]
        return v
    pix=grid.ravel();norm=np.sqrt(np.maximum(0,dot(pix,pix)))
    inside=((axis>=y)&(axis<y+s))[:,None]&((axis>=x)&(axis<x+s))[None,:]
    good=inside.ravel()&(norm>0);valid=good[left]&good[right]
    cs=np.clip(dot(left[valid],right[valid])/(norm[left[valid]]*norm[right[valid]]),-1,1)
    med=np.median(cs);mad=np.median(np.abs(cs-med))
    val=expit((cs-med)/max(mad,1e-8));w=np.ones(left.shape);w[valid]=val
    return w,dict(id=i,cos_median=med,mad=mad,quantiles=np.quantile(val,[0,.05,.5,.95,1]),sd=val.std(),valid_edges=int(valid.sum()))
def gaussian(field):
    delta=np.abs(field.ravel()[left]-field.ravel()[right]);sig=np.median(delta)
    return np.exp(-.5*(delta/sig)**2) if sig>0 else (delta==0).astype(float)
def finish(v):
    b=fns['largest'](v>=.5,np.ones((3,3),int))
    b=ndi.binary_fill_holes(b)
    return ndi.binary_closing(np.pad(b,3),structure=disk)[3:-3,3:-3]
folder=OUT/(args.split+'_fields');folder.mkdir(exist_ok=True)
if args.split=='train':
    dump('factor_check.json',[semantic(ids[j])[1] for j in np.linspace(0,len(ids)-1,8,dtype=int)])
    print('Factor check complete',flush=True)
def predict(i):
    r=records[i];started=time.monotonic()
    im=load_image(track(r['image']),cfg);features=np.asarray(tokens[i]);d=fns['distances'](features,centers)
    assert np.array_equal(d.argmin(1).reshape(28,28),raw[i])
    z=-(d-d.min(1,keepdims=True))/naming['temperature'];w=np.exp(z);w/=w.sum(1,keepdims=True)
    field=w[:,chosen].reshape(28,28) if chosen is not None else np.zeros((28,28),np.float32)
    soft=fns['inverse_grid'](field,r,mode='bilinear',outside=0);start=time.monotonic()
    base=finish(fns['guided'](im,soft));out={'F1':np.packbits(fns['resize224'](base).astype(bool))}
    times={'F1':time.monotonic()-start,'input':start-started}
    start=time.monotonic();hu=im.astype(float)*400-150
    w=gaussian(hu)
    for arm in range(1,max(a for a,_ in settings)+1):
        if arm==2:
            gy,gx=np.gradient(hu); w*=gaussian(np.hypot(gx,gy))
            w*=gaussian(np.sqrt(np.maximum(0,ndi.uniform_filter(hu**2,3)-ndi.uniform_filter(hu,3)**2)))
        if arm==3:w*=semantic(i)[0]
        nodes=np.arange(512**2)
        if arm==4:nodes=np.flatnonzero(ndi.binary_fill_holes(fns['largest'](im>.05,np.ones((3,3),int))).ravel())
        if not any(a==arm for a,_ in settings):continue
        graph=csr_matrix((w,(left,right)),shape=(512**2,512**2))
        graph=graph+graph.T
        if arm==4:graph=graph[nodes][:,nodes]
        deg=np.asarray(graph.sum(axis=1)).ravel();inv=np.zeros_like(deg);np.divide(1,np.sqrt(deg),out=inv,where=deg>0)
        graph=graph.multiply(inv[:,None]).multiply(inv).tocsr()
        p0=soft.ravel()[nodes].astype(float);times[f'graph{arm}']=time.monotonic()-start
        for _,alpha in [s for s in settings if s[0]==arm]:
            t=time.monotonic();A=eye(len(nodes),format='csr')-alpha*graph;b=(1-alpha)*p0
            sol,code=cg(A,b,x0=p0,rtol=8e-7,atol=0)
            assert code==0 and np.linalg.norm(A@sol-b)<=1e-6*np.linalg.norm(b)
            v=np.zeros(512**2);v[nodes]=sol
            key=f'R{arm}_{alpha:.2f}';out[key]=np.packbits(fns['resize224'](finish(v.reshape(512,512))).astype(bool))
            times[key]=time.monotonic()-t
        start=time.monotonic()
    out['times']=json.dumps(times)
    path=folder/f'{i:04d}.npz';tmp=folder/f'{i:04d}.tmp.npz';np.savez(tmp,**out);tmp.replace(path)
    return sha(path)
hashes={}
for j,i in enumerate(ids):
    hashes[str(i)]=predict(i)
    if j%50==0:print(args.split,j+1,'/',len(ids),flush=True)
dump(args.split+'_seal.json',dict(masks=hashes,inputs=INPUTS,labels_opened=0,protocol=sha(OUT/'PROTOCOL.md')))
