import hashlib,json,struct,zlib,time,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd, sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import cg,spsolve
from scipy.special import expit
p=Path(__file__).resolve().parent;root=p.parents[1]
inputs={}
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def track(path):
    path=Path(path)
    if not path.is_absolute():path=root/path
    if str(path) not in inputs:inputs[str(path)]=digest(path)
    return path
def dump(name,obj):(p/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def guard(event,args):
    if event=='socket.connect':raise PermissionError('offline')
    if event=='open' and not isinstance(args[0],int):
        s=str(args[0])
        if any(v in s for v in ['scoring_masks','/Ground/','/labels/']):raise PermissionError(s)
sys.addaudithook(guard)
def image(path):
    # Decode non-interlaced CT uint16 grayscale PNG with stdlib + numpy.
    raw=track(path).read_bytes();assert raw[:8]==b'\x89PNG\r\n\x1a\n'
    pos=8;data=[]
    while pos<len(raw):
        n=struct.unpack_from('>I',raw,pos)[0];tag=raw[pos+4:pos+8];v=raw[pos+8:pos+8+n];pos+=12+n
        if tag==b'IHDR':assert struct.unpack('>IIBBBBB',v)==(512,512,16,0,0,0,0)
        if tag==b'IDAT':data.append(v)
    rows=np.frombuffer(zlib.decompress(b''.join(data)),np.uint8).reshape(512,1025)
    out=np.zeros((513,1024),np.uint8)
    for j,row in enumerate(rows):
        a=row[1:];prev=out[j];v=out[j+1];f=int(row[0])
        if f==0:v[:]=a
        elif f==1:
            for k in range(2):v[k::2]=np.cumsum(a[k::2])
        elif f==2:v[:]=a+prev
        else:
            assert f in [3,4]
            for i,val in enumerate(a):
                l=int(v[i-2]) if i>=2 else 0;b=int(prev[i]);c=int(prev[i-2]) if i>=2 else 0
                if f==3:pred=(l+b)//2
                else:
                    t=l+b-c;dl,db,dc=abs(t-l),abs(t-b),abs(t-c)
                    pred=l if dl<=db and dl<=dc else b if db<=dc else c
                v[i]=(pred+int(val))&255
    return out[1:].view('>u2').astype(np.float32)/65535
def inverse(field,box):
    y,x,s=box;t=np.maximum(0,(np.arange(s,dtype=np.float32)+.5)*np.float32(28/s)-.5)
    lo=t.astype(int);hi=np.minimum(lo+1,27);b=(t-lo).astype(np.float32)
    sample=(1-b[:,None])*((1-b)*field[lo[:,None],lo]+b*field[lo[:,None],hi])+b[:,None]*((1-b)*field[hi[:,None],lo]+b*field[hi[:,None],hi])
    v=np.zeros((512,512),np.float32);Y,X=max(0,y),max(0,x);Y1,X1=min(y+s,512),min(x+s,512)
    v[Y:Y1,X:X1]=sample[Y-y:Y1-y,X-x:X1-x]
    return v
def guided(im,soft):
    filt=lambda x:nd.uniform_filter(x,17,mode='reflect')
    mi,mp=filt(im),filt(soft)
    a=(filt(im*soft)-mi*mp)/(filt(im*im)-mi*mi+.01)
    return np.clip(filt(a)*im+filt(mp-a*mi),0,1)
def disk(r):return np.sum(np.mgrid[-r:r+1,-r:r+1]**2,axis=0)<=r*r
def finish(v):
    lab,n=nd.label(v>=.5,np.ones((3,3),int))
    if not n:return np.zeros(v.shape,bool)
    ar=np.bincount(lab.ravel());ar[0]=0
    return nd.binary_closing(np.pad(nd.binary_fill_holes(lab==ar.argmax()),3),structure=disk(3))[3:-3,3:-3]
g=np.arange(512**2,dtype=np.int32).reshape(512,512)
left=np.concatenate([x.ravel() for x in [g[:,:-1],g[:-1],g[:-1,:-1],g[:-1,1:]]]);right=np.concatenate([x.ravel() for x in [g[:,1:],g[1:],g[1:,1:],g[1:,:-1]]])
def affinity(v):
    d=np.abs(v.ravel()[left]-v.ravel()[right]);s=np.median(d)
    return (d==0).astype(float) if s==0 else np.exp(-.5*(d/s)**2)
def graph(w):
    m=sp.csr_matrix((w,(left,right)),shape=(g.size,g.size));return m+m.T
def normalized(w,v,alpha):
    degree=np.asarray(w.sum(axis=1)).ravel()
    inv=np.divide(1,np.sqrt(degree),where=degree>0,out=np.zeros_like(degree))
    A=sp.eye(g.size,format='csr')-alpha*w.multiply(inv[:,None]).multiply(inv).tocsr()
    def solve(b):
        x,info=cg(A,b,rtol=8e-7);assert info==0 and np.linalg.norm(A@x-b)<=1e-6*np.linalg.norm(b)
        return x
    den=solve(np.ones(g.size));assert den.min()>0
    return (solve(v.ravel().astype(float))/den).reshape(g.shape)
def walker(w,v,r):
    m=v>=.5
    if not m.any():return m,0
    fg=nd.binary_erosion(m,structure=disk(r)).ravel();bg=~nd.binary_dilation(m,structure=disk(r)).ravel()
    u=np.flatnonzero(~(fg|bg));out=fg.astype(float)
    if not u.size:return out.reshape(g.shape),0
    G=w[u][:,u];G.eliminate_zeros()
    _,lab=csgraph.connected_components(G,directed=False)
    f=np.asarray(w[u][:,fg].sum(axis=1)).ravel();b=np.asarray(w[u][:,bg].sum(axis=1)).ravel()
    hasf=np.bincount(lab,weights=(f>0))[lab]>0;hasb=np.bincount(lab,weights=(b>0))[lab]>0
    free=~(hasf|hasb);out[u[free]]=v.ravel()[u[free]]
    out[u[hasf&~hasb]]=1
    both=hasf&hasb
    if both.any():
        G=G[both][:,both];D=np.asarray(G.sum(axis=1)).ravel()+f[both]+b[both]
        L=sp.diags(D)-G
        sol=spsolve(L,f[both]);assert np.isfinite(sol).all() and sol.min()>=-1e-6 and sol.max()<=1+1e-6,'Dirichlet probability range'
        assert np.linalg.norm(L@sol-f[both])<=max(1e-12,1e-6*np.linalg.norm(f[both]))
        out[u[both]]=sol
    return out.reshape(g.shape),int(free.sum())
def semantic(i):
    # Evaluate R1 bilinear cosine with the identical Gram method, then apply the R2 floor.
    w,v=sem_r1(i);validstats=dict(v)
    for key in ['quantiles','sd']:
        validstats[key]=(.2+.8*np.asarray(v[key])).tolist() if key=='quantiles' else .8*v[key]
    validstats['quantiles']=[max(float(np.nextafter(.2,1)),x) for x in validstats['quantiles']]
    return np.maximum(np.nextafter(.2,1),.2+.8*w),validstats
def execute():
    global records,tokens,sem_r1
    import ast
    source=track('audit/eagle_r1/predict.py');fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='semantic')
    assert digest(track(p/'PROTOCOL.md'))==track(p/'PROTOCOL.sha256').read_text().split()[0];track(p/'sanity.py')
    records=json.loads(track('audit/naming/image_records.json').read_text())
    seal=json.loads(track('audit/eagle_gate1h/train_seal.json').read_text())
    tokens=np.load(track('audit/improve/B2_448_features.npy'),mmap_mode='r',allow_pickle=False)
    ns=dict(globals(),grid=g);exec(compile(ast.Module([fn],[]),str(source),'exec'),ns);sem_r1=ns['semantic']
    ids=seal['indices'];assert all(records[i]['split']=='train' for i in ids)
    rows=[];areas={};errors=[]
    for j in np.linspace(0,len(ids)-1,8,dtype=int):
        i=ids[j];rec=records[i];name=f'{i:04d}.npz';path=track('audit/eagle_gate1h/train_predictions/'+name)
        assert digest(path)==seal['prediction_hashes'][name]
        with np.load(path) as pred:field=pred['original_field'];base=pred['F1']
        im=image(rec['image']);v=inverse(field,rec['box']);hu=im.astype(float)*400-150
        f1=finish(guided(im,v));sem,srange=semantic(i)
        row=dict(id=i,patient=rec['patient'],f1_diff=int(np.count_nonzero(f1!=base)),semantic=srange,empty_M0=not bool((v>=.5).any()),area={'F1':int(base.sum()),'soft':int(finish(v).sum())},free_nodes={})
        w=affinity(hu);G=graph(w)
        for alpha in [.95,.99,.995]:row['area'][f'N1_{alpha}']=int(finish(normalized(G,v,alpha)).sum())
        for arm in ['W1','W2','W3']:
            if arm=='W2':
                w*=affinity(np.hypot(*np.gradient(hu)))*affinity(np.sqrt(np.maximum(0,nd.uniform_filter(hu**2,3)-nd.uniform_filter(hu,3)**2)))
                G=graph(w)
            if arm=='W3':G=graph(w*sem)
            for r in [6,10,16]:
                key=f'{arm}_{r}'
                try:
                    out,free=walker(G,v,r);row['area'][key]=int(finish(out).sum());row['free_nodes'][key]=free
                except AssertionError as e:errors.append([i,key,str(e)])
        rows.append(row);dump('sanity_rows.json',rows);print(i,row['f1_diff'],row['area'],flush=True)
    dump('solver_errors.json',errors)
    dump('input_hashes.json',inputs)
if __name__=='__main__':execute()
