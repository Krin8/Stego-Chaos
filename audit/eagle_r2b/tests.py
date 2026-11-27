from graph import *
import json
from pathlib import Path
out={}
for name in ['chain','grid','weak_cut']:
    h=1 if name=='chain' else 17;w=17
    idx=np.arange(h*w).reshape(h,w);a=[];b=[]
    for dy,dx in ([(0,1)] if h==1 else [(0,1),(1,1),(-1,1),(1,0)]):
        a.extend(idx[:,:w-dx].ravel());b.extend(np.roll(idx,-dy,axis=0)[:,dx:].ravel())
    a,b=np.array(a),np.array(b);weight=np.ones(len(a))
    if name=='weak_cut':weight[(a%w<=7)!=(b%w<=7)]=FLOOR
    G=sp.csr_matrix((weight,(a,b)),shape=(h*w,h*w));G=G+G.T
    x=np.arange(h*w)%w
    y,stat=harmonic(G,x==0,x==16,x<=7)
    truth=(x<=7) if name=='weak_cut' else (1-x/16)
    stat['max_error']=float(np.abs(y-truth).max());out[name]=stat
    assert stat['max_error']<=1e-8 and stat['min']>=-1e-14 and stat['max']<=1+1e-14,stat
Path(__file__).with_name('tests.json').write_text(json.dumps(out,indent=2))
print(out)
