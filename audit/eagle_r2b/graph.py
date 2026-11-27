import numpy as np
from scipy import sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import cg,spsolve
FLOOR=1e-6
def residual(A,x,b):
    d=np.linalg.norm(b);err=np.linalg.norm(A@x-b)
    return float(err/d if d else err)
def check(p,err):
    stat=dict(min=float(p.min()),max=float(p.max()),residual=float(err))
    if not np.isfinite(p).all() or not np.isfinite(err) or err>1e-8 or stat['min'] < -1e-6 or stat['max']>1+1e-6:raise ArithmeticError(str(stat))
    return stat
def harmonic(G,fg,bg,m0):
    G=G.copy();G.data[G.data<=FLOOR]=0;G.eliminate_zeros()
    u=np.flatnonzero(~(fg|bg));out=fg.astype(float);err=0;free_count=free_px=0
    if len(u):
        H=G[u][:,u];n,lab=csgraph.connected_components(H,directed=False)
        a=np.asarray(G[u][:,fg].sum(axis=1)).ravel();b=np.asarray(G[u][:,bg].sum(axis=1)).ravel()
        f=np.bincount(lab,weights=a>0,minlength=n)>0;z=np.bincount(lab,weights=b>0,minlength=n)>0
        free_count=int((~(f|z)).sum());free=~(f|z)[lab];free_px=int(free.sum())
        out[u[free]]=m0[u[free]];out[u[(f&~z)[lab]]]=1
        both=(f&z)[lab]
        if both.any():
            H=H[both][:,both];rhs=a[both];A=sp.diags(np.asarray(H.sum(axis=1)).ravel()+rhs+b[both])-H
            x=spsolve(A,rhs);err=residual(A,x,rhs);out[u[both]]=x
    return out,dict(**check(out,err),unseeded=free_count,unseeded_pixels=free_px)
def normalized(S,v,alpha):
    A=sp.eye(len(v),format='csr')-alpha*S
    def solve(b):
        x,flag=cg(A,b,rtol=1e-12,atol=0)
        if flag:raise ArithmeticError(f'CG flag {flag}')
        return x,residual(A,x,b)
    x,e=solve(v);y,f=solve(np.ones_like(v))
    if np.any(y<=0):raise ArithmeticError('nonpositive denominator')
    out=x/y
    return out,dict(**check(out,max(e,f)),unseeded=0,unseeded_pixels=0)
