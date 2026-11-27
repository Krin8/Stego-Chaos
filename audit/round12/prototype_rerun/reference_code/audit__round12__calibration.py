"""Round 12 reducers, applied to patient-pooled scores in percentage points."""
import itertools
import numpy as np

def bootstrap(differences):
    d=np.asarray(differences,dtype=float)
    if d.shape!=(20,) or not np.isfinite(d).all():
        raise ValueError('Expected 20 paired patient differences')
    ids=np.random.default_rng(20261015).integers(0,len(d),size=(10000,len(d)))
    return np.percentile(d[ids].mean(axis=1),[.5,99.5]).tolist()

def select(cells,values,indices):
    scales=sorted(set(s for s,t in cells))
    thresholds=sorted(set(t for s,t in cells))
    score=np.take(values[...,0],indices,axis=1).mean(axis=(1,2))
    def rank(i):
        s,t=cells[i]
        distance=abs(scales.index(s)-scales.index(1))+abs(thresholds.index(t)-thresholds.index(.5))
        return (float(score[i]),-distance,s,t)
    return max(range(len(cells)),key=rank)

def analyze(cells,values,folds,reference):
    # input layout: cell, patient in fixed order, organ, metric (IoU, Dice)
    x=np.asarray(values,dtype=float)
    if x.ndim!=4 or x.shape[:2]!=(len(cells),20) or x.shape[2] not in (1,4) or x.shape[-1]!=2 or not np.isfinite(x).all():raise ValueError('Invalid patient score array')
    if sorted(itertools.chain.from_iterable(folds))!=list(range(20)) or len(folds)!=5 or any(len(f)!=4 for f in folds):raise ValueError('Invalid held-out folds')
    allids=np.arange(20)
    chosen=[];oof=np.empty_like(x[0])
    for test in folds:
        train=np.setdiff1d(allids,test)
        i=select(cells,x,train)
        chosen.append(cells[i]);oof[test]=x[i,test]
    final=cells[select(cells,x,allids)]
    d=(oof-x[cells.index(reference)]).mean(axis=1)[:,0]
    ci=bootstrap(d);unstable=sum(c!=final for c in chosen)
    def edges(cell):
        return [len(set(col))>1 and val in (min(col),max(col)) for val,col in zip(cell,zip(*cells))]
    return dict(oof=oof.tolist(),mean=oof.mean(axis=0).tolist(),sample_sd=oof.std(axis=0,ddof=1).tolist(),
                selected=chosen,edges=[edges(c) for c in chosen],all20=final,all20_edges=edges(final),folds_differ=unstable,
                gain=float(d.mean()),ci99=ci,adopt=bool(d.mean()>=2 and ci[0]>0 and unstable<3))

if __name__=='__main__':
    # No project data. Ties go to (1,.5); each fold must ignore its own patients.
    grid=[(1,t) for t in [.5,.4,.3,.25,.2,.15]];x=np.zeros((6,20,1,2))
    f=[list(range(i,i+4)) for i in range(0,20,4)]
    assert analyze(grid,x,f,(1,.4))['all20']==(1,.5)
    x[2]=10
    assert analyze(grid,x,f,(1,.4))['adopt']
    x[1,:4]=1000
    assert analyze(grid,x,f,(1,.4))['selected'][0]==(1,.3)
    print('Synthetic tie-break, gain gate, and held-out-patient exclusion passed; zero patient data used.')
