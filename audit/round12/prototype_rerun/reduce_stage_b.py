"""Apply predeclared patient-level reducers to native confusion counts."""
import csv,itertools,collections
from common import *
from calibration import analyze,select,bootstrap
guard(False)
groups=read(OUT/'predictions/groups.json')
protos=read(OUT/'prototype_predictions/groups.json')
folds=read(ROOT/'audit/round9/AMENDED_FOLDS.json')
reference={'CT':(1,.4),'T1DUAL':(1,.5),'T2SPIR':(.5,.4)}
cv={}; pairing=[]; oof_rows=[]; raw_rows=[]
def metrics(counts):
    tp,fp,fn=np.moveaxis(counts,-1,0)
    def pct(n,d):return np.divide(100.*n,d,out=np.zeros_like(n,dtype=float),where=d!=0)
    return np.stack([pct(tp,tp+fp+fn),pct(2*tp,2*tp+fp+fn)],axis=-1)
def raw(seq,arm,fit,grid,cnts,vals,m):
    for j,(s,t) in enumerate(grid):
        for i,p in enumerate(m['patients']):
            for k,o in enumerate(m['organs']):
                raw_rows.append([seq,arm,fit,s,t,p,o,*cnts[j,i,k],*vals[j,i,k]])
with np.load(OUT/'stage_b_counts.npz',allow_pickle=False) as data:
    for seq,m in groups.items():
        patients=m['patients'];cells=m['cells'];counts=data[seq];values=metrics(counts);cv[seq]={}
        tests=[[patients.index(p) for p in f['test']] for f in folds[seq]]
        for arm in dict.fromkeys(c[1] for c in cells):
            ids=[i for i,c in enumerate(cells) if c[1]==arm]
            grid=[tuple(cells[i][2:]) for i in ids]
            x=analyze(grid,values[ids],tests,reference[seq]);cv[seq][arm]=x
            x['scope']='transductive all-20 fit' if arm in m.get('N3',{}) else 'no fit'
            x['grid_scores']=[dict(scale=s,tau=t,organ_metrics=values[i].mean(axis=0).tolist()) for i,(s,t) in zip(ids,grid)]
            raw(seq,arm,x['scope'],grid,counts[ids],values[ids],m)
        if seq=='CT':
            for arm in ['P-B12','P-V12']:
                oof=np.full((20,1,2),np.nan);chosen=[];edges=[];training=[]
                abst=np.zeros(3,dtype=int);missing=np.zeros(3,dtype=int)
                for n,test in enumerate(tests,1):
                    f=protos[f'{arm}/fold{n}'];train=[patients.index(p) for p in f['fit_patients']]
                    assert set(train).isdisjoint(test) and len(train)==16
                    cnt=data[f'{arm}_fold{n}'];v=metrics(cnt);grid=[(1.,t) for t in f['thresholds']]
                    assert np.array_equal((cnt[...,0]+cnt[...,2])[0],(counts[...,0]+counts[...,2])[0])
                    j=select(grid,v,train);chosen.append(grid[j]);edges.append([False,j in (0,len(grid)-1)])
                    oof[test]=v[j,test];training.append(v[:,train,:,0].mean(axis=(1,2)).tolist())
                    sizes=np.array([1,len(test),len(f['test_indices'])])
                    abst+=int(f['naming_abstained'])*sizes;missing+=int(f['liver_prototype_absent'])*sizes
                    raw(seq,arm,n,grid,cnt,v,m)
                assert np.isfinite(oof).all()
                cv[seq][arm]=dict(scope='fold-local teacher and prototypes',oof=oof.tolist(),mean=oof.mean(0).tolist(),sample_sd=oof.std(0,ddof=1).tolist(),selected=chosen,edges=edges,fit_grid_mean_iou=training,n3_abstentions=abst.tolist(),liver_prototype_absent=missing.tolist())
        for arm,x in cv[seq].items():
            for n,test in enumerate(tests,1):
                for i in test:
                    for k,o in enumerate(m['organs']):
                        oof_rows.append([seq,arm,x['scope'],n,patients[i],o,*x['selected'][n-1],*x['oof'][i][k]])
for a,b in itertools.combinations(['P-B12','P-V12','B12','V12','base','shift'],2):
    d=(np.array(cv['CT'][a]['oof'])-cv['CT'][b]['oof'])[:,0,:]
    pairing.append(dict(a=a,b=b,mean=d.mean(0).tolist(),ci99=[bootstrap(d[:,i]) for i in [0,1]]))
def write_csv(name,header,rows):
    with (OUT/name).open('x',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
write_csv('native_patient_scores.csv',['sequence','arm','fit','scale','tau','patient','organ','TP','FP','FN','IoU_pct','Dice_pct'],raw_rows)
write_csv('oof_patient_scores.csv',['sequence','arm','fit_scope','fold','patient','organ','scale','tau','IoU_pct','Dice_pct'],oof_rows)
dump(OUT/'cv_results.json',cv);dump(OUT/'paired_CT.json',pairing)
for a,x in cv['CT'].items():print(a,x['mean'],x['selected'])
for s,x in cv.items():print(s,x['base']['gain'],x['base']['adopt'],x['base']['all20'])
for d in pairing:
    if d['a']=='P-'+d['b']:print(d)
