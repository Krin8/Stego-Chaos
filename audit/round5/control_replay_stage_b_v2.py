from common import *
run=sys.argv[1];D=OUT/'control'/run;m=read(D/'stageA_manifest.json');assert all(sha(D/n)==h for n,h in m['outputs'].items());start=now();R=guard(labels=True)
fit=read(D/'fit.json');rr=read(ROOT/'audit/naming/image_records.json');packed=np.load(D/'predictions_packed.npy',mmap_mode='r')
ys={224:np.load(ROOT/'audit/improve/scoring_masks_224.npy',mmap_mode='r'),512:np.load(ROOT/'audit/improve/scoring_masks_native.npy',mmap_mode='r')};result={rule:{kind:{str(res):{} for res in [224,512]} for kind in ['hard','F1']} for rule in ['N1','N2','N3']}
for j,i in enumerate(fit['indices']):
 pid=str(rr[i]['patient'])
 for ri,rule in enumerate(['N1','N2','N3']):
  for ki,kind in enumerate(['hard','F1']):
   pr=np.unpackbits(packed[j,ri,ki]).reshape(512,512).astype(bool)
   for res,p in [(512,pr),(224,resize224(pr).astype(bool))]:
    y=np.asarray(ys[res][i],bool);v=result[rule][kind][str(res)].setdefault(pid,[0,0,0]);c=[int((p&y).sum()),int((p&~y).sum()),int((~p&y).sum())];v[:]=[a+b for a,b in zip(v,c)]
summary={}
for rule,kinds in result.items():
 summary[rule]={}
 for kind,rs in kinds.items():
  summary[rule][kind]={}
  for res,ps in rs.items():
   a=np.array(list(ps.values()));iou=a[:,0]/a.sum(1);dice=2*a[:,0]/(a.sum(1)+a[:,0]);total=a.sum(0)
   summary[rule][kind][res]=dict(patients={pid:dict(tp=v[0],fp=v[1],fn=v[2],iou=float(iou[j]),dice=float(dice[j])) for j,(pid,v) in enumerate(ps.items())},iou_mean=float(iou.mean()),iou_sd=float(iou.std(ddof=1)),dice_mean=float(dice.mean()),dice_sd=float(dice.std(ddof=1)),pooled_iou=float(total[0]/total.sum()),pooled_dice=float(2*total[0]/(total.sum()+total[0])))
dump(D/'stageB_results.json',summary);dump(D/'stageB_ledger.json',dict(start=start,manifest_sealed=m['sealed'],manifest_sha256=sha(D/'stageA_manifest.json'),patients=sorted(set(fit['patients'])),label_access='Cached mask arrays contain all2341 samples; only indices of472 validation slices accessed for scoring',reads=R,source_sha256=sha(__file__)));print(json.dumps(summary['N3']['F1']['224'],indent=2))
