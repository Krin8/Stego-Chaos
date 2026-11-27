from verify import *
assert (out/'VERIFIED.json').is_file()
names={(r['fold'],r['feature_arm'],r['K']):r for r in read(A/'N1_N2_N3_ND_CHOICES_AMEND4.json')['records'] if r['snapshot']==0}
choices=[]
for f in range(5):
 gate();s=side(B/'selections'/f'fold_{f}.json')
 for arm,org in [('W','liver'),('R','spleen')]:
  grid={k:s['configs'][f'{arm}_b0_K{k}']['L1'][org] for k in (16,32,48)}
  k=min(grid,key=lambda k:(-grid[k]['training_patient_mean_iou'],k))
  scores={float(t):v for t,v in grid[k]['threshold_patient_mean_iou_grid'].items()}
  t=min(scores,key=lambda t:(-scores[t],abs(t-.30),-t))
  assert t==grid[k]['threshold_selected']
  r=names[f,arm,k]
  choices.append(dict(fold=f,arm=arm,organ=org,K=k,threshold=t,K_edge=k in (16,48),threshold_edge=t in (.1,.5),round24_K=s['selected'][arm]['K'],names={n:r[n][org] for n in ['N1','N2','N3','N_dense']},scores={str(k):v['training_patient_mean_iou'] for k,v in grid.items()}))
save('SELECTION.json',choices)
(out/'SELECTION.sha256').write_text(h(out/'SELECTION.json')+'  SELECTION.json\n')
for r in choices:print(r['fold'],r['arm'],r['K'],r['threshold'],r['names'])
