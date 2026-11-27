from helpers import *
R=guard();index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};rows=[]
for seq in ('T1DUAL','T2SPIR'):
 acc={}
 for r in read(BASE/seq/'records.json'):
  y=np.array(Image.open(index[r['sample_id']]));inside=p.inverse_grid(np.ones((28,28)),r,'nearest',0)>0
  for o in ORGANS:
   yy=target(y,o);v=acc.setdefault((r['patient_id'],o),np.zeros(2,np.int64));v+=np.array([(yy&inside).sum(),yy.sum()])
 for (patient,o),(hit,total) in acc.items():rows.append(dict(sequence=seq,patient=patient,organ=o,inside=int(hit),total=int(total),coverage=float(hit/max(1,total))))
dump(OUT/'crop_coverage.json',rows);print('crop coverage rows',len(rows))
