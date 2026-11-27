"""Verify exact cue gate on the actual MPS training device; no optimizer."""
from runtime import *
from sklearn.metrics import adjusted_rand_score
plan=read(A/'eagle_diag/feature_plan.json');fixed=read(A/'eicue_ec1/generation_summary.json')['fixed_rows'];ids=[plan['anchors'][j] for j in fixed];lookup={i:j for j,i in enumerate(plan['extraction_ids'])};cfg=read(ROOT/'src_eagle/configs/ct_seed0_full.json');sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];raw=Rows(A/'improve/B2_448_features.npy',ids)
with np.load(track(A/'eicue_ec1/cues.npz'),allow_pickle=False) as z:old={arm:z[arm] for arm in ['E0','E2']}
def sample(name,row,i):
 q=A/'eagle_diag'/name
 if q.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(q))
 with q.open('rb') as f:
  assert np.lib.format.read_magic(f)==(1,0);shape,fort,dtype=np.lib.format.read_array_header_1_0(f);assert not fort
  off=f.tell();n=int(np.prod(shape[1:]))*dtype.itemsize;f.seek(off+row*n);b=f.read(n);assert len(b)==n
 ACCESSES.append(dict(path=str(q),source_row=row,index=i,patient=REC[i]['patient'],sha256=hashlib.sha256(b).hexdigest()))
 return np.frombuffer(b,dtype).reshape(shape[1:]).copy()
rows=[]
for seed in [0,1]:
 torch.manual_seed(seed);head=Head().to('mps').eval()
 for row,i in zip(fixed,ids):
  t=F.normalize(torch.from_numpy(raw[i]).reshape(28,28,768).permute(2,0,1)[None],dim=1).to('mps');k=torch.from_numpy(sample('sample_keys.npy',lookup[i],i)).reshape(28,28,2304).permute(2,0,1)[None].to('mps');im=sample('sample_images.npy',lookup[i],i)
  with torch.inference_mode():res=head.residual(k);s=head(t,k)
  pre=(t+res).cpu();tc=t.cpu();delta=float((s-t).abs().max().cpu());resmax=float(res.abs().max().cpu());bit=torch.equal(pre.view(torch.int32),tc.view(torch.int32))
  f=s[0].permute(1,2,0).reshape(784,768).cpu().numpy()
  for arm in ['E0','E2']:
   g=construct(f,im,cfg['preprocessing'],sigma,arm)[arm]['grid'];target=old[arm][row]
   rows.append(dict(seed=seed,index=i,patient=REC[i]['patient'],arm=arm,residual_max=resmax,pre_sum_bitwise=bit,token_max_abs=delta,cue_bitwise=bool(np.array_equal(g,target)),ari=float(adjusted_rand_score(g.ravel(),target.ravel())),mismatch_pixels=int((g!=target).sum())))
passed=all(x['residual_max']==0 and x['pre_sum_bitwise'] and x['token_max_abs']<=1e-6 and x['cue_bitwise'] for x in rows)
put('device_gate.json',dict(device='mps',passed=passed,rows=rows,label_opens=0,optimizer_steps=0));print('MPS INIT',passed,flush=True)
if not passed:raise SystemExit(2)
