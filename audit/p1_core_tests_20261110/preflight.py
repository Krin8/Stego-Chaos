from common import *
import random,io,stat
record_command();verify_protocol()
with labels_closed():
 cfg=config();s=FitStore(cfg);fit=s.indices('train');ids=[i for i,r in enumerate(s.records) if r['split']=='train']
 assert {s.records[i]['patient'] for i in set(ids)-set(fit)}==HOLD
 assert not {s.records[i]['patient'] for i in ids}&EXCLUDED
 paths={ROOT/cfg['paths'][k] for k in ('features','records','feature_metadata','train_geometry','split_manifest')}
 paths.add(ROOT/'audit/naming/body_patch_geometry.npy');paths.add(ROOT/'audit/naming/stageA_manifest.json')
 paths.update(Path(s.records[i]['image']) for i in ids)
 pending=[]
 for p in paths:
  st=p.stat()
  if getattr(st,'st_flags',0)&getattr(stat,'SF_DATALESS',0x40000000):pending.append(str(p))
 if pending:
  (HERE/'ONLINE_ONLY.txt').write_text('\n'.join(pending)+'\n');raise RuntimeError(f'{len(pending)} online-only image/feature inputs')
 hashes={str(p):sha256(p) for p in sorted(paths)}
 for p in (ROOT/'src2').glob('*.py'):hashes[str(p)]=sha256(p)
 for p in (HERE/'common.py',HERE/'preflight.py'):hashes[str(p)]=sha256(p)
 write_json(HERE/'INPUTS.json',dict(hashes=hashes,fit_ids=fit,ids=ids,heldout=sorted(HOLD),protocol=sha256(HERE/'PROTOCOL.md')))
 if (HERE/'CHECKS.json').exists():
  print('INPUTS_LOCAL_HASHED; existing independent checks retained',flush=True);sys.exit(0)
 x=s.batch(fit[:2]);states=[]
 for seed in (0,0,1):
  config(seed);m=Head();states.append(torch.cat([p.flatten() for p in m.parameters()]).detach())
 assert torch.equal(states[0],states[1]) and not torch.equal(states[0],states[2])
 m=Head('A');m.train();f,z=m(x);assert torch.equal(f,x);z.square().mean().backward()
 assert all(p.grad is None for p in m.cluster1.parameters())
 config(0);m=Head();o=torch.optim.Adam(m.parameters(),lr=.0005);rng=np.random.default_rng(0);order=rng.permutation(20)
 state=capture(m,o,rng,order,0,0,0);b=io.BytesIO();torch.save(state,b);b.seek(0);st=torch.load(b,weights_only=True)
 expect=(torch.rand(3),rng.random(3),random.random());restore(st,m,o,rng)
 assert torch.equal(expect[0],torch.rand(3)) and np.array_equal(expect[1],rng.random(3)) and expect[2]==random.random()
 xx=s.batch(fit[:4]);before=torch.get_rng_state();a=monitor(m,xx,'raw');bb=monitor(m,xx,'raw')
 assert a==bb and torch.equal(before,torch.get_rng_state())
 bad=0;seq=[]
 for ok in (False,False,True,False,False,False):bad=bad_next(bad,ok);seq.append(bad)
 assert seq==[1,2,0,1,2,3]
 write_json(HERE/'CHECKS.json',dict(seed_repeat=True,seed_difference=True,clean_teacher_exact=True,aligned_linear_no_grad=True,serialization_roundtrip=True,monitor_repeat_and_rng=True,collapse_counter=seq,fit_slices=len(fit),heldout_slices=len(ids)-len(fit),labels_opened=0))
 print('PREFLIGHT_PASS',len(fit),len(ids),flush=True)
