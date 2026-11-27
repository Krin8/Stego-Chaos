from common import *
from src2.train_segmentation import overlap_check
import time,argparse,subprocess,fcntl
p=argparse.ArgumentParser();p.add_argument('--arm',choices=['C','A'],required=True);p.add_argument('--seed',type=int,choices=[0,1],required=True);args=p.parse_args()
record_command();verify_protocol();assert (HERE/'CHECKS.json').exists() and (HERE/'INPUTS.json').exists()
processes=overlap_check()
# Shared experiment lock also catches concurrent copies of this audit runner.
lock=(HERE/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
with labels_closed():
 cfg=config(args.seed);c=SimpleNamespace(**cfg['training']);s=FitStore(cfg);ids=s.indices('train')
 out=HERE/f'{args.arm}{args.seed}';out.mkdir();(out/'process_snapshot.txt').write_text(processes)
 cfg['diagnostic_arm']=args.arm;write_json(out/'config.json',cfg)
 m=Head(args.arm);criterion,partners,metadata,_=prepare_correspondence(cfg,s,c);write_json(out/'correspondence.json',metadata)
 opt=torch.optim.Adam(m.parameters(),lr=c.lr);rng=np.random.default_rng(args.seed)
 mrng=np.random.default_rng(c.monitor_seed);pats=sorted({s.records[i]['patient'] for i in ids},key=int)
 mon=[ids[int(mrng.choice([j for j,i in enumerate(ids) if s.records[i]['patient']==p]))] for p in pats];fixed=s.batch(mon)
 write_json(out/'initial.json',{mode:monitor(m,fixed,mode) for mode in ('raw','full_L2')})
 order=rng.permutation(len(ids));cursor=0;bad=0;start=time.monotonic();stopped=False
 with (out/'train.jsonl').open('x') as log:
  for step in range(1,501):
   if cursor+16>len(order):order=rng.permutation(len(ids));cursor=0
   ix=order[cursor:cursor+16];cursor+=16;pos,valid=partners(ix,rng)
   if valid is not None:criterion.valid=valid
   m.train();f,z=m(s.batch([ids[int(i)] for i in ix]));fp,zp=m(s.batch([ids[int(i)] for i in pos]))
   loss,parts=objective(criterion,c,f,fp,z,zp)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   row=dict(seed=args.seed,batch=step,loss=float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()})
   if step==10:
    projected=(time.monotonic()-start)*50;write_json(out/'timing.json',dict(projected_seconds=projected));print('TIMING',args.arm,args.seed,projected,flush=True)
    if projected>5400:raise RuntimeError('Projected over90minutes; stopped')
   if step%50==0:
    row['deployed']=monitor(m,fixed,'raw');row['full']=monitor(m,fixed,'full_L2');bad=bad_next(bad,row['deployed']['healthy']);row.update(bad_checks=bad,collapse_stop=bad>=3)
    print(args.arm,args.seed,step,row['deployed']['code_std'],row['deployed']['cross_image_cosine'],flush=True)
   log.write(json.dumps(row)+'\n');log.flush()
   if bad>=3:stopped=True;break
 state=capture(m,opt,rng,order,cursor,step,bad);state.update(seed=args.seed,arm=args.arm,config=cfg)
 torch.save(state,out/'final.pt');write_json(out/'complete.json',dict(batches=step,stopped=stopped,seed=args.seed,checkpoint_sha256=sha256(out/'final.pt'),seconds=time.monotonic()-start,labels_opened=0))
 print('TRAIN_DONE',args.arm,args.seed,flush=True)
