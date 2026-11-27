from train_stage1 import *
cfg,data,raw,neighbors,ex,hook,capt,model,opt,rng,obj,corr,pt,pk=load_initial(0)
q=O/'training/C0/seed0/checkpoints/recovery_0300.pt';want=q.with_suffix('.sha256').read_text().split()[0];assert sha(q)==want
st=torch.load(q,map_location='cpu',weights_only=False);model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);rng.bit_generator.state=st['numpy_rng'];random.setstate(st['python_rng']);torch.set_rng_state(st['torch_rng'].cpu());torch.mps.set_rng_state(st['mps_rng'].cpu())
assert st['step']==300 and st['arm']=='C0' and st['seed']==0
devices=[dict(param=str(p.device),states={k:(str(v.device),str(v.dtype),list(v.shape)) for k,v in ss.items() if torch.is_tensor(v)}) for p,ss in opt.state.items()]
print(json.dumps(dict(checkpoint_sha=sha(q),step=st['step'],optimizer_state_entries=len(opt.state),optimizer_states=devices,cpu_rng_device=str(st['torch_rng'].device),mps_rng_device=str(st['mps_rng'].device),labels=0,optimizer_steps=0)))
hook.remove();ex.close()
