"""Paired timing of the existing selector with only its guided field stage offloaded."""
import inspect,json,sys,time,statistics,zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'round24/stageb_v3'))
import select_parallel as s
live=s.OUT
s.gate("isolated GPU selection benchmark preflight")
s.OUT=out
assert torch.backends.mps.is_available()
assert s.shutil.disk_usage(s.SCR).free>15*2**30
fold=2
case=sorted(s.DEV-set(s.FOLDS[str(fold)]))[0]
sel=json.loads((live/'selections/fold_2.json').read_text())
s.configure_cpu_pool(6)
# scipy reflect repeats edge pixels (half-sample symmetry).
idx=torch.tensor(np.pad(np.arange(512),(8,8),mode='symmetric'),device='mps')
def filt(x):
    v=F.avg_pool2d(x.index_select(2,idx),(17,1),stride=1)
    return F.avg_pool2d(v.index_select(3,idx),(1,17),stride=1)
def gpu_fields(soft,ch,windows,boxes,arm):
    result=np.empty((len(soft),512,512),np.float32)
    for j in range(0,len(soft),8):
        imgs=[];maps=[]
        for i in range(j,min(j+8,len(soft))):
            grid=np.asarray(soft[i,:,:,ch],np.float32)
            box=boxes[i]
            native=s.rendering.inverse_rect(grid,box) if arm=='R' else s.rendering.inverse_grid(grid,{'box':box,'shape':[512,512]},mode='bilinear',outside=0)
            imgs.append(windows[i].astype(np.float32)/65535.)
            maps.append(native)
        im=torch.from_numpy(np.stack(imgs)).to('mps')[:,None]
        p=torch.from_numpy(np.stack(maps)).to('mps')[:,None]
        mi,mp=filt(im),filt(p)
        a=(filt(im*p)-mi*mp)/(filt(im*im)-mi*mi+.01)
        result[j:j+len(imgs)]=(filt(a)*im+filt(mp-a*mi)).clamp(0,1)[:,0].cpu().numpy()
    return result
src=inspect.getsource(s.count_case_config)
a=src.index('        fields =');b=src.index('        threshold_rows',a)
ns=dict(s.__dict__,gpu_fields=gpu_fields)
exec(src[:a]+'        fields = gpu_fields(soft,0 if org=="liver" else 1,windows,boxes,arm)\n'+src[b:],ns)
with zipfile.ZipFile(s.ARCH) as z:
    # Verify the original budget and log the diagnostic read separately.
    def diagnostic_gate(unit):
        assert s.shutil.disk_usage(s.SCR).free>15*2**30
        assert time.time()<json.loads((s.STAGE_A/"RESTART_BUDGET.json").read_text())["start_epoch"]+72*3600
    s.gate=diagnostic_gate
    lab,_=s.read_training_label(z,case,fold)
rows=[]
for arm in s.ARMS:
    assert s.shutil.disk_usage(s.SCR).free>15*2**30
    cfg=sel['selected'][arm];snap,k=cfg['snapshot'],cfg['K'];key=f'{arm}_b{snap}_K{k}'
    h,soft,_=s.get_config(case,fold,arm,snap,k)
    meta=json.loads(((s.base.B if arm=='W' else s.base.R)/(case+'.json')).read_text())
    wins=np.load(s.SBASE/'windowed_everythird'/f'{case}.npy',mmap_mode='r')
    args=(case,fold,arm,snap,k,lab,meta,wins,h,soft)
    ts={'cpu':[],'gpu':[]}; vals={}
    for dev in ['cpu','gpu','gpu','cpu','cpu','gpu']:
        fn=s.count_case_config if dev=='cpu' else ns['count_case_config']
        t=time.perf_counter();vals[dev]=fn(*args);ts[dev].append(time.perf_counter()-t)
    frozen=sel['per_case_training_counts'][arm][case][key]['result']
    assert frozen==vals['cpu']
    picks={};diff={}
    for org in s.ORGS:
        diff[org]=sum(x!=y for x,y in zip(frozen['thr'][org],vals['gpu']['thr'][org]))
        tables=[]
        for cid,entry in sel['per_case_training_counts'][arm].items():
            result=vals['gpu'] if cid==case else entry[key]['result']
            tables.append({r['threshold']:r for r in result['thr'][org]})
        picks[org]=[cfg[org+'_threshold'],s.select_threshold(tables)[0]]
    rows.append(dict(case=case,fold=fold,arm=arm,snapshot=snap,K=k,slices=len(h),seconds=ts,changed_threshold_count_rows=diff,fold_thresholds_cpu_and_hybrid=picks))
    print(rows[-1],flush=True)
(out/'RESULTS.json').write_text(json.dumps(rows,indent=2)+'\n')
