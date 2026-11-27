from common import *
import time,shutil
from types import SimpleNamespace
R=guard(labels=False)
assert read(OUT/'control/comparison.json')['passes'], 'A2 gate not passed'
D=OUT/'phaseB';D.mkdir(exist_ok=True)
assert not (D/'extraction_manifest.json').exists()
free=shutil.disk_usage(OUT).free;layers=list(range(6,13)) if free>=40*1024**3 else list(range(9,13));variants=['B'+str(x) for x in layers]+['V12']
import wandb
from modules import BiomedCLIPFeaturizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False);trunk=net.model
rr=read(ROOT/'audit/naming/image_records.json');cache={};hooks=[]
for number in layers:
 hooks.append(trunk.blocks[number-1].register_forward_hook(lambda mod,args,out,key='B'+str(number):cache.__setitem__(key,out)))
def value_hook(block,args):
 x=block.norm1(args[0]);qkv=block.attn.qkv(x);v=qkv.chunk(3,dim=-1)[2];cache['V12']=block.attn.proj(v)
hooks.append(trunk.blocks[-1].register_forward_pre_hook(value_hook))
def extract(inp):
 with torch.inference_mode():
  trunk.forward_features(inp)
  return {name:F.normalize(trunk.norm(cache[name])[:,1:],dim=-1).cpu().numpy() for name in variants}
def inputs(indices):
 out=[]
 for i in indices:
  r=rr[i]
  with Image.open(r['image']) as im:a=np.array(im,np.float32)/65535.
  out.append(image_tensor(crop_image(a,r['box']),448))
 return torch.stack(out)
t=time.monotonic();test=[]
for start in [0,8]:
 inp=inputs(range(start,start+8));values=extract(inp);test.append(values)
seconds=time.monotonic()-t
assert all(v.shape==(8,784,768) for x in test for v in x.values())
with torch.inference_mode():
 baseline=F.normalize(trunk.get_intermediate_layers(inputs(range(8)),n=1,reshape=True,norm=True)[0],dim=1).permute(0,2,3,1).reshape(8,784,768).numpy()
error=float(np.max(np.abs(baseline-test[0]['B12'])));assert error<1e-6
old=np.load(ROOT/'audit/improve/B2_448_features.npy',mmap_mode='r');old_error=float(np.max(np.abs(baseline-np.asarray(old[:8]))))
dump(D/'timing.json',dict(timestamp=now(),variants=variants,free_bytes=free,seconds_16=seconds,projected_seconds=len(rr)*seconds/16,device='cpu',threads=2,mps_available=torch.backends.mps.is_available(),mps_used=False,B12_project_helper_max_abs_error=error,B12_existing_cache_first8_max_abs_error=old_error,shape=[8,784,768],frozen=not any(p.requires_grad for p in net.parameters()),eval=not net.training,dtype_storage='float16',normalization='final model norm then CLS drop then L2; no CLIP projection',V12='block12.norm1 -> last attention.qkv value third (including bias) -> attention.proj including bias -> final model norm -> CLS drop -> L2; no residual/attention mixing/MLP'))
print('TIMING',seconds,'projected',len(rr)*seconds/16,flush=True)
arrays={name:np.lib.format.open_memmap(D/(name+'_features.npy'),mode='w+',dtype=np.float16,shape=(len(rr),784,768)) for name in variants}
for start in range(0,len(rr),8):
 inds=range(start,min(start+8,len(rr)));values=test[start//8] if start<16 else extract(inputs(inds))
 for name in variants:arrays[name][start:start+len(inds)]=values[name]
 if start%80==0:print('FEATURES',start,len(rr),'seconds',round(time.monotonic()-t,1),flush=True)
for a in arrays.values():a.flush()
del arrays
files={name+'_features.npy':sha(D/(name+'_features.npy')) for name in variants};dump(D/'extraction_ledger.json',R);dump(D/'extraction_manifest.json',dict(sealed=now(),labels_read=False,files=files,source_sha256=sha(__file__),records_sha256=sha(ROOT/'audit/naming/image_records.json'),weights_sha256=sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin'),declaration_sha256=sha(OUT/'DECLARED.md')))
print('EXTRACTION_SEALED',flush=True)
