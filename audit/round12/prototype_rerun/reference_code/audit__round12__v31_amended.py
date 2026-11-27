"""V3.1 inference: fixed four-template normalized text ensemble."""
from common import *
from types import SimpleNamespace
WORDS=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air']
ORGANS=['liver','right_kidney','left_kidney','spleen']
def prompts(sequence,variant='base'):
 if variant=='bare':return WORDS.copy()
 phrase={'CT':'abdominal CT','T1DUAL':'T1-weighted in-phase MRI','T2SPIR':'T2-weighted fat-suppressed MRI'}[sequence]
 if sequence=='CT':base='an axial abdominal CT image showing the {w}'
 else:base=f'an axial {phrase} image of the abdomen showing the '+'{w}'
 templates={'base':base,'P1':f'an axial {phrase} scan depicting the '+'{w}', 'P2':f'a cross-sectional {phrase} image of the '+'{w}', 'P3':f'the '+'{w}'+f' visible in an axial {phrase} image'}
 return [templates[variant].format(w=w) for w in WORDS]
class Model:
 def __init__(self):
  import wandb
  from modules import BiomedCLIPFeaturizer
  from open_clip.tokenizer import HFTokenizer
  self.net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
  self.trunk=self.net.model;self.proj=self.net.full_model.visual.head.proj;assert self.proj.bias is None
  self.capture={}
  self.trunk.blocks[-1].register_forward_pre_hook(lambda m,a:self.capture.__setitem__('V12',m.attn.proj(m.attn.qkv(m.norm1(a[0])).chunk(3,-1)[2])))
  self.trunk.blocks[-1].register_forward_hook(lambda m,a,o:self.capture.__setitem__('B12',o))
  spec=read(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json')
  self.tok=HFTokenizer(spec['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
  self.scale=float(self.net.full_model.logit_scale.exp().detach());self.texts={}
 def text(self,seq,variant='base'):
  key=(seq,variant)
  if key not in self.texts:
   with torch.inference_mode():
    vectors=[self.net.full_model.encode_text(self.tok(prompts(seq,v)),normalize=True) for v in ['base','P1','P2','P3']]
    self.texts[key]=F.normalize(torch.stack(vectors).mean(0),dim=-1)
  return self.texts[key]
 def extract(self,inp,source='V12',fp16=True):
  with torch.inference_mode():
   self.trunk.forward_features(inp);f=F.normalize(self.trunk.norm(self.capture[source])[:,1:],dim=-1)
   return (f.half() if fp16 else f).cpu().numpy()
 def probability(self,f,seq,variant='base',scale_factor=1.):
  with torch.inference_mode():
   z=F.normalize(self.proj(torch.as_tensor(np.asarray(f,np.float32))),dim=-1)@self.text(seq,variant).T
   return (self.scale*scale_factor*z).softmax(-1).numpy()
 def shifted_grid(self,inp,bases,seq):
  res=inp.shape[-1];g=res//16;out={s:np.zeros((len(inp),g*2,g*2,15),np.float32) for s in bases}
  for s in bases:out[s][:,::2,::2]=bases[s].reshape(len(inp),g,g,15)
  pad=F.pad(inp,(0,8,0,8),mode='reflect')
  for dy,dx in [(0,8),(8,0),(8,8)]:
   features=self.extract(pad[:,:,dy:dy+res,dx:dx+res])
   for s in bases:out[s][:,dy//8::2,dx//8::2]=self.probability(features,seq,scale_factor=s).reshape(len(inp),g,g,15)
  return out

def inverse_shift(grid,r,res,mode='bilinear'):
 side=r['box'][2];n=grid.shape[0];q=(torch.arange(side,dtype=torch.float32)+.5)*(res/side)-.5;idx=(q-7.5)/8;axis=2*(idx+.5)/n-1;yy,xx=torch.meshgrid(axis,axis,indexing='ij');coords=torch.stack([xx,yy],-1)[None]
 a=F.grid_sample(torch.as_tensor(grid,dtype=torch.float32)[None,None],coords,mode=mode,padding_mode='border',align_corners=False)[0,0].numpy();y,x,s=r['box'];h,w=r['shape'];out=np.zeros((h,w),np.float32);ya,xa=max(y,0),max(x,0);yb,xb=min(y+s,h),min(x+s,w)
 if yb>ya and xb>xa:out[ya:yb,xa:xb]=a[ya-y:yb-y,xa-x:xb-x]
 return out

def predict(prob,im,r,seq,res=448,shifted=False,threshold=.5):
 raw=prob.argmax(-1);out=np.zeros((2,4,*im.shape),np.uint8)
 inv=(lambda x,m:inverse_shift(x,r,res,m)) if shifted else (lambda x,m:inverse_grid(x,r,m,0))
 if r.get('flags',{}).get('constant') or r.get('flags',{}).get('empty_body'):return out
 organs=[(0,0)] if seq=='CT' else [(0,0),(3,1),(1,2)]
 for oi,wi in organs:
  hard=inv((raw==wi).astype(np.float32),'nearest')>=.5;soft=guided(im,inv(prob[:,:,wi],'bilinear'))>=threshold
  for k,mask in enumerate([hard,soft]):
   if oi==1:
    for j,m in zip([1,2],side_components(mask,r['body_bbox'],k==1)):out[k,j]=finish(m) if k else m
   else:out[k,oi]=finish(largest(mask,np.ones((3,3),int))) if k else mask
 return out

def pack(pred,size):
 pad=np.zeros((2,4,size,size),np.uint8);pad[:,:,:pred.shape[-2],:pred.shape[-1]]=pred
 return np.packbits(pad.reshape(2,4,-1),axis=-1)
def verify_from_manifest(folder,manifest,rels):
 m=read(folder/manifest);verified={}
 for rel in rels:
  assert sha(folder/rel)==m['files'][rel],rel;verified[str(folder/rel)]=m['files'][rel]
 return verified
