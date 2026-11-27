from support import *
import ast,copy
import numpy as np,torch
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from chaos_preprocessing import MEAN,STD
from types import SimpleNamespace
from frozen_reuse import REUSED,source_block,NAMING,SEGMENT
T=time.monotonic();torch.set_num_threads(4);torch.manual_seed(20260930)
def reuse(path,name):
 node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name);source_block(path,node.lineno,node.end_lineno,name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),globals())
for name in ['crop_image','image_tensor']:reuse(SEGMENT,name)
reuse(ROOT/'audit/naming/common.py','raw_image')
rr=json.loads(frozen('image_records.json').read_text());saved=json.loads(frozen('inductive_s0_naming.json').read_text());keys=json.loads(frozen('crop_keys.json').read_text());centres_xy=np.load(frozen('patch_centres_xy.npy'),mmap_mode='r');saved_text=np.load(frozen('text_embeddings.npy'))
input_hashes={}
for i in sorted({i for i,t in keys}):
 p=Path(rr[i]['image']);assert not(p.stat().st_flags&0x40000000);input_hashes[str(p)]=sha(p)
weights=Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin';input_hashes[str(weights)]=sha(weights);assert input_hashes[str(weights)]=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
gate('load frozen model')
import open_clip
orig=open_clip.create_model_and_transforms
open_clip.create_model_and_transforms=lambda *a,**kw:orig(*a,**{**kw,'pretrained':str(weights)})
from modules import BiomedCLIPFeaturizer
from open_clip.tokenizer import HFTokenizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False);model=net.full_model
cfg=json.loads((ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json').read_text());tokenizer=HFTokenizer(cfg['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
objects=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air']
with torch.inference_mode():text_embeddings=model.encode_text(tokenizer(['an axial abdominal CT image showing the '+x for x in objects]),normalize=True).cpu().numpy()
print('TEXT max_abs',float(abs(text_embeddings-saved_text).max()),flush=True)
# Verbatim original global embedding loop, including its original 16-crop batch boundaries.
tree=ast.parse(NAMING.read_text());loop=next(n for n in tree.body if isinstance(n,ast.For) and ast.unparse(n.target)=='start');source_block(NAMING,loop.lineno,loop.end_lineno,'frozen_global_embedding_loop')
embedding=np.empty((len(keys),512),np.float32)
def elapsed():return time.monotonic()-T
exec(compile(ast.Module(body=[loop],type_ignores=[]),str(NAMING),'exec'),globals())
gate('save global embeddings');ep=SCR/'parity_fresh_global_embeddings.npy';np.save(ep,embedding);lookup={tuple(k):j for j,k in enumerate(keys)}
# Reuse the original per-fit averaging, cosine, population z-score, rank and decision body verbatim.
scoreloop=next(n for n in tree.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(key, r)' and ast.unparse(n.iter)=='fit_records.items()');scorebody=[n for n in scoreloop.body if not isinstance(n,ast.Expr)];source_block(NAMING,scoreloop.lineno,scoreloop.end_lineno,'frozen_N1_scoring_body')
scorecode=compile(ast.Module(body=scorebody,type_ignores=[]),str(NAMING),'exec')
def score(emb,look):
 env=dict(globals());env.update(r=copy.deepcopy(saved),key='inductive_s0',embedding=emb,lookup=look);exec(scorecode,env);return env['r']
global_result=score(embedding,lookup)
dump('N1_GLOBAL_FRESH.json',global_result)
a_decisions={n:global_result[n]['selected_cluster'] for n in ['N1','N2','N3']};saved_decisions={n:saved[n]['selected_cluster'] for n in ['N1','N2','N3']}
a={'test':'a fresh naming decision portion','pass':a_decisions==saved_decisions,'fresh':a_decisions,'frozen':saved_decisions,'fresh_z_vs_saved_max_abs':float(abs(np.array(global_result['N1']['z_scores'])-np.array(saved['N1']['z_scores'])).max()),'text_embedding_max_abs':float(abs(text_embeddings-saved_text).max())}
dump('N1_FRESH_DECISION_PARITY.json',a)
if not a['pass']:raise RuntimeError('STOP fresh N1 decision mismatch')
# AMOS runner groups crop items by case; retains cluster/rank insertion order inside each case.
items=[(c,rank,v['image_index'],v['patch_index']) for c,nn in enumerate(saved['nearest']) for rank,v in enumerate(nn)];bycase={}
for item in items:bycase.setdefault(str(rr[item[2]]['patient']),[]).append(item)
case_embeddings=np.empty((8,200,512),np.float32)
# Reuse exact frozen native crop creation statements for both batching paths.
inner=next(n for n in loop.body if isinstance(n,ast.For));cropcode=compile(ast.Module(body=inner.body,type_ignores=[]),str(NAMING),'exec');source_block(NAMING,inner.lineno,inner.end_lineno,'frozen_N1_crop')
for case in sorted(bycase):
 gate('per-case crop batches '+case);case_items=bycase[case]
 for start in range(0,len(case_items),16):
  batch=case_items[start:start+16];inputs=[]
  for c,rank,i,t in batch:exec(cropcode,globals())
  with torch.inference_mode():emb=model.encode_image(torch.stack(inputs),normalize=True).cpu().numpy()
  for item,val in zip(batch,emb):case_embeddings[item[0],item[1]]=val
 print('PER_CASE',case,len(case_items),round(elapsed(),1),flush=True)
# Same ordered 200 embeddings per cluster; preserve repeats via synthetic lookup IDs only during scoring.
case_saved=copy.deepcopy(saved);case_lookup={};flat=case_embeddings.reshape(-1,512)
for c,nn in enumerate(case_saved['nearest']):
 for rank,v in enumerate(nn):v['image_index']=c;v['patch_index']=rank;case_lookup[c,rank]=c*200+rank
env=dict(globals());env.update(r=case_saved,key='case_batch',embedding=flat,lookup=case_lookup);exec(scorecode,env);case_result=env['r'];dump('N1_PER_CASE_FRESH.json',case_result)
g=np.array(global_result['N1']['z_scores']);q=np.array(case_result['N1']['z_scores']);wglobal=np.argmax(g,axis=0).tolist();wcase=np.argmax(q,axis=0).tolist()
e={'test':'e','pass':wglobal==wcase,'z_score_max_abs_difference':float(abs(q-g).max()),'all_prompt_winners_identical':wglobal==wcase,'global_prompt_winners':wglobal,'per_case_prompt_winners':wcase,'liver_winner_identical':global_result['N1']['selected_cluster']==case_result['N1']['selected_cluster'],'global_crops':len(keys),'per_case_crops':len(items),'batch_size':16,'case_order':'patient IDs lexicographic, matching AMOS sorted case IDs; cluster/rank insertion order inside case','seconds':elapsed(),'source_reuse':REUSED,'input_sha256':input_hashes,'global_embedding_sha256':sha(ep),'labels_opened':0,'producer':str(Path(__file__))}
dump('N1_BATCH_PARITY.json',e);dump('N1_READS.json',sorted(READS));print('N1_BATCH_PASS',json.dumps({k:v for k,v in e.items() if k not in ['input_sha256','source_reuse']}),flush=True)
if not e['pass']:raise RuntimeError('STOP N1 batching winners mismatch')
