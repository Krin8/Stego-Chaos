"""Recompute the frozen Round16 N1 text vectors locally and verify parity."""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
import shutil, time
ROOT=Path(__file__).resolve().parents[2]
AUD=ROOT/'audit/round24'
SCR=Path.home()/'stego_scratch/round24'
if shutil.disk_usage(SCR).free/2**30 < 15: raise RuntimeError('STOP: less than 15 GiB free before text-vector recovery')
session=json.loads((SCR/'round24_session.json').read_text())
elapsed=(time.time()-session['start_epoch'])/3600
if elapsed>=48: raise RuntimeError(f'STOP: 48-hour cap reached before text-vector recovery: {elapsed:.3f} h')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR=str(SCR/'mpl'),OMP_NUM_THREADS='2')
import numpy as np
import torch

SRC=ROOT/'src'
CONTRACT=ROOT/'audit/round16/stageA_sealed/naming/prompt_contract.json'
SAVED=ROOT/'audit/naming/text_embeddings.npy'
MODEL_DIR=ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
WEIGHT=Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin'
CONFIG=MODEL_DIR/'open_clip_config.json'
if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
from open_clip import create_model_and_transforms
from open_clip.factory import _MODEL_CONFIGS
from open_clip.tokenizer import HFTokenizer

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    torch.set_num_threads(2)
    contract=json.loads(CONTRACT.read_text())
    cfg=json.loads(CONFIG.read_text())
    prompts=contract['liver_prompts']+[contract['spleen_prompt_override']]
    if len(contract['words'])!=15 or len(prompts)!=16: raise RuntimeError('unexpected frozen prompt contract')
    if not WEIGHT.exists(): raise RuntimeError('local BiomedCLIP weights missing')
    if sha(WEIGHT)!=contract['weight_sha256']: raise RuntimeError('local scratch weight differs from the frozen N1 prompt contract')
    model_name='round24_biomedclip_local'
    _MODEL_CONFIGS[model_name]=cfg['model_cfg']
    model,_,_=create_model_and_transforms(model_name=model_name,pretrained=str(WEIGHT),
                                           **{f'image_{k}':v for k,v in cfg['preprocess_cfg'].items()})
    model=model.cpu().eval().requires_grad_(False)
    tokenizer=HFTokenizer(cfg['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
    tokens=tokenizer(prompts)
    with torch.inference_mode():
        vec=model.encode_text(tokens,normalize=True).cpu().numpy().astype(np.float32)
    saved=np.load(SAVED,allow_pickle=False)
    if vec.shape!=(16,512) or saved.shape!=(15,512): raise RuntimeError(f'unexpected vector shapes {vec.shape} {saved.shape}')
    diff=np.abs(vec[:15]-saved)
    record={'schema':'Round24 exact frozen N1 text vector recovery; local only','prompts':prompts,'prompt_contract_sha256':sha(CONTRACT),'model_config_sha256':sha(CONFIG),'weight_sha256':sha(WEIGHT),'saved_standard_text_vectors_sha256':sha(SAVED),'standard_vectors_bitwise_equal':bool(np.array_equal(vec[:15],saved)),'standard_vectors_max_abs_difference':float(diff.max()),'standard_vectors_mean_abs_difference':float(diff.mean()),'all_vectors_l2_norm_error_max':float(np.max(np.abs(np.linalg.norm(vec,axis=1)-1))),'labels_opened':0,'test_features_opened':0,'mri_opened':0}
    if not record['standard_vectors_bitwise_equal']:
        raise RuntimeError('recomputed 15 standard prompt vectors do not match saved frozen vectors bitwise')
    out=AUD/'N1_TEXT_VECTORS.npy'; np.save(out,vec)
    record['vectors_npy_sha256']=sha(out)
    meta=AUD/'N1_TEXT_VECTOR_RECOVERY.json'; meta.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
    (AUD/'N1_TEXT_VECTOR_RECOVERY.sha256').write_text(sha(meta)+'  '+meta.name+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__': main()
