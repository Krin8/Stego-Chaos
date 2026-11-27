# Adapted runtime only: output roots and declared 18-word vocabulary.
# Frozen source SHA256: 8ae5b988a0a0b177d00551dad7b43ebc8f9b6451359615a3bcd52cd6143ffbae
"""Guarded image-only runtime. Imports definitions without running old jobs."""
import os, sys, ast, json, hashlib, shutil, datetime, time, zipfile, gzip, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT/'audit/round22'
SCR = Path.home()/'stego_scratch/round22'
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
    HF_HUB_DISABLE_TELEMETRY='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
    OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1',
    TMPDIR=str(SCR/'tmp'), MPLCONFIGDIR=str(SCR/'mpl'), TOKENIZERS_PARALLELISM='false')
for p in [SCR, SCR/'tmp', SCR/'mpl']: p.mkdir(parents=True, exist_ok=True)
READS = set(); SOURCES = {}
def sha(p):
    p=Path(p)
    if p.stat().st_flags & 0x40000000: raise RuntimeError('ONLINE_ONLY '+str(p))
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20), b''): h.update(b)
    return h.hexdigest()
def write_json(p, obj):
    p=Path(p); gate('write '+str(p)); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial'); tmp.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n'); os.replace(tmp,p)
    return sha(p)
def gate(unit):
    f=shutil.disk_usage(SCR).free/2**30
    with (SCR/'free_space_v2.jsonl').open('a') as out:
        out.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,free_GiB=f))+'\n')
    if f<15: raise RuntimeError('STOP free space <15 GiB')
    return f
def guard(event,args):
    if event=='socket.connect': raise PermissionError('network forbidden')
    if event=='open' and not isinstance(args[0],int):
        p=Path(os.fsdecode(args[0])).resolve(); mode=args[1]; flags=args[2]
        write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write:
            if not(p.is_relative_to(AUDIT) or p.is_relative_to(SCR) or str(p)=='/dev/null'):
                raise PermissionError('write outside Round22 '+str(p))
        else:
            if p.exists() and p.stat().st_flags&0x40000000: raise PermissionError('ONLINE_ONLY '+str(p))
            if any(t in str(p).lower() for t in ['/labelstr/','/labelsva/','scoring_masks','/ground/']):
                raise PermissionError('label path forbidden '+str(p))
            READS.add(str(p))
sys.addaudithook(guard)
import numpy as np, torch, nibabel as nib
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from torchvision.transforms import functional as TF, InterpolationMode
from types import SimpleNamespace
torch.set_num_threads(2); torch.set_grad_enabled(False); torch.manual_seed(20260930)
sys.path.insert(0,str(ROOT/'src'))
from chaos_preprocessing import normalize_pixels, MEAN, STD
def reuse(path,names,namespace=None):
    path=Path(path); source=path.read_text(); SOURCES[str(path)]=sha(path)
    ns=globals() if namespace is None else namespace
    found=[]
    for node in ast.parse(source).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns); found.append(node.name)
    assert set(found)==set(names), (path,names,found)
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['body_box','crop_image','image_tensor','largest','inverse_grid','guided'])
reuse(ROOT/'audit/round13/geometry.py',['to_canonical'])
reuse(ROOT/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol'])
sha_bytes=lambda b:hashlib.sha256(b).hexdigest()
dev=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
test=set((ROOT/'audit/round15/TEST.txt').read_text().split())
assert len(dev)==128 and len(test)==80 and not dev&test
rows=sorted([r for r in json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in dev],key=lambda r:r['case_id'])
assert len(rows)==128 and all(r['modality_from_readme']=='CT' for r in rows)
allowed={r['source_zip_member'] for r in rows}
original_zip_open=zipfile.ZipFile.open
def zipguard(self,name,mode='r',*a,**kw):
    member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
    if Path(self.filename).name=='amos22.zip' and member not in allowed:
        raise PermissionError('forbidden archive member '+member)
    return original_zip_open(self,name,mode,*a,**kw)
zipfile.ZipFile.open=zipguard
B12=Path.home()/'stego_scratch/round16_v2/features_third'
ROI=Path.home()/'stego_scratch/round17/roi_features'
OLD=SCR/'v12_features'
def make_model():
    gate('load local frozen model')
    local=Path.home()/'stego_scratch/round16'
    assert sha(local/'BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
    assert sha(ROOT/'audit/round9/FROZEN_V31.md')=='cbd133e22f7800eaad91a8d5fb847da46a3c4904335f794dba4e242a0046c403'
    module=types.ModuleType('modules'); module.__dict__.update(torch=torch,nn=nn,F=F,__file__=str(local/'modules.py'))
    reuse(ROOT/'src/modules.py',['BiomedCLIPFeaturizer'],module.__dict__);sys.modules['modules']=module
    ns=dict(globals());ns['WORDS']=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air','colon','small bowel','abdominal wall muscle']
    def read(p):
        p=Path(p)
        if p.name=='open_clip_config.json': p=local/'BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'/p.name
        return json.loads(p.read_text())
    ns['read']=read
    reuse(ROOT/'audit/round9/v31.py',['prompts','Model'],ns)
    return ns['Model']()
def audit_receipt():
    return dict(sources=SOURCES,reads=sorted(READS),labels_opened=0,test_features_opened=0,mri_opened=0,
        declaration_sha256=sha(AUDIT/'DECLARED.md'))
