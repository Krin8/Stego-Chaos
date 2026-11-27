from common import *
import importlib.metadata
R=guard(labels=True);seal=read(OUT/'STAGE_A_SEAL.json')
assert all(sha(OUT/p)==h for p,h in seal['files'].items())
source_checks={}
for seq in ['T1DUAL','T2SPIR']:
 ch=read(OUT/seq/'checks.json')
 for p,h in ch['verified'].items():assert sha(p)==h;source_checks[p]=h
 for value in ch['source_functions'].values():
  assert sha(value['file'])==value['source_sha256'];source_checks[value['file']]=value['source_sha256']
weight=ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin';assert sha(weight)==read(OUT/'T1DUAL/checks.json')['backbone_sha256'];source_checks[str(weight)]=sha(weight)
for p in [ROOT/'src/modules.py',ROOT/'src/chaos_preprocessing.py']:
 if p.exists():source_checks[str(p)]=sha(p)
versions={}
for name in ['torch','torchvision','timm','open_clip_torch','transformers','numpy','scipy','scikit-learn','pydicom','Pillow','matplotlib']:
 try:versions[name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:versions[name]='not found'
dump(OUT/'FINAL_INTEGRITY.json',dict(timestamp=now(),stageA_seal_unchanged=True,reused_scientific_files_unchanged=True,source_and_weight_hashes=source_checks,versions=versions,limitations='No whole-workspace before-run snapshot; scientific hashes and Python open/mutation guards, not OS-wide syscall audit.',labels_read_for_finalization=False))
files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and not any(part in ['.cache','mpl','__pycache__'] or part.startswith('tmp') for part in p.relative_to(OUT).parts) and p.name not in ['FINAL_MANIFEST.json','final_manifest.sha256']}
dump(OUT/'FINAL_MANIFEST.json',dict(timestamp=now(),status='complete; exploratory; no pipeline selection',declaration_sha256=sha(OUT/'DECLARED.md'),stageA_seal_sha256=sha(OUT/'STAGE_A_SEAL.json'),stageB_results_sha256=sha(OUT/'RESULTS.json'),files=files,excluded='Runtime font/cache/temp directories; self and hash sidecar'))
h=sha(OUT/'FINAL_MANIFEST.json')
with (OUT/'final_manifest.sha256').open('x') as f:f.write(h+'  FINAL_MANIFEST.json\n')
print(h,len(files))
